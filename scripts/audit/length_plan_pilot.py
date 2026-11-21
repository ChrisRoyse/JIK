"""Predeclared length-plan pilot: the continued predictor fixes its answer length before generating (#29).

Written 2026-11-07 after length-separated-readout-continued-full-v2 (report 38f924bf...) and
before any head was fitted. There w128-l2-e3 (wide-continue-training-v1, report f8fa782e...)
beat w128-full on all six lenses, but its length error stayed large (mean |log((g+1)/(t+1))|
1.111 over 23,498 cases). stop-head-pilot-v1 measured why on w128-full: free running, P(END) is
about .14 at every step, so sampled stopping gives near-geometric lengths (median 12 against 16,
Spearman .52 with the true length), and retraining the END head on the model's own states made
L worse (1.375 against 1.093). Here the stop decision is replaced, not retrained: a head reads the
state after the prefix once and fixes the length (model/length_plan.py).
States. For DOCS TRAIN documents outside the snap pool's documents (seeded order ORDER_SEED): the
predictor's state after the document's context, computed stepwise as decoding computes it, and
the true answer length t. The last HOLDOUT of them are held out from fitting (reported only).
Arms (no predictor weight changes in any):
  base      sampled_snap as evaluated: END iff draw < P(END).
  constant  the planned-length rule applied to the median of log(t+1) over the fitting documents.
  head      LengthHead(senses*width, HIDDEN) on the standardised state, fitted to log(t+1) with L1 loss
            (the conditional median), full-batch AdamW (lr LR, no decay), STEPS steps, seed ORDER_SEED;
            the head kept is the one, among step 1 and every 250th, with the lowest held-out L1
            (fixed 2026-11-07 after a 100-document smoke overfit; decoding documents never enter
            the choice).
Planned decoding makes every stop draw base makes, so the atoms generated are base's; only where
the trajectory ends changes.
Gates (fail closed):
  0 the decoder with no plan reproduces scheduled_sampling_pilot.rollout's codes and length on
    the first 20 decoding documents (continued model).
  1 memory: doc 5796 (3,210 atoms: 2 context, 3,208 answer), decoded with its length planned at
    the true answer length, the longest planned trajectory on the largest document.
  2 on every decoding document and planned arm, the planned codes equal base's on the positions
    both generated and the length equals the plan.
  3 the predictor's weights are unchanged at the end.
  4 (winner only) model/length_plan.Plan loaded from the written winner gives the same planned
    length on every decoding document.
Evaluation: free running on wide-decoding-check-v1's 200 DEVELOPMENT documents (its seeds, the
snapped-decoding-v1 pool). Predeclared criterion: head wins iff its L is lower than base's and
than constant's. A winner is written as winner/report.json (schema length-plan-winner-v1) for
the public cohort. CUDA only, under the lease.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.legal_complete_answer_consumer import prepare
from audit.scheduled_sampling_pilot import DECODE, rollout
from audit.snapped_decoding import Pool
from audit.wide_capacity_pilot import PIPE, ROOT
from audit.wide_decoding_check import SNAPPED, spearman, wide
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.length_plan import SCHEMA, LengthHead, Plan, planned_length
from model.native_device_transport import transfer
from model.native_population_training import fingerprint
from model.task_answer_training import extension
from model.wide_answer_trace import CAP
from text.constellation_corpus import file_sha, need

CONT = (ROOT/'wide-continue-training-v1-20261105', 'f8fa782ea43519030e0bfc4c635031edfdfe0ef4162e44b0f1c3a021d06ad713')
DOCS, HOLDOUT, ORDER_SEED, STEPS, LR, HIDDEN = 20000, 2000, 20261115, 3000, 1e-3, 256


def prefix_state(model, prefix, request):
    stream = bind_concat(model.stream(), model.request_projection, request); state = hidden = None
    with torch.no_grad():
        for offset, frame in enumerate(prefix):
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True)
    return hidden


def decode(model, prefix, request, target, seed, device, pool, plan=None):
    """scheduled_sampling_pilot.rollout; with plan (state -> n), END iff n atoms are generated (draws still made)."""
    placement = model.placement['assembled']; variances = placement.variances()
    stream = bind_concat(model.stream(), model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed); choice = torch.Generator(device=device).manual_seed(seed+7919)
    state = hidden = None; offset = 0; codes = []; n = None
    with torch.no_grad():
        for frame in prefix:
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True); offset += 1
        if plan is not None: n = plan(hidden)
        while len(codes) < CAP:
            p = model.stop_logits(hidden, 'assembled').softmax(-1)[0, 1]
            stop = bool(torch.rand((), generator=choice, device=device) < p)
            if (stop if n is None else len(codes) == n): return codes, False, n
            forecast = model.forecast(hidden, generator=choice); codes.append(forecast['codes'][0].cpu())
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(hidden, forecast['codes'], forecast['counts'], noise, target=target)[0]
            frame, _, _ = pool.snap({k: sample[k][0].detach() for k in model.roster}, forecast['codes'][0], variances)
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True); offset += 1
    return codes, True, n


def length_error(g, t):
    g, t = np.asarray(g, dtype=np.float64), np.asarray(t, dtype=np.float64)
    return float(np.mean(np.abs(np.log((g+1)/(t+1)))))


def summary(rows):
    g = np.array([r['length'] for r in rows]); t = np.array([r['true'] for r in rows])
    return dict(n=len(rows), L=length_error(g, t), median=float(np.median(g)), mean=float(g.mean()),
                p90=float(np.percentile(g, 90)), true_median=float(np.median(t)), true_mean=float(t.mean()),
                spearman_true_length=spearman(g, t), capped=int(sum(r['capped'] for r in rows)),
                shorter=int((g < t).sum()), longer=int((g > t).sum()), exact=int((g == t).sum()))


def head_plan(head):
    def plan(hidden):
        with torch.no_grad(): return planned_length(float(head(hidden).double().reshape(())), CAP)
    return plan


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--docs', type=int, default=DOCS)
    p.add_argument('--steps', type=int, default=STEPS)
    p.add_argument('--decode-docs', type=int, default=0, help='0 = all of wide-decoding-check-v1 (the run); >0 smoke only')
    p.add_argument('--full', type=Path, default=CONT[0], help='predictor training report dir (default: the continued w128-l2)')
    p.add_argument('--full-pin', default=CONT[1]); p.add_argument('--adoption', help='dir:pin of the wide-scale-adoption-v1 report; required for a scaled predictor')
    a = p.parse_args(); need(not a.output.exists(), 'PLAN_OUTPUT_EXISTS'); need(a.docs > HOLDOUT, 'PLAN_DOCS')
    a.output.mkdir(parents=True)
    need(file_sha(a.full/'report.json') == a.full_pin and file_sha(DECODE[0]/'report.json') == DECODE[1]
         and file_sha(SNAPPED[0]/'report.json') == SNAPPED[1], 'PLAN_PINS')
    cont = json.loads((a.full/'report.json').read_bytes()); decode_report = json.loads((DECODE[0]/'report.json').read_bytes())
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes())
    if a.adoption is None: adopted = a.full_pin == CONT[1] and cont['adoption']['adopted']
    else:  # a scaled predictor is adopted by its own predeclared test (audit/wide_scale_adoption.py), pinned here
        d, apin = a.adoption.rsplit(':', 1); need(file_sha(Path(d)/'report.json') == apin, 'PLAN_ADOPTION_PIN')
        ad = json.loads((Path(d)/'report.json').read_bytes())
        adopted = ad['schema'] == 'wide-scale-adoption-v1' and ad['complete'] and ad['candidate'] == a.full_pin and ad['adopted'] is True
    need(cont['complete'] and cont['full_epoch'] is True and adopted, 'PLAN_CONTINUED_NOT_ADOPTED')
    need(decode_report['recommended'] == 'sampled_snap', 'PLAN_DECODE_INPUTS')
    gpu_ready(a.output); take_lease('29', 'length-plan-pilot'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = cont['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        model_pin = fingerprint(model.state_dict()); width = model.config['width']
        corpus, *_ = prepare(ROOT); roster = tuple(target.roster)
        pool = Pool(corpus, snapped['pool_documents'], roster, device); need(pool.census == snapped['pool'], 'PLAN_POOL')
        docs = decode_report['documents'][:a.decode_docs] if a.decode_docs else decode_report['documents']
        smoke = bool(a.decode_docs) or a.docs != DOCS or a.steps != STEPS
        result = dict(schema='length-plan-pilot-v1', full=a.full_pin, model=model_pin, decode=DECODE[1], snapped=SNAPPED[1],
                      documents=a.docs, holdout=HOLDOUT, order_seed=ORDER_SEED, steps=a.steps, lr=LR, hidden=HIDDEN, width=width,
                      cap=CAP, rule='n = min(max(round(expm1(y)), 1), cap-1)', smoke=smoke,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/length_plan_pilot.py', 'model/length_plan.py', 'audit/scheduled_sampling_pilot.py',
                             'model/wide_answer_predictor.py')})
        items = {d: corpus.example(d, fitting=False) for d in docs}
        need(all(items[d][0]['side'] == 'development' for d in docs), 'PLAN_DECODE_SIDE')
        # Gate 0: the decoder with no plan is scheduled_sampling_pilot.rollout.
        rows0 = []
        for d in docs[:20]:
            item, request, _ = items[d]; prefix = transfer(item['context'], device)
            codes, capped, _ = rollout(model, prefix, request, target, 20261104+d, device, pool)
            codes2, capped2, _ = decode(model, prefix, request, target, 20261104+d, device, pool)
            rows0.append(len(codes) == len(codes2) and capped == capped2 and all(torch.equal(x, y) for x, y in zip(codes, codes2)))
        result['gate0'] = dict(documents=len(rows0), reproduced=sum(rows0)); print(json.dumps(dict(gate0=result['gate0'])), flush=True)
        need(all(rows0), 'PLAN_GATE0_DECODER_NOT_ROLLOUT')
        # Gate 1: the largest document.
        torch.cuda.reset_peak_memory_stats(); item, request, _ = corpus.example(5796, fitting=False); t = time.perf_counter()
        prefix = transfer(item['context'], device); h = prefix_state(model, prefix, request); true = len(item['answers'])
        c, capped, n = decode(model, prefix, request, target, 20261104+5796, device, pool, lambda hidden: true)
        result['gate1'] = dict(document=5796, atoms=len(item['context'])+true, context=len(item['context']), state=list(h.shape),
                               planned=n, generated=len(c), seconds=time.perf_counter()-t, peak_cuda_bytes=torch.cuda.max_memory_allocated())
        print(json.dumps(dict(gate1=result['gate1'])), flush=True)
        need(tuple(h.shape) == (1, len(roster), width) and bool(torch.isfinite(h).all()) and result['gate1']['atoms'] == 3210
             and len(c) == true and not capped, 'PLAN_GATE1_DOCUMENT')
        del h, item, request, prefix, c
        # States.
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); excluded = set(snapped['pool_documents'])
        order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train) if int(d) not in excluded][:a.docs]
        need(len(order) == a.docs, 'PLAN_TRAIN_DOCUMENTS'); X = []; T = []; t = time.perf_counter()
        with (a.output/'collect.jsonl').open('w') as f:
            for k, d in enumerate(order):
                item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'train', 'PLAN_TRAIN_SIDE')
                X.append(prefix_state(model, transfer(item['context'], device), request)[0]); T.append(len(item['answers']))
                if (k+1) % 1000 == 0 or k+1 == len(order):
                    row = dict(documents=k+1, seconds=round(time.perf_counter()-t)); f.write(json.dumps(row)+'\n'); f.flush()
                    print(json.dumps(row), flush=True)
        X = torch.stack(X).float(); T = np.array(T); y = torch.log1p(torch.tensor(T, dtype=torch.float64)).float().to(device)
        fit = slice(0, a.docs-HOLDOUT); hold = slice(a.docs-HOLDOUT, a.docs)
        result['states'] = dict(documents=len(order), first=order[:5], pool_documents_excluded=len(excluded),
                                seconds=time.perf_counter()-t, true_min=int(T.min()), true_zero=int((T == 0).sum()),
                                true_median=float(np.median(T)), true_mean=float(T.mean()))
        # Arms.
        constant = planned_length(float(np.median(np.log1p(T[fit].astype(np.float64)))), CAP)
        features = X.shape[1]*X.shape[2]; torch.manual_seed(ORDER_SEED); head = LengthHead(features, HIDDEN).to(device)
        flat = X[fit].flatten(1); head.mean.copy_(flat.mean(0)); head.scale.copy_(flat.std(0).clamp_min(1e-6)); del flat
        opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.); t = time.perf_counter(); best = None
        with (a.output/'head-train.jsonl').open('w') as f:
            for step in range(a.steps):
                opt.zero_grad(set_to_none=True); loss = (head(X[fit])-y[fit]).abs().mean()
                need(bool(torch.isfinite(loss)), 'PLAN_TRAIN_NONFINITE'); loss.backward(); opt.step()
                if step == 0 or (step+1) % 250 == 0:
                    with torch.no_grad(): held = float((head(X[hold])-y[hold]).abs().mean())
                    row = dict(step=step+1, fit_l1=float(loss.detach()), holdout_l1=held, seconds=round(time.perf_counter()-t))
                    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True)
                    if best is None or held < best[0]: best = (held, step+1, {k: v.detach().clone() for k, v in head.state_dict().items()})
        head.load_state_dict(best[2]); head.eval().requires_grad_(False)
        path = a.output/'head.pt'; torch.save({k: v.cpu() for k, v in head.state_dict().items()}, path)
        plan = head_plan(head)
        with torch.no_grad(): out = head(X[hold]).double().cpu().tolist()
        hold_n = [planned_length(float(v), CAP) for v in out]
        result['holdout'] = dict(documents=HOLDOUT, constant_L=length_error([constant]*HOLDOUT, T[hold]),
                                 head_L=length_error(hold_n, T[hold]), head_spearman=spearman(np.array(hold_n), T[hold]))
        result['arms'] = dict(constant=dict(length=constant), head=dict(checkpoint=file_sha(path), kept_step=best[1],
                                                                        kept_holdout_l1=best[0], train_seconds=time.perf_counter()-t))
        print(json.dumps(dict(holdout=result['holdout'], constant=constant)), flush=True)
        # Evaluation and gate 2.
        plans = dict(base=None, constant=lambda hidden: constant, head=plan); rows = {k: [] for k in plans}; mism = []
        for d in docs:
            item, request, _ = items[d]; prefix = transfer(item['context'], device); codes = {}
            for name, fn in plans.items():
                c, capped, n = decode(model, prefix, request, target, 20261104+d, device, pool, fn); codes[name] = c
                rows[name].append(dict(document=d, length=len(c), true=len(item['answers']), capped=capped, plan=n))
                if fn is not None:
                    k = min(len(c), len(codes['base']))
                    if len(c) != n or not all(torch.equal(x, y) for x, y in zip(c[:k], codes['base'][:k])): mism.append([d, name])
        result['gate2'] = dict(documents=len(docs), mismatched=mism); print(json.dumps(dict(gate2=result['gate2'])), flush=True)
        need(not mism, 'PLAN_GATE2_PLANNED_NOT_BASE')
        for name, r in rows.items():
            with (a.output/f'free-{name}.jsonl').open('w') as f:
                for x in r: f.write(json.dumps(x)+'\n')
        result['results'] = {k: summary(v) for k, v in rows.items()}
        need(fingerprint(model.state_dict()) == model_pin, 'PLAN_GATE3_PREDICTOR_CHANGED'); result['gate3'] = dict(predictor=model_pin)
        L = {k: v['L'] for k, v in result['results'].items()}
        winner = 'head' if L['head'] < L['base'] and L['head'] < L['constant'] else None
        if winner:  # a smoke winner is marked as such; the chain refuses smoke pilots
            (a.output/'winner').mkdir()
            wpin = write_committed(a.output/'winner'/'report.json', dict(
                schema=SCHEMA, complete=True, smoke=smoke, arm=winner, full=a.full_pin, width=width, features=features, hidden=HIDDEN, cap=CAP,
                head=dict(path=str(path), sha256=file_sha(path)), pilot_results=result['results']))
            loaded = Plan(a.output/'winner', wpin, a.full_pin, width, device); again = []
            for d, r in zip(docs, rows['head']):
                item, request, _ = items[d]; again.append(loaded(prefix_state(model, transfer(item['context'], device), request), CAP)['length'] == r['plan'])
            result['gate4'] = dict(documents=len(again), equal=sum(again)); need(all(again), 'PLAN_GATE4_LOADED_PLAN_DIFFERS')
            result['winner_report'] = wpin
        result.update(winner=winner, complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, winner=winner, L=L)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
