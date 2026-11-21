"""Predeclared stop-head pilot: the END head trained on the model's own free-running states (#29).

Written 2026-11-05 after scheduled-sampling-pilot-v1 (report e9b781e5...) and before any arm
was trained. That pilot measured, on wide-decoding-check-v1's 200 DEVELOPMENT documents, that
w128-full free running stops early (L = mean |log((g+1)/(t+1))| 1.093, median 12 against 16)
with P(END) about .13 over the first 16 generated steps, while teacher forced its END head puts
about .005 on continue rows; ten thousand more updates, with or without scheduled sampling,
did not repair it. The early stops come from states the model reaches only on its own outputs.
Here only the END head (model.ending, six Linear(width, 2)) is trained; every other weight of
w128-full (wide-full-training-v1, report e598b7e8...) stays frozen, so region, window-count and
placement are unchanged by construction (gate 3).
States. For DOCS TRAIN documents outside the snap pool's documents (seeded order): the
free-running states of w128-full from the document's context under the sampled_snap rule
(scheduled_sampling_pilot.rollout, same per-document seed rule 20261104+d) with END never taken:
the state after k generated atoms for k = 0..min(t, HORIZON), labelled END iff k == t (t the true
answer length); and the teacher-forced states at the answer positions (the trainer's END rows).
These states do not depend on the END head, so they are collected once.
Arms, each from w128-full's END head, full-batch AdamW (lr LR, no decay) for STEPS steps; each
document's rows weighted 1/rows:
  teacher  teacher-forced rows only (the control: same optimiser, no free-running states)
  mixed    mean of the teacher-forced loss and the free-running loss
Gates (fail closed):
  0 reproduction: on the first 20 decoding documents, the state collector's generated codes
    and per-step P(END) equal scheduled_sampling_pilot.rollout's exactly up to its length.
  1 memory: the collector on doc 5796 (3,210 atoms; HORIZON+1 free states, 3,209 teacher rows).
  2 the base free-running rollout reproduces wide-decoding-check-v1's lengths on all documents.
  3 after training, every non-END weight equals w128-full's, and the arm's teacher-forced region
    CE and native energy equal the base's exactly.
Evaluation per arm and base: free running (sampled_snap, the 200 documents, seeds and pool of
wide-decoding-check-v1) and teacher forced (the first 300 DEVELOPMENT documents of
heldout-teacher-forced-v1), as in scheduled-sampling-pilot-v1. Predeclared criterion: mixed wins
iff its L is lower than the base's and than teacher's, and its teacher-forced END AUC is at least
the base's minus AUC_MARGIN; otherwise there is no winner. A winner is written as
winner/report.json (schema stop-head-winner-v1) for the public cohort. CUDA only, under the lease.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from torch.nn import functional as F
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.heldout_teacher_forced import baselines
from audit.legal_complete_answer_consumer import prepare
from audit.scheduled_sampling_pilot import BASE, DECODE, free_running, rollout
from audit.snapped_decoding import Pool
from audit.wide_capacity_pilot import HELDOUT, PIPE, ROOT, WINDOW, evaluate, hiddens
from audit.wide_decoding_check import SNAPPED, wide
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.native_population_training import fingerprint
from model.task_answer_training import extension
from text.constellation_corpus import file_sha, need

SS = (ROOT/'scheduled-sampling-pilot-v1-20261105-r3', 'e9b781e5413219fcd20e393bd57339ebf2e5a0607d47b799e1bfd71e16bcf32a')
DOCS, HORIZON, ORDER_SEED, STEPS, LR, AUC_MARGIN = 4000, 256, 20261113, 3000, 1e-3, .005
ARMS = ('teacher', 'mixed')


def own_states(model, prefix, request, target, device, pool, seed, steps):
    """scheduled_sampling_pilot.rollout with END never taken: states after k = 0..steps generated atoms."""
    placement = model.placement['assembled']; variances = placement.variances()
    stream = bind_concat(model.stream(), model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed); choice = torch.Generator(device=device).manual_seed(seed+7919)
    state = hidden = None; offset = 0; codes = []; hazard = []; states = []
    with torch.no_grad():
        for frame in prefix:
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True); offset += 1
        while True:
            states.append(hidden[0].clone()); hazard.append(float(model.stop_logits(hidden, 'assembled').softmax(-1)[0, 1]))
            if len(codes) == steps: break
            torch.rand((), generator=choice, device=device)  # the END draw rollout makes, consumed and ignored
            forecast = model.forecast(hidden, generator=choice); codes.append(forecast['codes'][0].cpu())
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(hidden, forecast['codes'], forecast['counts'], noise, target=target)[0]
            frame, _, _ = pool.snap({n: sample[n][0].detach() for n in model.roster}, forecast['codes'][0], variances)
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True); offset += 1
    return torch.stack(states), codes, hazard


def document_rows(model, corpus, d, target, device, pool):
    item, request, _ = corpus.example(d, fitting=True); c, a = len(item['context']), len(item['answers'])
    free, _, _ = own_states(model, transfer(item['context'], device), request, target, device, pool, 20261104+d, min(a, HORIZON))
    yf = torch.zeros(len(free), dtype=torch.long, device=device)
    if a <= HORIZON: yf[a] = 1
    frames = transfer((*item['context'], *item['answers']), device)
    tf = hiddens(model, frames, request, WINDOW)[c-1:c+a]; yt = torch.zeros(a+1, dtype=torch.long, device=device); yt[a] = 1
    return free, yf, tf, yt


def weighted_ce(model, x, y, w):
    return (F.cross_entropy(model.stop_logits(x, 'assembled').double(), y, reduction='none')*w).sum()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--docs', type=int, default=DOCS)
    p.add_argument('--steps', type=int, default=STEPS); p.add_argument('--eval', type=int, default=300)
    p.add_argument('--decode-docs', type=int, default=0, help='0 = all of wide-decoding-check-v1 (the run); >0 smoke only')
    a = p.parse_args(); need(not a.output.exists(), 'STOP_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(BASE[0]/'report.json') == BASE[1] and file_sha(DECODE[0]/'report.json') == DECODE[1]
         and file_sha(SNAPPED[0]/'report.json') == SNAPPED[1] and file_sha(HELDOUT[0]/'report.json') == HELDOUT[1]
         and file_sha(SS[0]/'report.json') == SS[1], 'STOP_PINS')
    base = json.loads((BASE[0]/'report.json').read_bytes()); decode = json.loads((DECODE[0]/'report.json').read_bytes())
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes()); heldout = json.loads((HELDOUT[0]/'report.json').read_bytes())
    need(decode['recommended'] == 'sampled_snap' and decode['full'] == BASE[1], 'STOP_DECODE_INPUTS')
    gpu_ready(a.output); take_lease('29', 'stop-head-pilot'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = base['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        base_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        frozen = lambda: fingerprint({k: v for k, v in model.state_dict().items() if not k.startswith('ending.')})
        frozen_pin = frozen(); corpus, *_ = prepare(ROOT); roster = tuple(target.roster)
        pool = Pool(corpus, snapped['pool_documents'], roster, device); need(pool.census == snapped['pool'], 'STOP_POOL')
        decode_docs = decode['documents'][:a.decode_docs] if a.decode_docs else decode['documents']
        result = dict(schema='stop-head-pilot-v1', base=BASE[1], decode=DECODE[1], heldout=HELDOUT[1], scheduled_sampling=SS[1],
                      arms=ARMS, documents=a.docs, horizon=HORIZON, order_seed=ORDER_SEED, steps=a.steps, lr=LR,
                      auc_margin=AUC_MARGIN, smoke=bool(a.decode_docs) or a.docs != DOCS or a.steps != STEPS,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/stop_head_pilot.py', 'audit/scheduled_sampling_pilot.py', 'audit/wide_capacity_pilot.py',
                             'model/wide_answer_predictor.py')})
        # Gate 0: the collector reproduces the rollout (codes and P(END)) on 20 decoding documents.
        rows0 = []
        for d in decode_docs[:20]:
            item, request, _ = corpus.example(d, fitting=False); prefix = transfer(item['context'], device)
            codes, capped, hazard = rollout(model, prefix, request, target, 20261104+d, device, pool)
            _, codes2, hazard2 = own_states(model, prefix, request, target, device, pool, 20261104+d, len(codes))
            rows0.append(dict(document=d, length=len(codes), codes_equal=all(torch.equal(x, y) for x, y in zip(codes, codes2))
                              and len(codes2) == len(codes), hazard_equal=hazard2[:len(hazard)] == hazard))
        result['gate0'] = dict(documents=len(rows0), reproduced=sum(r['codes_equal'] and r['hazard_equal'] for r in rows0))
        print(json.dumps(dict(gate0=result['gate0'])), flush=True)
        need(result['gate0']['reproduced'] == len(rows0), 'STOP_GATE0_COLLECTOR_NOT_ROLLOUT')
        # Gate 1: the largest document.
        torch.cuda.reset_peak_memory_stats(); free, yf, tf, yt = document_rows(model, corpus, 5796, target, device, pool)
        result['gate1'] = dict(document=5796, free_states=len(free), teacher_states=len(tf), end_labels=int(yf.sum()+yt.sum()),
                               peak_cuda_bytes=torch.cuda.max_memory_allocated())
        print(json.dumps(dict(gate1=result['gate1'])), flush=True)
        need(len(free) == HORIZON+1 and len(tf) == 3209 and int(yt.sum()) == 1, 'STOP_GATE1_DOCUMENT'); del free, yf, tf, yt
        # Gate 2 and the base row.
        dev = heldout['documents']['development'][:a.eval]; tr = heldout['documents']['train'][:a.eval]
        eval_items = [corpus.example(d, fitting=False) for d in dev]
        uni = baselines([corpus.example(d, fitting=False)[0] for d in tr], tuple(target.sizes), roster)
        rows, free_base = free_running(model, corpus, decode_docs, target, device, pool)
        prior = {r['document']: r['length'] for r in decode['rows'] if r['model'] == 'w128-full' and r['rule'] == 'sampled_snap'}
        mismatch = [r['document'] for r in rows if r['length'] != prior[r['document']]]
        result['gate2'] = dict(documents=len(rows), mismatched=mismatch); print(json.dumps(dict(gate2=result['gate2'])), flush=True)
        need(not mismatch, 'STOP_GATE2_ROLLOUT_NOT_REPRODUCED')
        result['results'] = {'base': dict(free=free_base, teacher_forced=evaluate(model, eval_items, uni, target, device))}
        # States.
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); excluded = set(snapped['pool_documents'])
        order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train) if int(d) not in excluded][:a.docs]
        X = dict(free=[], teacher=[]); Y = dict(free=[], teacher=[]); W = dict(free=[], teacher=[]); t = time.perf_counter()
        with (a.output/'collect.jsonl').open('w') as f:
            for k, d in enumerate(order):
                free, yf, tf, yt = document_rows(model, corpus, d, target, device, pool)
                for key, x, y in (('free', free, yf), ('teacher', tf, yt)):
                    X[key].append(x); Y[key].append(y); W[key].append(torch.full((len(x),), 1/len(x), dtype=torch.float64, device=device))
                if (k+1) % 500 == 0 or k+1 == len(order):
                    row = dict(documents=k+1, seconds=round(time.perf_counter()-t), free_states=sum(len(x) for x in X['free']),
                               teacher_states=sum(len(x) for x in X['teacher']), free_end=int(sum(int(y.sum()) for y in Y['free'])))
                    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True)
        X = {k: torch.cat(v) for k, v in X.items()}; Y = {k: torch.cat(v) for k, v in Y.items()}
        W = {k: torch.cat(v)/len(order) for k, v in W.items()}
        result['states'] = dict(documents=len(order), first=order[:5], pool_documents_excluded=len(excluded),
                                seconds=time.perf_counter()-t, free=len(X['free']), free_end=int(Y['free'].sum()),
                                teacher=len(X['teacher']), teacher_end=int(Y['teacher'].sum()))
        # Arms.
        for name in ARMS:
            model.load_state_dict(base_state, strict=True); model.requires_grad_(False); head = model.ending.requires_grad_(True)
            opt = torch.optim.AdamW(head.parameters(), lr=LR, weight_decay=0.); t = time.perf_counter()
            with (a.output/f'{name}-train.jsonl').open('w') as f:
                for step in range(a.steps):
                    opt.zero_grad(set_to_none=True)
                    loss = weighted_ce(model, X['teacher'], Y['teacher'], W['teacher'])
                    free_loss = weighted_ce(model, X['free'], Y['free'], W['free'])
                    total = loss if name == 'teacher' else (loss+free_loss)/2
                    need(bool(torch.isfinite(total)), 'STOP_TRAIN_NONFINITE'); total.backward(); opt.step()
                    if step == 0 or (step+1) % 250 == 0:
                        row = dict(arm=name, step=step+1, teacher_loss=float(loss.detach()), free_loss=float(free_loss.detach()),
                                   seconds=round(time.perf_counter()-t))
                        f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True)
            model.requires_grad_(False)
            need(frozen() == frozen_pin, 'STOP_GATE3_FROZEN_WEIGHTS_CHANGED')
            path = a.output/f'{name}.pt'; torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}), path)
            rows, free = free_running(model, corpus, decode_docs, target, device, pool)
            with (a.output/f'free-{name}.jsonl').open('w') as f:
                for r in rows: f.write(json.dumps(r)+'\n')
            tfm = evaluate(model, eval_items, uni, target, device)
            b = result['results']['base']['teacher_forced']['assembled']
            need(tfm['assembled']['region'] == b['region'] and tfm['assembled']['native'] == b['native'], 'STOP_GATE3_TEACHER_FORCED_CHANGED')
            result['results'][name] = dict(checkpoint=file_sha(path), train_seconds=time.perf_counter()-t, free=free, teacher_forced=tfm)
            print(json.dumps(dict(arm=name, free=free, auc=tfm['assembled']['stop']['auc'])), flush=True)
        result['gate3'] = dict(frozen_weights=frozen_pin, teacher_forced_region_native_identical=True)
        r = result['results']; L = {n: r[n]['free']['L'] for n in r}; auc = {n: r[n]['teacher_forced']['assembled']['stop']['auc'] for n in r}
        winner = 'mixed' if L['mixed'] < L['base'] and L['mixed'] < L['teacher'] and auc['mixed'] >= auc['base']-AUC_MARGIN else None
        result.update(winner=winner, complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        report = write_committed(a.output/'report.json', result)
        if winner and not result['smoke']:
            (a.output/'winner').mkdir()
            write_committed(a.output/'winner'/'report.json', dict(
                schema='stop-head-winner-v1', complete=True, arm=winner, pilot=report, base=BASE[1],
                final_checkpoint=dict(path=str(a.output/f'{winner}.pt'), sha256=r[winner]['checkpoint'])))
        print(json.dumps(dict(complete=True, winner=winner, L=L, auc=auc)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
