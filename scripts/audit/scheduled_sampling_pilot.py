"""Predeclared scheduled-sampling pilot against early stopping of the wide predictor (#29).

Written 2026-11-05 after wide-answer-scores-full-v1 (report 96e2b127...) and before any arm was
trained. Free running, w128-full (wide-full-training-v1, report e598b7e8...) stops at a median
of 10 against 14 reference atoms and a mean of 31 against 68 (72% of reference positions never
generated), while teacher forced its END head is near perfect (development AUC .996). It has
only ever seen true atoms in its history (exposure bias). Arms, each continuing w128-full's
final checkpoint (weights, AdamW moments, scheduler, noise generator) with exactly its trainer
(audit/wide_capacity_pilot.train_document's loss, windows, optimizer, clip) for UPDATES more
TRAIN documents in one new seeded order that excludes the snap pool's documents:
  continue  p = 0     the control: the same extra training, no substitution
  ss25      p = .25
  ss50      p = .5
Substitution (parallel scheduled sampling): before each update the document is teacher forced
without gradient; then each answer atom independently with probability p is replaced in the
INPUT history by the model's own prediction from the true history before it (region code,
window counts and placement sampled as in decoding, then snapped to the nearest real TRAIN atom
of the sampled region: the sampled_snap rule wide-decoding-check-v1 chose). Every loss target
stays the true atom, code, count and END.
Gates (fail closed, before training, on doc 5796, 3,210 atoms):
  0 with p = 0 this trainer's clipped gradients equal train_document's within 1e-6 (relative
    max); negative control: with p = .5 they differ by more than 1e-3, or the gate is blind.
  1 at p = .5 only answer positions are replaced, context inputs are untouched, and the
    replaced fraction is reported.
  2 the free-running rollout used below reproduces wide-decoding-check-v1's w128-full
    sampled_snap lengths on all its documents exactly (base model, same seeds and pool).
Evaluation per arm and for the base: teacher forced on heldout-teacher-forced-v1's first 300
DEVELOPMENT documents (the pilot's evaluate()); free running (sampled_snap, the 200 documents,
seeds and pool of wide-decoding-check-v1) with P(END) recorded per step. Predeclared criterion:
L = mean over documents of |log((generated+1)/(true+1))|. The winner is the arm among ss25 and
ss50 with the lowest L, if that L is lower than continue's and its development region CE
level 1 is at most continue's + .02 and native energy at most continue's + .01; otherwise there
is no winner. A winner's checkpoint is written as winner/report.json for the public cohort.
CUDA only, under the GPU lease.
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
from torch.nn import functional as F
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.decoding_rule_comparison import CAP, shape
from audit.heldout_teacher_forced import baselines
from audit.legal_complete_answer_consumer import prepare
from audit.snapped_decoding import Pool
from audit.wide_capacity_pilot import (CLIP, HELDOUT, PIPE, ROOT, SAMPLES, WINDOW, evaluate, hiddens, train_document)
from audit.wide_decoding_check import SNAPPED, spearman
from audit.wide_full_training import build
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from text.constellation_corpus import file_sha, need

BASE = (ROOT/'wide-full-training-v1-20261104', 'e598b7e88b7d2733ae5d29cce3909c1c35457dbd83016f44f59ccd520a3541c1')
DECODE = (ROOT/'wide-decoding-check-v1-20261104', '2fa26af52d3ba3aaa23e017384dc50799c253acacd7fcd9a5453f0800d2f11c0')
ARMS = (('continue', 0.), ('ss25', .25), ('ss50', .5))
UPDATES, ORDER_SEED, SS_SEED, GATE_TOL, CONTROL_MIN = 10000, 20261109, 20261110, 1e-6, 1e-3
REGION_MARGIN, NATIVE_MARGIN, HAZARD_STEPS = .02, .01, 16


def substitute(model, item, request, p, pool, target, device, gen):
    """Input frames with each answer atom replaced, with probability p, by the snapped prediction."""
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    if p == 0 or a == 0: return frames, []
    chosen = [c+i for i in (torch.rand(a, generator=gen, device=device) < p).nonzero()[:, 0].tolist()]
    if not chosen: return frames, []
    hidden = hiddens(model, frames, request, WINDOW); placement = model.placement['assembled']
    variances = placement.variances(); inputs = list(frames)
    with torch.no_grad():
        for g in range(0, len(chosen), 64):
            group = chosen[g:g+64]; h = hidden[torch.tensor([q-1 for q in group], device=device)]
            f = model.forecast(h, generator=gen)
            noise = torch.randn(len(group), 1, placement.noise_width, generator=gen, device=device)
            samples = placement(h, f['codes'], f['counts'], noise, target=target)
            for k, q in enumerate(group):
                inputs[q], _, _ = pool.snap({n: samples[k][n][0] for n in model.roster}, f['codes'][k], variances)
    return inputs, chosen


def train_ss(model, opt, item, request, inputs, target, device, gen):
    """audit/wide_capacity_pilot.train_document with the input history separate from the targets."""
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    need(len(inputs) == len(frames), 'SS_INPUT_LENGTH')
    codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
    stream = bind_concat(model.stream(), model.request_projection, request); state = None
    width = model.placement['assembled'].noise_width; log = dict(stop=0., continuation=0., native=0.)
    opt.zero_grad(set_to_none=True)
    for start in range(0, len(frames), WINDOW):
        hidden, state = stream.step(tuple(inputs[start:start+WINDOW]), context='wide-train', offset=start,
                                    state=state, detach_history=True)
        rows = [q for q in range(start, start+len(hidden)) if q >= c-1]
        if not rows: continue
        h = hidden[torch.tensor([q-start for q in rows], device=device)]
        ends = torch.tensor([int(q-(c-1) == a) for q in rows], device=device)
        stop = F.cross_entropy(model.stop_logits(h, 'assembled').double(), ends, reduction='sum')/(a+1)
        loss = stop; log['stop'] += float(stop.detach())
        cont = [q for q in rows if q-(c-1) < a]
        for g in range(0, len(cont), 64):
            group = cont[g:g+64]; index = [q-(c-1) for q in group]
            noise = torch.randn(len(group), SAMPLES, width, generator=gen, device=device)
            out = model.losses(hidden[torch.tensor([q-start for q in group], device=device)], codes[index],
                               {n: x[index] for n, x in counts.items()}, [frames[q+1] for q in group], noise, target=target)
            part = out['loss']*len(group)/a; loss = loss+part; log['continuation'] += float(part.detach())
            log['native'] += float(out['proposals']['assembled']['native']['loss'].detach())*len(group)/a
        need(bool(torch.isfinite(loss)), 'SS_TRAIN_NONFINITE'); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    need(bool(torch.isfinite(norm)), 'SS_TRAIN_GRADIENT'); opt.step()
    return dict(log, grad_norm=float(norm), atoms=len(frames))


def rollout(model, prefix, request, target, seed, device, pool):
    """audit/snapped_decoding.rollout (sampled_snap, assembled) recording P(END) at every decision."""
    placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
    stream = bind_concat(model.stream(), model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed); choice = torch.Generator(device=device).manual_seed(seed+7919)
    state = hidden = None; offset = 0; codes = []; hazard = []
    with torch.no_grad():
        for frame in prefix:
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True); offset += 1
        while len(codes) < CAP:
            p = model.stop_logits(hidden, 'assembled').softmax(-1)[0, 1]; hazard.append(float(p))
            if bool(torch.rand((), generator=choice, device=device) < p): return codes, False, hazard
            forecast = model.forecast(hidden, generator=choice); codes.append(forecast['codes'][0].cpu())
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(hidden, forecast['codes'], forecast['counts'], noise, target=target)[0]
            frame, _, _ = pool.snap({n: sample[n][0].detach() for n in model.roster}, forecast['codes'][0], variances)
            hidden, state = stream.step((frame,), context='snapped', offset=offset, state=state, detach_history=True); offset += 1
    return codes, True, hazard


def free_running(model, corpus, docs, target, device, pool):
    rows = []; model.eval()
    for d in docs:
        item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'SS_DECODE_SIDE')
        codes, capped, hazard = rollout(model, transfer(item['context'], device), request, target, 20261104+d, device, pool)
        rows.append(dict(document=d, length=len(codes), true=len(item['answers']), capped=capped,
                         hazard_first=float(np.mean(hazard[:HAZARD_STEPS])), hazard_mean=float(np.mean(hazard)),
                         **{k: v for k, v in shape(torch.stack(codes).numpy() if codes else []).items() if k != 'length'}))
    model.train(); g = np.array([r['length'] for r in rows]); t = np.array([r['true'] for r in rows])
    return rows, dict(n=len(rows), median=float(np.median(g)), mean=float(g.mean()), p90=float(np.percentile(g, 90)),
                      true_median=float(np.median(t)), true_mean=float(t.mean()), spearman_true_length=spearman(g, t),
                      capped=int(sum(r['capped'] for r in rows)), L=float(np.mean(np.abs(np.log((g+1)/(t+1))))),
                      hazard_first=float(np.mean([r['hazard_first'] for r in rows])),
                      hazard_mean=float(np.mean([r['hazard_mean'] for r in rows])),
                      repeat_rate=float(np.mean([r['repeat_rate'] for r in rows if r['length'] > 1] or [0.])))  # as wide_decoding_check


def restore(model, opt, sched, gen, ck):
    model.load_state_dict(ck['model']); opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); gen.set_state(ck['gen'])


def relative(a, b):
    scale = max(float(x.abs().max()) for x in a) or 1.
    return max(float((x-y).abs().max()) for x, y in zip(a, b))/scale


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--resume', action='store_true')
    p.add_argument('--updates', type=int, default=UPDATES); p.add_argument('--eval', type=int, default=300)
    p.add_argument('--decode-docs', type=int, default=0, help='0 = all of wide-decoding-check-v1 (the run); >0 smoke only')
    a = p.parse_args()
    if a.resume: need(a.output.is_dir(), 'SS_NOTHING_TO_RESUME')
    else: need(not a.output.exists(), 'SS_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(BASE[0]/'report.json') == BASE[1] and file_sha(DECODE[0]/'report.json') == DECODE[1]
         and file_sha(SNAPPED[0]/'report.json') == SNAPPED[1] and file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'SS_PINS')
    base = json.loads((BASE[0]/'report.json').read_bytes()); decode = json.loads((DECODE[0]/'report.json').read_bytes())
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes()); heldout = json.loads((HELDOUT[0]/'report.json').read_bytes())
    need(decode['recommended'] == 'sampled_snap' and decode['full'] == BASE[1], 'SS_DECODE_INPUTS')
    gpu_ready(a.output); take_lease('29', 'scheduled-sampling-pilot'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck_ref = base['final_checkpoint']; need(file_sha(Path(ck_ref['path'])) == ck_ref['sha256'], 'SS_BASE_CHECKPOINT')
        ck = torch.load(ck_ref['path'], map_location='cpu', weights_only=False)
        corpus, *_ = prepare(ROOT); roster = tuple(target.roster)
        pool = Pool(corpus, snapped['pool_documents'], roster, device); need(pool.census == snapped['pool'], 'SS_POOL')
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); excluded = set(snapped['pool_documents'])
        order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train) if int(d) not in excluded][:a.updates]
        decode_docs = decode['documents'][:a.decode_docs] if a.decode_docs else decode['documents']
        result = dict(schema='scheduled-sampling-pilot-v1', base=BASE[1], decode=DECODE[1], heldout=HELDOUT[1], arms=ARMS,
                      updates=len(order), order_seed=ORDER_SEED, ss_seed=SS_SEED, order_first=order[:5],
                      pool_documents_excluded=len(excluded), criterion=dict(metric='mean |log((g+1)/(t+1))|',
                      region_margin=REGION_MARGIN, native_margin=NATIVE_MARGIN), smoke=bool(a.decode_docs) or a.updates != UPDATES,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/scheduled_sampling_pilot.py', 'audit/wide_capacity_pilot.py', 'audit/snapped_decoding.py',
                             'model/wide_answer_predictor.py', 'model/concat_prefix_stream.py')})
        model, opt, sched, gen = build(target, target_pin, device); restore(model, opt, sched, gen, ck)
        # Gates 0 and 1 on doc 5796.
        item, request, _ = corpus.example(5796, fitting=True); frames = transfer((*item['context'], *item['answers']), device)
        need(len(frames) == 3210, 'SS_GATE_DOCUMENT'); grads = {}
        for name, use, pp in (('reference', 'document', 0.), ('p0', 'ss', 0.), ('p50', 'ss', .5)):
            restore(model, opt, sched, gen, ck); sgen = torch.Generator(device=device).manual_seed(SS_SEED)
            if use == 'document': train_document(model, opt, item, request, target, device, gen)
            else:
                inputs, chosen = substitute(model, item, request, pp, pool, target, device, sgen)
                train_ss(model, opt, item, request, inputs, target, device, gen)
                if pp: census = dict(answers=len(item['answers']), replaced=len(chosen), context=len(item['context']),
                                     context_untouched=all(inputs[i] is frames[i] or all(torch.equal(inputs[i][n], frames[i][n])
                                                           for n in roster) for i in range(len(item['context']))),
                                     only_answers=all(q >= len(item['context']) for q in chosen))
            grads[name] = [q.grad.detach().clone() for q in model.parameters() if q.grad is not None]
        g0 = dict(p0=relative(grads['reference'], grads['p0']), control_p50=relative(grads['reference'], grads['p50']),
                  tolerance=GATE_TOL, control_minimum=CONTROL_MIN, tensors=len(grads['reference']))
        result['gate0'] = g0; result['gate1'] = census; print(json.dumps(dict(gate0=g0, gate1=census)), flush=True)
        need(len(grads['p0']) == len(grads['reference']) and g0['p0'] <= GATE_TOL, 'SS_GATE0_TRAINER_NOT_EQUAL')
        need(g0['control_p50'] > CONTROL_MIN, 'SS_GATE0_CONTROL_BLIND')
        need(census['context_untouched'] and census['only_answers'] and census['replaced'] > 0, 'SS_GATE1_SUBSTITUTION')
        del grads; restore(model, opt, sched, gen, ck)
        # Gate 2 and the base row: the free-running rollout reproduces the decoding check.
        dev = heldout['documents']['development'][:a.eval]; tr = heldout['documents']['train'][:a.eval]
        eval_items = [corpus.example(d, fitting=False) for d in dev]
        uni = baselines([corpus.example(d, fitting=False)[0] for d in tr], tuple(target.sizes), roster)
        rows, free = free_running(model, corpus, decode_docs, target, device, pool)
        prior = {r['document']: r['length'] for r in decode['rows'] if r['model'] == 'w128-full' and r['rule'] == 'sampled_snap'}
        mismatch = [r['document'] for r in rows if r['length'] != prior[r['document']]]
        result['gate2'] = dict(documents=len(rows), mismatched=mismatch); print(json.dumps(dict(gate2=result['gate2'])), flush=True)
        need(not mismatch, 'SS_GATE2_ROLLOUT_NOT_REPRODUCED')
        result['results'] = {'base': dict(free=free, teacher_forced=evaluate(model, eval_items, uni, target, device))}
        with (a.output/'free-base.jsonl').open('w') as f:
            for r in rows: f.write(json.dumps(r)+'\n')
        for name, prob in ARMS:
            path = a.output/f'{name}.pt'; done = a.output/f'{name}-trained.json'
            restore(model, opt, sched, gen, ck); sgen = torch.Generator(device=device).manual_seed(SS_SEED)
            if a.resume and done.exists():
                info = json.loads(done.read_bytes()); need(file_sha(path) == info['checkpoint'], 'SS_RESUME_CHECKPOINT')
                model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True)['model']); print(json.dumps(dict(reused=name)), flush=True)
            else:
                t = time.perf_counter(); window = []; replaced = 0
                with (a.output/f'{name}-train.jsonl').open('w') as f:
                    for step, d in enumerate(order):
                        item, request, _ = corpus.example(d, fitting=True)
                        inputs, chosen = substitute(model, item, request, prob, pool, target, device, sgen); replaced += len(chosen)
                        window.append(train_ss(model, opt, item, request, inputs, target, device, gen)); sched.step()
                        if (step+1) % 500 == 0 or step+1 == len(order):
                            agg = {k: float(np.mean([r[k] for r in window])) for k in ('stop', 'continuation', 'native', 'grad_norm')}
                            row = dict(arm=name, step=step+1, seconds=round(time.perf_counter()-t), replaced=replaced, **agg)
                            f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True); window = []
                torch.save(dict(model={k: v.cpu() for k, v in model.state_dict().items()}), path)
                info = dict(checkpoint=file_sha(path), train_seconds=time.perf_counter()-t, replaced=replaced, p=prob)
                write_committed(done, info)
            rows, free = free_running(model, corpus, decode_docs, target, device, pool)
            with (a.output/f'free-{name}.jsonl').open('w') as f:
                for r in rows: f.write(json.dumps(r)+'\n')
            result['results'][name] = dict(p=prob, trained=info, free=free,
                                           teacher_forced=evaluate(model, eval_items, uni, target, device))
            print(json.dumps(dict(arm=name, free=free)), flush=True)
        r = result['results']; tf = lambda n, k: r[n]['teacher_forced']['assembled'][k]
        eligible = [n for n in ('ss25', 'ss50') if r[n]['free']['L'] < r['continue']['free']['L']
                    and tf(n, 'region')[0] <= tf('continue', 'region')[0]+REGION_MARGIN
                    and tf(n, 'native') <= tf('continue', 'native')+NATIVE_MARGIN]
        winner = min(eligible, key=lambda n: r[n]['free']['L']) if eligible else None
        result.update(winner=winner, complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        report = write_committed(a.output/'report.json', result)
        if winner and not result['smoke']:
            (a.output/'winner').mkdir(exist_ok=True)
            write_committed(a.output/'winner'/'report.json', dict(
                schema='scheduled-sampling-winner-v1', complete=True, arm=winner, pilot=report, base=BASE[1],
                final_checkpoint=dict(path=str(a.output/f'{winner}.pt'), sha256=r[winner]['trained']['checkpoint'])))
        print(json.dumps(dict(complete=True, winner=winner, L={n: v['free']['L'] for n, v in r.items()})), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
