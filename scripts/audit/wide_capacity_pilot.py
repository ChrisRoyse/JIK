"""Predeclared capacity pilot for the answer predictor (#29).

Written 2026-11-03 before any arm was trained. heldout-teacher-forced-v1 measured that the v4
predictor (width 32, one layer, copied from the frozen codebook model) does not overfit
(train = development within ~0.03 nats), gains 0.27-0.44 nats from context on region codes,
and only ~1% on native placement. This pilot asks whether capacity is the limit.

Arms (model/wide_answer_predictor.py, shared architecture, fresh initialisation, seed fixed):
  w32-l1   width 32,  2 heads, 1 layer   (the v4 shape; controls for the trainer change)
  w128-l2  width 128, 4 heads, 2 layers
  w256-l4  width 256, 8 heads, 4 layers
Each arm trains on the same UPDATES TRAIN documents (seeded permutation), one document per
update, the v4 loss (mean END cross-entropy over decisions + mean region/count/native loss over
transitions), AdamW lr 3e-4 (linear warm-up 500 updates), weight decay 0.01, gradient-norm
clip 1.0. Teacher forcing runs in windows of WINDOW atoms through the concatenated stream with
detached earlier history (truncated backpropagation through time).
Gate 0 (fail closed, before training): on doc 5796 (3,210 atoms, the largest TRAIN document),
windowed hidden states equal one-atom-at-a-time hidden states within 1e-4 for a fresh w256-l4.
Evaluation: the first EVAL documents of heldout-teacher-forced-v1's DEVELOPMENT sample, with that
script's own document/summary code, for every arm and for the v4 shared checkpoint in the same
run. Reported, not gated: region CE per level, native energy loss, shuffled-context gaps, END
log-loss/AUC. CUDA only, under the GPU lease.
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
from audit.heldout_teacher_forced import baselines, document, summary
from audit.legal_complete_answer_consumer import prepare
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.complete_answer_evaluation import EvaluationCheckpoint
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from text.constellation_corpus import file_sha, need

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
PIPE = ROOT/'interleaved-pipeline-v4-20261031/evaluation/full'
HELDOUT = (ROOT/'heldout-teacher-forced-v1-20261103', 'c69ad66ce39c07ae6a76ff8531df39d5ee2f03edb107cabfc09b9ab525c6cc09')
ARMS = (dict(name='w32-l1', width=32, heads=2, layers=1), dict(name='w128-l2', width=128, heads=4, layers=2),
        dict(name='w256-l4', width=256, heads=8, layers=4))
WINDOW, LR, WARMUP, DECAY, CLIP, SAMPLES, SEED, TOL = 64, 3e-4, 500, .01, 1., 4, 20261106, 1e-4


def hiddens(model, frames, request, window):
    stream = bind_concat(model.stream(), model.request_projection, request); state = None; out = []
    with torch.no_grad():
        for start in range(0, len(frames), window):
            h, state = stream.step(tuple(frames[start:start+window]), context='gate', offset=start, state=state,
                                   detach_history=True)
            out.append(h)
    return torch.cat(out)


def train_document(model, opt, item, request, target, device, gen):
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
    stream = bind_concat(model.stream(), model.request_projection, request); state = None
    width = model.placement['assembled'].noise_width; log = dict(stop=0., continuation=0., native=0.)
    opt.zero_grad(set_to_none=True)
    for start in range(0, len(frames), WINDOW):
        hidden, state = stream.step(tuple(frames[start:start+WINDOW]), context='wide-train', offset=start,
                                    state=state, detach_history=True)
        rows = [p for p in range(start, start+len(hidden)) if p >= c-1]
        if not rows: continue
        h = hidden[torch.tensor([p-start for p in rows], device=device)]
        ends = torch.tensor([int(p-(c-1) == a) for p in rows], device=device)
        stop = F.cross_entropy(model.stop_logits(h, 'assembled').double(), ends, reduction='sum')/(a+1)
        loss = stop; log['stop'] += float(stop.detach())
        cont = [p for p in rows if p-(c-1) < a]
        for g in range(0, len(cont), 64):
            group = cont[g:g+64]; index = [p-(c-1) for p in group]
            noise = torch.randn(len(group), SAMPLES, width, generator=gen, device=device)
            out = model.losses(hidden[torch.tensor([p-start for p in group], device=device)], codes[index],
                               {n: x[index] for n, x in counts.items()}, [frames[p+1] for p in group], noise, target=target)
            part = out['loss']*len(group)/a; loss = loss+part; log['continuation'] += float(part.detach())
            log['native'] += float(out['proposals']['assembled']['native']['loss'].detach())*len(group)/a
        need(bool(torch.isfinite(loss)), 'WIDE_TRAIN_NONFINITE'); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    need(bool(torch.isfinite(norm)), 'WIDE_TRAIN_GRADIENT'); opt.step()
    return dict(log, grad_norm=float(norm), atoms=len(frames))


def evaluate(model, items, uni, target, device):
    model.eval(); records = []; previous = None
    for item, request, _ in items:
        rec, hs = document(model, item, request, target, device, previous); previous = hs; records += rec
    model.train()
    return summary(records, [i for i, _, _ in items], uni, tuple(target.roster), tuple(target.sizes))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--updates', type=int, default=20000)
    p.add_argument('--eval', type=int, default=300); p.add_argument('--arms', default=','.join(a['name'] for a in ARMS))
    a = p.parse_args(); need(not a.output.exists(), 'WIDE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'WIDE_HELDOUT_PIN')
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes()); arms = [x for x in ARMS if x['name'] in a.arms.split(',')]
    gpu_ready(a.output); take_lease('29', 'wide-capacity-pilot'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT)
        result = dict(schema='wide-capacity-pilot-v1', arms=arms, updates=a.updates, window=WINDOW, lr=LR, warmup=WARMUP,
                      decay=DECAY, clip=CLIP, samples=SAMPLES, seed=SEED, heldout=HELDOUT[1], request=file_sha(PIPE/'request.json'),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in ('audit/wide_capacity_pilot.py',
                            'model/wide_answer_predictor.py', 'model/concat_prefix_stream.py', 'audit/heldout_teacher_forced.py')})
        # Gate 0: windowed teacher forcing equals one-atom steps on the largest TRAIN document.
        item, request, _ = corpus.example(5796, fitting=True); frames = transfer((*item['context'], *item['answers']), device)
        need(len(frames) == 3210, 'WIDE_GATE_DOCUMENT'); big = ARMS[-1]
        probe = WideAnswerModel(target, target_pin=target_pin, width=big['width'], heads=big['heads'], layers=big['layers'],
                                seed=SEED).to(device)
        with torch.no_grad():  # a fresh model has zero request paths; perturb them so the gate covers that path
            for q in probe.request_projection.parameters(): q.normal_(0, .02)
        t = time.perf_counter(); stepwise = hiddens(probe, frames, request, 1); step_s = time.perf_counter()-t
        t = time.perf_counter(); windowed = hiddens(probe, frames, request, WINDOW); window_s = time.perf_counter()-t
        gap = float((stepwise-windowed).abs().max()); del probe, stepwise, windowed
        result['gate0'] = dict(document=5796, atoms=3210, max_hidden=gap, tolerance=TOL, stepwise_seconds=step_s,
                               windowed_seconds=window_s)
        print(json.dumps(result['gate0']), flush=True); need(gap <= TOL, 'WIDE_GATE0_WINDOWED_NOT_EQUAL')
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        order = [int(d) for d in np.random.default_rng(SEED).permutation(train)[:a.updates]]
        dev = heldout['documents']['development'][:a.eval]; tr = heldout['documents']['train'][:a.eval]
        eval_items = [corpus.example(d, fitting=False) for d in dev]
        uni = baselines([corpus.example(d, fitting=False)[0] for d in tr], tuple(target.sizes), tuple(target.roster))
        result['evaluation_documents'] = dev; result['results'] = {}
        v4 = m['checkpoints']['shared']
        ck = EvaluationCheckpoint(v4['reference']['path'], v4['reference'], v4['metadata'], runtime, target, target_pin, device=device)
        result['results']['v4-shared'] = dict(evaluation=evaluate(ck.model, eval_items, uni, target, device)); del ck
        print(json.dumps(dict(arm='v4-shared', evaluated=True)), flush=True)
        for arm in arms:
            model = WideAnswerModel(target, target_pin=target_pin, width=arm['width'], heads=arm['heads'],
                                    layers=arm['layers'], seed=SEED).to(device); model.train()
            params = sum(q.numel() for q in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/WARMUP))
            gen = torch.Generator(device=device).manual_seed(SEED+7); t = time.perf_counter(); window = []
            with (a.output/f"{arm['name']}-train.jsonl").open('w') as f:
                for step, d in enumerate(order):
                    item, request, _ = corpus.example(d, fitting=True)
                    row = train_document(model, opt, item, request, target, device, gen); sched.step(); window.append(row)
                    if (step+1) % 500 == 0 or step+1 == len(order):
                        agg = {k: float(np.mean([r[k] for r in window])) for k in ('stop', 'continuation', 'native', 'grad_norm')}
                        f.write(json.dumps(dict(step=step+1, seconds=time.perf_counter()-t, **agg))+'\n'); f.flush()
                        print(json.dumps(dict(arm=arm['name'], step=step+1, seconds=round(time.perf_counter()-t), **agg)), flush=True)
                        window = []
            train_s = time.perf_counter()-t; path = a.output/f"{arm['name']}.pt"
            torch.save(dict(arm=arm, state={k: v.cpu() for k, v in model.state_dict().items()}), path)
            result['results'][arm['name']] = dict(parameters=params, train_seconds=train_s, checkpoint=file_sha(path),
                                                  evaluation=evaluate(model, eval_items, uni, target, device))
            print(json.dumps(dict(arm=arm['name'], evaluated=True, parameters=params)), flush=True)
            del model, opt; torch.cuda.empty_cache()
        result.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, seconds=result['seconds'])))
    finally:
        release_lease()


if __name__ == '__main__':
    main()
