"""Predeclared full-data training of the w128-l2 answer predictor (#29).

Written 2026-11-04 after wide-capacity-pilot-v2 (report 33b7ede7...) and before this run.
That pilot measured, at 20,000 updates, that w128-l2 had the lowest development region CE
(1.223/2.195/2.681 against v4-shared 1.283/2.466/2.980) and END AUC .993. This run trains
the same arm with exactly the pilot's trainer (audit/wide_capacity_pilot.train_document:
AdamW lr 3e-4, 500-update linear warm-up then constant, weight decay .01, clip 1.0, windowed
TBPTT of 64 atoms, the v4 loss) for one epoch over all TRAIN documents, in the pilot's
seeded order (the pilot's 20,000 are its first 20,000). Nothing is tuned here.

Gates (fail closed, before training, both on doc 5796, the largest TRAIN document, 3,210 atoms):
  0  windowed teacher forcing equals one-atom steps within 1e-4 for a fresh w128-l2 with a
     perturbed request path (as in the pilot).
  1  resume equivalence: updates [5796, order[0], order[1]] run straight through equal the
     same updates with a save/load (this script's own checkpoint code) after the second:
     relative max difference of parameters and of both AdamW moments <= 1e-3, and the
     noise generator state identical. Negative control: loading the model weights only
     (fresh optimizer and generator) must differ by > 1e-2 in the first moment, or the gate
     cannot see a broken resume and the run fails closed.
Checkpoints every CHECKPOINT updates (model, optimizer, scheduler, noise generator, step,
code and order pins), written to a temporary name, fsynced and renamed; --resume continues
from the newest one and refuses if any pinned code file changed.
Evaluation at the end, with the pilot's own evaluate(): the 300 DEVELOPMENT and 300 TRAIN
documents of heldout-teacher-forced-v1, unigram baselines from those TRAIN documents.
Reported, not gated. CUDA only, under the GPU lease.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.heldout_teacher_forced import baselines
from audit.legal_complete_answer_consumer import prepare
from audit.wide_capacity_pilot import (ARMS, DECAY, HELDOUT, LR, PIPE, ROOT, SEED, TOL, WARMUP, WINDOW, evaluate,
                                       hiddens, train_document)
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from text.constellation_corpus import file_sha, need

ARM = next(a for a in ARMS if a['name'] == 'w128-l2')
PILOT = (ROOT/'wide-capacity-pilot-v2-20261104', '33b7ede707190879d2b1d3091e829ed4451f63e3f03825afb9cc6bae9032f8fd')
CHECKPOINT, LOG_EVERY, RESUME_TOL, CONTROL_MIN = 2000, 500, 1e-3, 1e-2
CODE = ('audit/wide_full_training.py', 'audit/wide_capacity_pilot.py', 'model/wide_answer_predictor.py',
        'model/concat_prefix_stream.py', 'audit/heldout_teacher_forced.py')


def build(target, target_pin, device):
    model = WideAnswerModel(target, target_pin=target_pin, width=ARM['width'], heads=ARM['heads'],
                            layers=ARM['layers'], seed=SEED).to(device); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/WARMUP))
    gen = torch.Generator(device=device).manual_seed(SEED+7)
    return model, opt, sched, gen


def save(path, step, model, opt, sched, gen, pins):
    tmp = path.with_suffix('.tmp')
    with tmp.open('xb') as f:
        torch.save(dict(step=step, model={k: v.cpu() for k, v in model.state_dict().items()}, opt=opt.state_dict(),
                        sched=sched.state_dict(), gen=gen.get_state(), pins=pins), f)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path); return file_sha(path)


def load(path, model, opt, sched, gen, pins, *, weights_only=False):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    need(ck['pins'] == pins, 'WIDE_FULL_RESUME_PINS_CHANGED')
    model.load_state_dict(ck['model'])
    if not weights_only:
        opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); gen.set_state(ck['gen'])
    return ck['step']


def steps(corpus, docs, model, opt, sched, gen, target, device):
    rows = []
    for d in docs:
        item, request, _ = corpus.example(d, fitting=True)
        rows.append(train_document(model, opt, item, request, target, device, gen)); sched.step()
    return rows


def relative(a, b):
    scale = max(float(x.abs().max()) for x in a) or 1.
    return max(float((x-y).abs().max()) for x, y in zip(a, b))/scale


def moments(opt, key):
    return [opt.state[p][key].detach().clone() for g in opt.param_groups for p in g['params'] if p in opt.state]


def gate1(corpus, order, target, target_pin, device, output, pins):
    docs = [5796, order[0], order[1]]
    a = build(target, target_pin, device); steps(corpus, docs, *a, target, device)
    b = build(target, target_pin, device); steps(corpus, docs[:2], *b, target, device)
    path = output/'gate1-checkpoint.pt'; save(path, 2, *b, pins)
    b2 = build(target, target_pin, device); load(path, *b2, pins); steps(corpus, docs[2:], *b2, target, device)
    c = build(target, target_pin, device); load(path, *c, pins, weights_only=True); steps(corpus, docs[2:], *c, target, device)
    params = lambda m: [p.detach() for p in m.parameters() if p.requires_grad]
    out = dict(documents=docs, tolerance=RESUME_TOL, control_minimum=CONTROL_MIN,
               params=relative(params(a[0]), params(b2[0])), exp_avg=relative(moments(a[1], 'exp_avg'), moments(b2[1], 'exp_avg')),
               exp_avg_sq=relative(moments(a[1], 'exp_avg_sq'), moments(b2[1], 'exp_avg_sq')),
               generator_equal=bool(torch.equal(a[3].get_state(), b2[3].get_state())),
               control_exp_avg=relative(moments(a[1], 'exp_avg'), moments(c[1], 'exp_avg')),
               scheduler_equal=a[2].state_dict()['last_epoch'] == b2[2].state_dict()['last_epoch'])
    print(json.dumps(dict(gate1=out)), flush=True)
    need(max(out['params'], out['exp_avg'], out['exp_avg_sq']) <= RESUME_TOL and out['generator_equal']
         and out['scheduler_equal'], 'WIDE_FULL_GATE1_RESUME_NOT_EQUAL')
    need(out['control_exp_avg'] > CONTROL_MIN, 'WIDE_FULL_GATE1_CONTROL_BLIND')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--resume', action='store_true')
    p.add_argument('--updates', type=int, default=0, help='0 = every TRAIN document (the run); >0 only for a smoke test')
    p.add_argument('--eval', type=int, default=300)
    a = p.parse_args()
    if a.resume: need(a.output.is_dir() and any(a.output.glob('checkpoint-*.pt')), 'WIDE_FULL_NOTHING_TO_RESUME')
    else: need(not a.output.exists(), 'WIDE_FULL_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'WIDE_FULL_HELDOUT_PIN')
    need(file_sha(PILOT[0]/'report.json') == PILOT[1], 'WIDE_FULL_PILOT_PIN')
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes())
    gpu_ready(a.output); take_lease('29', 'wide-full-training'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT)
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        order = [int(d) for d in np.random.default_rng(SEED).permutation(train)]
        if a.updates: order = order[:a.updates]
        pins = dict(code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, arm=ARM, seed=SEED,
                    order=hashlib.sha256(json.dumps(order).encode()).hexdigest(), request=file_sha(PIPE/'request.json'),
                    heldout=HELDOUT[1], pilot=PILOT[1])
        model, opt, sched, gen = build(target, target_pin, device); start = 0
        if a.resume:
            for stale in a.output.glob('checkpoint-*.tmp'): stale.unlink()  # a save interrupted before its rename
            latest = max(a.output.glob('checkpoint-*.pt'))
            start = load(latest, model, opt, sched, gen, pins)
            print(json.dumps(dict(resumed=latest.name, step=start)), flush=True)
        else:
            item, request, _ = corpus.example(5796, fitting=True); frames = transfer((*item['context'], *item['answers']), device)
            need(len(frames) == 3210, 'WIDE_FULL_GATE_DOCUMENT')
            probe, *_ = build(target, target_pin, device)
            with torch.no_grad():
                for q in probe.request_projection.parameters(): q.normal_(0, .02)
            stepwise = hiddens(probe, frames, request, 1); windowed = hiddens(probe, frames, request, WINDOW)
            gap = float((stepwise-windowed).abs().max()); del probe, stepwise, windowed
            g0 = dict(document=5796, atoms=3210, max_hidden=gap, tolerance=TOL)
            print(json.dumps(dict(gate0=g0)), flush=True); need(gap <= TOL, 'WIDE_FULL_GATE0_WINDOWED_NOT_EQUAL')
            g1 = gate1(corpus, order, target, target_pin, device, a.output, pins)
            write_committed(a.output/'gates.json', dict(gate0=g0, gate1=g1, pins=pins)); torch.cuda.empty_cache()
        t = time.perf_counter(); window = []
        with (a.output/'train.jsonl').open('a') as f:
            for step in range(start, len(order)):
                item, request, _ = corpus.example(order[step], fitting=True)
                window.append(train_document(model, opt, item, request, target, device, gen)); sched.step()
                done = step+1
                if done % LOG_EVERY == 0 or done == len(order):
                    agg = {k: float(np.mean([r[k] for r in window])) for k in ('stop', 'continuation', 'native', 'grad_norm')}
                    row = dict(step=done, seconds=round(time.perf_counter()-t), **agg)
                    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True); window = []
                if done % CHECKPOINT == 0 or done == len(order):
                    sha = save(a.output/f'checkpoint-{done:06d}.pt', done, model, opt, sched, gen, pins)
                    print(json.dumps(dict(checkpoint=done, sha256=sha)), flush=True)
        final = a.output/f'checkpoint-{len(order):06d}.pt'
        dev = heldout['documents']['development'][:a.eval]; tr = heldout['documents']['train'][:a.eval]
        uni = baselines([corpus.example(d, fitting=False)[0] for d in tr], tuple(target.sizes), tuple(target.roster))
        evaluation = {}
        for side, docs in (('development', dev), ('train', tr)):
            items = [corpus.example(d, fitting=False) for d in docs]
            need(all(i['side'] == side for i, _, _ in items), 'WIDE_FULL_EVAL_SIDE')
            evaluation[side] = evaluate(model, items, uni, target, device)
            print(json.dumps(dict(evaluated=side)), flush=True)
        result = dict(schema='wide-full-training-v1', arm=ARM, updates=len(order), full_epoch=len(order) == len(train), checkpoint_every=CHECKPOINT,
                      final_checkpoint=dict(path=str(final), sha256=file_sha(final)), pins=pins,
                      parameters=sum(q.numel() for q in model.parameters()), evaluation=evaluation,
                      gates=file_sha(a.output/'gates.json'), complete=True, acceptance='author-checked',
                      seconds_this_process=time.perf_counter()-began)
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
