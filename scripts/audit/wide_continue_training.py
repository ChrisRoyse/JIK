"""Predeclared continuation of the w128-l2 full-data training to three epochs (#29).

Written 2026-11-05, operator go-ahead ("go with your recommendation and complete training"),
after wide-followup2-chain-v1 showed that neither decode-time retrieval nor a stop head trained
on own states improves free generation. wide-full-training-v1 (report e598b7e8...) trained one
epoch at a constant learning rate (3e-4 after warm-up): its training loss was still falling
(continuation 2.50 -> 2.42 over the last 50,000 updates) and TRAIN equals DEVELOPMENT within
~0.03 nats, so the model is under-trained, not over-fitted. This run continues that run's final
checkpoint (model, AdamW moments, noise generator) for EPOCHS more epochs over every TRAIN
document, each epoch its own seeded permutation (SEED+epoch), with the same trainer
(audit/wide_capacity_pilot.train_document) and a cosine learning-rate decay from 3e-4 (the
rate the run ended at) to 0 over all continuation updates. Nothing else changes; nothing is tuned.

Gates (fail closed, before training):
  0 start: the loaded v1 checkpoint, evaluated with the pilot's evaluate() on the 300
    DEVELOPMENT documents, reproduces v1's reported development region CE, native loss and
    END AUC within GATE0_TOL (the load and the evaluation path are the ones v1 used).
  1 resume equivalence from that start: updates [5796, order[0], order[1]] straight through
    equal the same with this script's save/load after the second (parameters and both AdamW
    moments within 1e-3 relative, generator and scheduler step identical); negative control:
    weights-only load must differ by > 1e-2 in the first moment.
  2 schedule: the rate is 3e-4 at the first update, 0 after the last, and never increases.
Checkpoints every CHECKPOINT updates (atomic, fsynced, pinned); --resume continues from the newest.
Evaluation after each epoch on the 300 DEVELOPMENT and 300 TRAIN documents (reported).
Predeclared adoption: the final checkpoint is adopted iff its DEVELOPMENT region CE is lower
than v1's at every level and its END AUC >= v1's - AUC_MARGIN. CUDA only, under the GPU lease.
"""
import argparse
import hashlib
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
from audit.heldout_teacher_forced import baselines
from audit.legal_complete_answer_consumer import prepare
from audit.wide_capacity_pilot import DECAY, HELDOUT, LR, PIPE, ROOT, SEED, evaluate, train_document
from audit.wide_full_training import ARM, CHECKPOINT, CONTROL_MIN, LOG_EVERY, RESUME_TOL, moments, relative, save
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.legal_complete_answer_plan import SIDES
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from text.constellation_corpus import file_sha, need

START = (ROOT/'wide-full-training-v1-20261104', 'e598b7e88b7d2733ae5d29cce3909c1c35457dbd83016f44f59ccd520a3541c1')
EPOCHS, GATE0_TOL, AUC_MARGIN = 2, 1e-5, .005
CODE = ('audit/wide_continue_training.py', 'audit/wide_full_training.py', 'audit/wide_capacity_pilot.py',
        'model/wide_answer_predictor.py', 'model/concat_prefix_stream.py', 'audit/heldout_teacher_forced.py')


def cosine(total):
    return lambda s: .5*(1+math.cos(math.pi*min(s, total)/total))


def build(target, target_pin, device, start, total):
    """The v1 final state (model, AdamW moments, noise generator) with the continuation schedule."""
    model = WideAnswerModel(target, target_pin=target_pin, width=ARM['width'], heads=ARM['heads'],
                            layers=ARM['layers'], seed=SEED).to(device); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    model.load_state_dict(start['model'], strict=True); opt.load_state_dict(start['opt'])
    for g in opt.param_groups: g['lr'] = LR; g['initial_lr'] = LR
    sched = torch.optim.lr_scheduler.LambdaLR(opt, cosine(total))
    gen = torch.Generator(device=device); gen.set_state(start['gen'])
    return model, opt, sched, gen


def load(path, model, opt, sched, gen, pins, *, weights_only=False):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    need(ck['pins'] == pins, 'WIDE_CONTINUE_RESUME_PINS_CHANGED')
    model.load_state_dict(ck['model'])
    if not weights_only:
        opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); gen.set_state(ck['gen'])
    return ck['step']


def summary_view(ev):
    a = ev['assembled']; return dict(region=a['region'], native=a['native'], auc=a['stop']['auc'])


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--resume', action='store_true')
    p.add_argument('--updates', type=int, default=0, help='0 = EPOCHS full epochs (the run); >0 only for a smoke test')
    p.add_argument('--eval', type=int, default=300)
    a = p.parse_args()
    if a.resume: need(a.output.is_dir() and any(a.output.glob('checkpoint-*.pt')), 'WIDE_CONTINUE_NOTHING_TO_RESUME')
    else: need(not a.output.exists(), 'WIDE_CONTINUE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'WIDE_CONTINUE_HELDOUT_PIN')
    need(file_sha(START[0]/'report.json') == START[1], 'WIDE_CONTINUE_START_PIN')
    v1 = json.loads((START[0]/'report.json').read_bytes()); ck1 = v1['final_checkpoint']
    need(v1['complete'] and v1['full_epoch'] and v1['arm'] == ARM, 'WIDE_CONTINUE_START_REPORT')
    need(file_sha(Path(ck1['path'])) == ck1['sha256'], 'WIDE_CONTINUE_START_CHECKPOINT')
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes())
    gpu_ready(a.output); take_lease('29', 'wide-continue-training'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT)
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        epochs = [[int(d) for d in np.random.default_rng(SEED+e).permutation(train)] for e in range(1, EPOCHS+1)]
        order = [d for ep in epochs for d in ep]
        if a.updates: order = order[:a.updates]
        total = len(order); per_epoch = len(train)
        start = torch.load(ck1['path'], map_location='cpu', weights_only=False)
        need(start['step'] == v1['updates'], 'WIDE_CONTINUE_START_STEP')
        pins = dict(code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, arm=ARM, seed=SEED,
                    epochs=EPOCHS, order=hashlib.sha256(json.dumps(order).encode()).hexdigest(), start=START[1],
                    start_checkpoint=ck1['sha256'], request=file_sha(PIPE/'request.json'), heldout=HELDOUT[1],
                    schedule=dict(kind='cosine', peak=LR, end=0., updates=total))
        dev = heldout['documents']['development'][:a.eval]; tr = heldout['documents']['train'][:a.eval]
        uni = baselines([corpus.example(d, fitting=False)[0] for d in tr], tuple(target.sizes), tuple(target.roster))

        def evaluation(model):
            out = {}
            for side, docs in (('development', dev), ('train', tr)):
                items = [corpus.example(d, fitting=False) for d in docs]
                need(all(i['side'] == side for i, _, _ in items), 'WIDE_CONTINUE_EVAL_SIDE')
                out[side] = evaluate(model, items, uni, target, device); print(json.dumps(dict(evaluated=side)), flush=True)
            return out

        model, opt, sched, gen = build(target, target_pin, device, start, total); step0 = 0
        if a.resume:
            for stale in a.output.glob('checkpoint-*.tmp'): stale.unlink()
            latest = max(a.output.glob('checkpoint-*.pt'))
            step0 = load(latest, model, opt, sched, gen, pins)
            print(json.dumps(dict(resumed=latest.name, step=step0)), flush=True)
        else:
            # Gate 0: the loaded start reproduces v1's own development evaluation.
            items = [corpus.example(d, fitting=False) for d in dev]
            got = summary_view(evaluate(model, items, uni, target, device)); want = summary_view(v1['evaluation']['development'])
            gap = max([abs(x-y) for x, y in zip(got['region'], want['region'])]+[abs(got['native']-want['native']),
                                                                                abs(got['auc']-want['auc'])])
            g0 = dict(documents=len(dev), reproduced=got, reported=want, max_abs=gap, tolerance=GATE0_TOL)
            print(json.dumps(dict(gate0=g0)), flush=True)
            need(a.eval != 300 or gap <= GATE0_TOL, 'WIDE_CONTINUE_GATE0_START_NOT_REPRODUCED')
            # Gate 1: resume equivalence from the start state under the continuation schedule.
            docs = [5796, order[0], order[1]]
            def run(state, ds):
                for d in ds:
                    item, request, _ = corpus.example(d, fitting=True)
                    train_document(*state[:2], item, request, target, device, state[3]); state[2].step()
            x = build(target, target_pin, device, start, total); run(x, docs)
            y = build(target, target_pin, device, start, total); run(y, docs[:2])
            path = a.output/'gate1-checkpoint.pt'; save(path, 2, *y, pins)
            y2 = build(target, target_pin, device, start, total); load(path, *y2, pins); run(y2, docs[2:])
            z = build(target, target_pin, device, start, total); load(path, *z, pins, weights_only=True); run(z, docs[2:])
            params = lambda mm: [q.detach() for q in mm.parameters() if q.requires_grad]
            g1 = dict(documents=docs, tolerance=RESUME_TOL, control_minimum=CONTROL_MIN,
                      params=relative(params(x[0]), params(y2[0])), exp_avg=relative(moments(x[1], 'exp_avg'), moments(y2[1], 'exp_avg')),
                      exp_avg_sq=relative(moments(x[1], 'exp_avg_sq'), moments(y2[1], 'exp_avg_sq')),
                      generator_equal=bool(torch.equal(x[3].get_state(), y2[3].get_state())),
                      scheduler_equal=x[2].state_dict()['last_epoch'] == y2[2].state_dict()['last_epoch'],
                      control_exp_avg=relative(moments(x[1], 'exp_avg'), moments(z[1], 'exp_avg')))
            print(json.dumps(dict(gate1=g1)), flush=True); del x, y, y2, z
            need(max(g1['params'], g1['exp_avg'], g1['exp_avg_sq']) <= RESUME_TOL and g1['generator_equal']
                 and g1['scheduler_equal'], 'WIDE_CONTINUE_GATE1_RESUME_NOT_EQUAL')
            need(g1['control_exp_avg'] > CONTROL_MIN, 'WIDE_CONTINUE_GATE1_CONTROL_BLIND')
            # Gate 2: the schedule starts at the rate v1 ended at, ends at 0 and never increases.
            f = cosine(total); rates = [LR*f(s) for s in range(0, total+1, max(1, total//1000))]+[LR*f(total)]
            g2 = dict(first=rates[0], last=rates[-1], monotone=all(u >= v for u, v in zip(rates, rates[1:])),
                      model_first=opt.param_groups[0]['lr'])
            print(json.dumps(dict(gate2=g2)), flush=True)
            need(g2['first'] == LR and g2['last'] < 1e-12 and g2['monotone'] and g2['model_first'] == LR, 'WIDE_CONTINUE_GATE2_SCHEDULE')
            write_committed(a.output/'gates.json', dict(gate0=g0, gate1=g1, gate2=g2, pins=pins)); torch.cuda.empty_cache()
        del start
        if a.resume and 0 < step0 < total and step0 % per_epoch == 0:  # interrupted between an epoch's checkpoint and its evaluation
            path = a.output/f'epoch-{step0//per_epoch+1}-evaluation.json'
            if not path.exists(): write_committed(path, dict(step=step0, evaluation=evaluation(model)))
        t = time.perf_counter(); window = []
        with (a.output/'train.jsonl').open('a') as f:
            for step in range(step0, total):
                item, request, _ = corpus.example(order[step], fitting=True)
                window.append(train_document(model, opt, item, request, target, device, gen)); sched.step()
                done = step+1
                if done % LOG_EVERY == 0 or done == total:
                    agg = {k: float(np.mean([r[k] for r in window])) for k in ('stop', 'continuation', 'native', 'grad_norm')}
                    row = dict(step=done, seconds=round(time.perf_counter()-t), lr=opt.param_groups[0]['lr'], **agg)
                    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True); window = []
                if done % CHECKPOINT == 0 or done == total or done % per_epoch == 0:
                    sha = save(a.output/f'checkpoint-{done:06d}.pt', done, model, opt, sched, gen, pins)
                    print(json.dumps(dict(checkpoint=done, sha256=sha)), flush=True)
                if done % per_epoch == 0 and done != total:
                    path = a.output/f'epoch-{done//per_epoch+1}-evaluation.json'
                    if not path.exists(): write_committed(path, dict(step=done, evaluation=evaluation(model)))
        final = a.output/f'checkpoint-{total:06d}.pt'
        ev = evaluation(model); base = v1['evaluation']['development']['assembled']; now = ev['development']['assembled']
        adopted = (all(x < y for x, y in zip(now['region'], base['region']))
                   and now['stop']['auc'] >= base['stop']['auc']-AUC_MARGIN)
        result = dict(schema='wide-continue-training-v1', arm=ARM, start=START[1], epochs_total=1+EPOCHS, updates=total,
                      full_epoch=total == EPOCHS*per_epoch, checkpoint_every=CHECKPOINT,
                      final_checkpoint=dict(path=str(final), sha256=file_sha(final)), pins=pins,
                      parameters=sum(q.numel() for q in model.parameters()), evaluation=ev,
                      epoch_evaluations={q.name: file_sha(q) for q in sorted(a.output.glob('epoch-*-evaluation.json'))},
                      adoption=dict(rule='development region CE lower at every level and END AUC >= v1 - margin',
                                    margin=AUC_MARGIN, v1=summary_view(v1['evaluation']['development']),
                                    final=summary_view(ev['development']), adopted=adopted),
                      gates=file_sha(a.output/'gates.json'), complete=True, acceptance='author-checked',
                      seconds_this_process=time.perf_counter()-began)
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, adopted=adopted)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
