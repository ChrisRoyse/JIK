"""Predeclared training of a scaled wide answer predictor (#30, predictor scaling).

Written 2026-11-09 after the full-pool recall result (checkable-head-to-head-fullpool-v2, report
eae5e667...): the pool now reaches 23.1% of reference sentences but the w128-l2-e3 predictor emits a
byte-exact one for 0.41% of them unguarded, and that model fits TRAIN and DEVELOPMENT equally (region CE
within ~0.04 nats), so it is under-fitting. wide-scale-probe-v1 measured the update cost per shape.

The trainer is audit/wide_capacity_pilot.train_document, unchanged (one TRAIN document per update,
windowed TBPTT of 64 atoms, the v4 loss, AdamW weight decay .01, gradient clip 1.0). What this script
sets: the shape (--arm, from SHAPES), the peak rate (--lr), and the schedule, linear warm-up over WARMUP
updates then cosine decay to 0 over all updates of the run. Epoch e visits every TRAIN document in the
seeded permutation SEED+e (epoch 0 is the capacity pilot's order); --updates n keeps only the first n
documents of a single epoch (the scaling pilot: the capacity pilot's 20,000 documents).
Gates (fail closed, before training, as in wide_full_training):
  0 windowed teacher forcing equals one-atom steps within 1e-4 on doc 5796 (3,210 atoms) for a fresh
    model of this shape with a perturbed request path;
  1 resume equivalence on [5796, order[0], order[1]] with a save/load after the second (parameters and
    both AdamW moments within 1e-3 relative, generator and scheduler step identical); negative control:
    a weights-only load differs by > 1e-2 in the first moment.
Checkpoints every CHECKPOINT updates (atomic, fsynced, pinned with the shape); --resume continues.
--update grouped (2026-11-10) runs the same update through model/grouped_training_update.py, which issues the
per-atom operations once per group; it is refused unless --equivalence pins a complete, non-smoke
grouped-update-equivalence-v1 report made with the present grouped module. --prefetch n loads the next n
documents of the order on one background thread; the items and their order are the same, so it changes no number.
Evaluation at the end, reported: the pilot's evaluate() on the 300 DEVELOPMENT and 300 TRAIN documents
of heldout-teacher-forced-v1, and audit/wide_exact_eval on the 300 DEVELOPMENT documents with the full
snap pool (the teacher-forced exact-next-sentence rate; per-transition rows persisted for pairing).
CUDA only, under the GPU lease.
"""
import argparse
import hashlib
import json
import math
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
from audit.wide_capacity_pilot import DECAY, HELDOUT, PIPE, ROOT, SEED, TOL, WARMUP, WINDOW, evaluate, hiddens, train_document
from audit import wide_exact_eval as exact
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from model.wide_answer_trace import load_pool
from text.constellation_corpus import file_sha, need

SHAPES = {s['name']: s for s in (dict(name=f'w{w}-l{l}', width=w, heads=w//32, layers=l)
                                 for w, l in ((128, 2), (256, 4), (384, 6), (512, 8), (768, 8)))}
CHECKPOINT, LOG_EVERY, RESUME_TOL, CONTROL_MIN = 2000, 500, 1e-3, 1e-2
CODE = ('audit/wide_scale_training.py', 'audit/wide_capacity_pilot.py', 'audit/wide_exact_eval.py', 'model/wide_answer_predictor.py',
        'model/concat_prefix_stream.py', 'audit/heldout_teacher_forced.py', 'model/wide_answer_trace.py', 'model/grouped_training_update.py')


def rate(step, total):
    return min(1., (step+1)/WARMUP)*.5*(1.+math.cos(math.pi*min(step, total)/total))


def build(arm, lr, total, target, target_pin, device):
    model = WideAnswerModel(target, target_pin=target_pin, width=arm['width'], heads=arm['heads'],
                            layers=arm['layers'], seed=SEED).to(device); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: rate(s, total))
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
    need(ck['pins'] == pins, 'WIDE_SCALE_RESUME_PINS_CHANGED')
    model.load_state_dict(ck['model'])
    if not weights_only:
        opt.load_state_dict(ck['opt']); sched.load_state_dict(ck['sched']); gen.set_state(ck['gen'])
    return ck['step']


def documents(corpus, order, ahead):
    """corpus.example(d, fitting=True) for d in order, in order; with ahead > 0, loaded by one background thread.

    The thread is the only caller of the corpus while it runs; an error in it is raised in the consumer."""
    if not ahead:
        for d in order: yield corpus.example(d, fitting=True)
        return
    import queue, threading
    box = queue.Queue(maxsize=ahead); stop = threading.Event()

    def work():
        try:
            for d in order:
                if stop.is_set(): return
                box.put(('item', corpus.example(d, fitting=True)))
            box.put(('end', None))
        except BaseException as e:
            box.put(('error', e))
    thread = threading.Thread(target=work, name='wide-scale-prefetch', daemon=True); thread.start()
    try:
        while True:
            kind, value = box.get()
            if kind == 'end': return
            if kind == 'error': raise value
            yield value
    finally:
        stop.set()
        while thread.is_alive():
            try: box.get_nowait()
            except queue.Empty: thread.join(.05)


def relative(a, b):
    scale = max(float(x.abs().max()) for x in a) or 1.
    return max(float((x-y).abs().max()) for x, y in zip(a, b))/scale


def moments(opt, key):
    return [opt.state[p][key].detach().clone() for g in opt.param_groups for p in g['params'] if p in opt.state]


def gate1(corpus, order, make, target, device, output, pins, train_document=train_document):
    docs = [5796, order[0], order[1]]
    def steps(ds, model, opt, sched, gen):
        for d in ds:
            item, request, _ = corpus.example(d, fitting=True); train_document(model, opt, item, request, target, device, gen); sched.step()
    a = make(); steps(docs, *a)
    b = make(); steps(docs[:2], *b); path = output/'gate1-checkpoint.pt'; save(path, 2, *b, pins)
    b2 = make(); load(path, *b2, pins); steps(docs[2:], *b2)
    c = make(); load(path, *c, pins, weights_only=True); steps(docs[2:], *c)
    params = lambda m: [p.detach() for p in m.parameters() if p.requires_grad]
    out = dict(documents=docs, tolerance=RESUME_TOL, control_minimum=CONTROL_MIN,
               params=relative(params(a[0]), params(b2[0])), exp_avg=relative(moments(a[1], 'exp_avg'), moments(b2[1], 'exp_avg')),
               exp_avg_sq=relative(moments(a[1], 'exp_avg_sq'), moments(b2[1], 'exp_avg_sq')),
               generator_equal=bool(torch.equal(a[3].get_state(), b2[3].get_state())),
               control_exp_avg=relative(moments(a[1], 'exp_avg'), moments(c[1], 'exp_avg')),
               scheduler_equal=a[2].state_dict()['last_epoch'] == b2[2].state_dict()['last_epoch'])
    print(json.dumps(dict(gate1=out)), flush=True); del a, b, b2, c; path.unlink(); torch.cuda.empty_cache()
    need(max(out['params'], out['exp_avg'], out['exp_avg_sq']) <= RESUME_TOL and out['generator_equal']
         and out['scheduler_equal'], 'WIDE_SCALE_GATE1_RESUME_NOT_EQUAL')
    need(out['control_exp_avg'] > CONTROL_MIN, 'WIDE_SCALE_GATE1_CONTROL_BLIND')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--resume', action='store_true')
    p.add_argument('--arm', choices=sorted(SHAPES), required=True); p.add_argument('--lr', type=float, required=True)
    p.add_argument('--epochs', type=int, default=1); p.add_argument('--updates', type=int, default=0,
                   help='0 = every TRAIN document per epoch; n = the first n documents of one epoch (pilot)')
    p.add_argument('--eval', type=int, default=300); p.add_argument('--update', choices=('reference', 'grouped'), default='reference')
    p.add_argument('--equivalence', help='dir:pin of the grouped-update-equivalence-v1 report (required by --update grouped)')
    p.add_argument('--prefetch', type=int, default=0, help='documents loaded ahead on a background thread (0 = load in the loop)')
    a = p.parse_args(); arm = SHAPES[a.arm]; update = train_document; equivalence = None
    need((a.update == 'grouped') == (a.equivalence is not None) and 0 <= a.prefetch <= 64, 'WIDE_SCALE_UPDATE_ARGS')
    if a.update == 'grouped':
        from audit.wide_capacity_pilot import CLIP, SAMPLES
        from model import grouped_training_update as grouped
        d, equivalence = a.equivalence.rsplit(':', 1); need(file_sha(Path(d)/'report.json') == equivalence, 'WIDE_SCALE_EQUIVALENCE_PIN')
        eq = json.loads((Path(d)/'report.json').read_bytes())
        need(eq['schema'] == 'grouped-update-equivalence-v1' and eq['complete'] and eq['equivalent'] is True and not eq['smoke']
             and eq['code']['model/grouped_training_update.py'] == file_sha(Path(grouped.__file__))
             and eq['code']['audit/wide_capacity_pilot.py'] == file_sha(Path(__file__).resolve().parent/'wide_capacity_pilot.py'), 'WIDE_SCALE_EQUIVALENCE_REPORT')
        update = lambda *args: grouped.train_document(*args, window=WINDOW, samples=SAMPLES, clip=CLIP)
    need(a.epochs >= 1 and a.updates >= 0 and (a.updates == 0 or a.epochs == 1) and 0 < a.lr < 1e-2, 'WIDE_SCALE_ARGS')
    if a.resume: need(a.output.is_dir() and any(a.output.glob('checkpoint-*.pt')), 'WIDE_SCALE_NOTHING_TO_RESUME')
    else: need(not a.output.exists(), 'WIDE_SCALE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(HELDOUT[0]/'report.json') == HELDOUT[1] and file_sha(exact.FULL_POOL[0]/'report.json') == exact.FULL_POOL[1], 'WIDE_SCALE_PINS')
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes())
    gpu_ready(a.output); take_lease('30', 'wide-scale-training'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT)
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        orders = [[int(d) for d in np.random.default_rng(SEED+e).permutation(train)] for e in range(a.epochs)]
        if a.updates: orders = [orders[0][:a.updates]]
        order = [d for o in orders for d in o]; total = len(order)
        pins = dict(code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, arm=arm, lr=a.lr, epochs=a.epochs,
                    warmup=WARMUP, schedule='linear-warmup-cosine-to-0', seed=SEED, updates=total,
                    order=hashlib.sha256(json.dumps(order).encode()).hexdigest(), request=file_sha(PIPE/'request.json'),
                    heldout=HELDOUT[1], pool=exact.FULL_POOL[1])
        if a.update != 'reference': pins.update(update=a.update, equivalence=equivalence)
        make = lambda: build(arm, a.lr, total, target, target_pin, device)
        model, opt, sched, gen = make(); start = 0
        if a.resume:
            for stale in a.output.glob('checkpoint-*.tmp'): stale.unlink()  # a save interrupted before its rename
            latest = max(a.output.glob('checkpoint-*.pt')); start = load(latest, model, opt, sched, gen, pins)
            print(json.dumps(dict(resumed=latest.name, step=start)), flush=True)
        else:
            item, request, _ = corpus.example(5796, fitting=True); frames = transfer((*item['context'], *item['answers']), device)
            need(len(frames) == 3210, 'WIDE_SCALE_GATE_DOCUMENT')
            probe, *_ = make()
            with torch.no_grad():
                for q in probe.request_projection.parameters(): q.normal_(0, .02)
            stepwise = hiddens(probe, frames, request, 1); windowed = hiddens(probe, frames, request, WINDOW)
            gap = float((stepwise-windowed).abs().max()); del probe, stepwise, windowed
            g0 = dict(document=5796, atoms=3210, max_hidden=gap, tolerance=TOL)
            print(json.dumps(dict(gate0=g0)), flush=True); need(gap <= TOL, 'WIDE_SCALE_GATE0_WINDOWED_NOT_EQUAL')
            g1 = gate1(corpus, order, make, target, device, a.output, pins, update)
            write_committed(a.output/'gates.json', dict(gate0=g0, gate1=g1, pins=pins)); torch.cuda.empty_cache()
        t = time.perf_counter(); window = []
        with (a.output/'train.jsonl').open('a') as f:
            loader = documents(corpus, order[start:], a.prefetch)
            for step, (item, request, _) in zip(range(start, total), loader):
                window.append(update(model, opt, item, request, target, device, gen)); sched.step()
                done = step+1
                if done % LOG_EVERY == 0 or done == total:
                    agg = {k: float(np.mean([r[k] for r in window])) for k in ('stop', 'continuation', 'native', 'grad_norm')}
                    row = dict(step=done, seconds=round(time.perf_counter()-t), lr=sched.get_last_lr()[0], **agg)
                    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True); window = []
                if done % CHECKPOINT == 0 or done == total:
                    sha = save(a.output/f'checkpoint-{done:06d}.pt', done, model, opt, sched, gen, pins)
                    print(json.dumps(dict(checkpoint=done, sha256=sha)), flush=True)
        loader.close()  # the prefetch thread has ended before the corpus is read again below
        final = a.output/f'checkpoint-{total:06d}.pt'; del opt; torch.cuda.empty_cache()
        dev = heldout['documents']['development'][:a.eval]; tr = heldout['documents']['train'][:a.eval]
        uni = baselines([corpus.example(d, fitting=False)[0] for d in tr], tuple(target.sizes), tuple(target.roster))
        evaluation = {}
        for side, docs in (('development', dev), ('train', tr)):
            items = [corpus.example(d, fitting=False) for d in docs]
            need(all(i['side'] == side for i, _, _ in items), 'WIDE_SCALE_EVAL_SIDE')
            evaluation[side] = evaluate(model, items, uni, target, device); del items
            print(json.dumps(dict(evaluated=side, region=evaluation[side]['assembled']['region'])), flush=True)
        pool = load_pool(exact.FULL_POOL[0], exact.FULL_POOL[1], target.roster, device)
        rows, secs = exact.evaluate(model, corpus, dev, pool, target, device)
        ex = dict(summary=exact.summary(rows), rows=exact.save_rows(a.output/'exact-rows.npz', dev, rows), seconds=secs, pool_stats=pool.stats)
        print(json.dumps(dict(exact=ex['summary'])), flush=True)
        result = dict(schema='wide-scale-training-v1', arm=arm, lr=a.lr, epochs=a.epochs, updates=total,
                      full_epoch=a.updates == 0, checkpoint_every=CHECKPOINT, update=a.update, prefetch=a.prefetch,
                      final_checkpoint=dict(path=str(final), sha256=file_sha(final)), pins=pins,
                      parameters=sum(q.numel() for q in model.parameters()), evaluation=evaluation, exact=ex,
                      gates=file_sha(a.output/'gates.json'), complete=True, acceptance='author-checked',
                      seconds_this_process=time.perf_counter()-began)
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
