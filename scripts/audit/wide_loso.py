"""Predeclared leave-one-sense-out (LOSO) training of the wide predictor (#12, #29).

Written 2026-11-08 before any arm was trained, under the operator direction of 2026-11-07 ("fix
the yardstick first": leave-one-sense-out on the real task, beside high-entropy anchors).

Question: does the trained model need each sense, or do the other five already carry it?
Arms (w128-l2 of wide-capacity-pilot-v2, the same trainer, UPDATES TRAIN documents in the pilot's
seeded order, the same optimiser and schedule):
  base-s0     the pilot's own w128-l2 checkpoint (seed SEED), evaluated here; not retrained
  base-s1     no blinding, model and noise seed SEED+1 (seed-noise arm)
  blind-<k>   lens k's INPUT frames (context and history) replaced by the projector's centre, so its
              normalised input is 0 and its projection a constant; its window count, query token,
              heads and every TARGET stay unchanged; seed SEED, so base-s0 differs only in the blind
For each document every arm steps on the same loaded, device-resident frames (one read, one
transfer, seven updates; Gate B proves this changes nothing).
Evaluation: the pilot's 300 DEVELOPMENT documents, teacher-forced one atom at a time as in
heldout_teacher_forced.document, with the arm's own blinding on inputs and true targets, keeping
per-lens placement energy terms, region CE per level and window-count loss per transition.
Reading (fixed now; per lens k, transitions paired across arms, document-cluster bootstrap BOOT):
  others_k  mean over lenses j != k of (placement_j[blind-k] - placement_j[base-s0])   primary;
            not circular, lens k's own targets are excluded
  noise_k   |mean over j != k of (placement_j[base-s1] - placement_j[base-s0])|
  used_k    others_k 95% interval lower bound > 0 and others_k > noise_k
  also reported, never decisive: own-lane delta, level-1 region CE delta (the codebook is joint
  over all six senses, so it includes lens k's own next reading), count-loss deltas.
Gates (fail closed): A this evaluator reproduces the pilot's reported w128-l2 development region
CE and native loss for base-s0 within 1e-9; B on the first GATE_UPDATES documents, one arm stepped
inside the shared loop has weights bit-identical to the same arm trained alone, and unblinded this
trainer is bit-identical to wide_capacity_pilot.train_document (base-s0's trainer); C every
checkpoint's weights are read back and hashed. CUDA only, under the GPU lease.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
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
from audit.heldout_teacher_forced import NOISE_SEED, SAMPLES as EVAL_SAMPLES
from audit.legal_complete_answer_consumer import prepare
from audit.wide_capacity_pilot import PIPE, ROOT, WINDOW, LR, WARMUP, DECAY, CLIP, SAMPLES, SEED, train_document
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.native_population_training import fingerprint
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from text.constellation_corpus import file_sha, need

PILOT = (ROOT/'wide-capacity-pilot-v2-20261104', '186a923ef1a2e9e7bd9c3fbbedadf11571ade7b21288580b72da3378c423f235')
ARM = dict(width=128, heads=4, layers=2)
UPDATES, EVAL, BOOT, GATE_UPDATES = 20000, 300, 2000, 12


def blind(frames, lens, center):
    """Inputs with lens k at its centre; window counts and every other lens unchanged."""
    if lens is None: return frames
    return [dict(f, **{lens: center.expand(len(f[lens]), -1).contiguous()}) for f in frames]


def train_step(model, opt, item, frames, inputs, request, target, device, gen):
    """wide_capacity_pilot.train_document with inputs and targets separated (identical when unblinded)."""
    c, a = len(item['context']), len(item['answers'])
    codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
    stream = bind_concat(model.stream(), model.request_projection, request); state = None
    width = model.placement['assembled'].noise_width; opt.zero_grad(set_to_none=True)
    for start in range(0, len(frames), WINDOW):
        hidden, state = stream.step(tuple(inputs[start:start+WINDOW]), context='wide-train', offset=start,
                                    state=state, detach_history=True)
        rows = [p for p in range(start, start+len(hidden)) if p >= c-1]
        if not rows: continue
        h = hidden[torch.tensor([p-start for p in rows], device=device)]
        ends = torch.tensor([int(p-(c-1) == a) for p in rows], device=device)
        loss = F.cross_entropy(model.stop_logits(h, 'assembled').double(), ends, reduction='sum')/(a+1)
        cont = [p for p in rows if p-(c-1) < a]
        for g in range(0, len(cont), 64):
            group = cont[g:g+64]; index = [p-(c-1) for p in group]
            noise = torch.randn(len(group), SAMPLES, width, generator=gen, device=device)
            out = model.losses(hidden[torch.tensor([p-start for p in group], device=device)], codes[index],
                               {n: x[index] for n, x in counts.items()}, [frames[p+1] for p in group], noise, target=target)
            loss = loss+out['loss']*len(group)/a
        need(bool(torch.isfinite(loss)), 'LOSO_TRAIN_NONFINITE'); loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    need(bool(torch.isfinite(norm)), 'LOSO_TRAIN_GRADIENT'); opt.step()


def evaluate(model, items, lens, target, device):
    """Per-transition region CE, count loss and per-lens placement terms (blinded inputs, true targets)."""
    model.eval(); rows = []; center = None if lens is None else model.projectors[lens].center
    with torch.no_grad():
        for item, request, _ in items:
            frames = transfer((*item['context'], *item['answers']), device); inputs = blind(frames, lens, center)
            c, a = len(item['context']), len(item['answers'])
            codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
            gen = torch.Generator(device=device).manual_seed(NOISE_SEED+item['document'])
            stream = bind_concat(model.stream(), model.request_projection, request); state = None
            for position in range(len(frames)):
                hidden, state = stream.step((inputs[position],), context='heldout', offset=position, state=state,
                                            detach_history=True)
                index = position-(c-1)
                if index < 0 or index == a: continue
                noise = torch.randn(1, EVAL_SAMPLES, model.placement['assembled'].noise_width, generator=gen, device=device)
                r = model.losses(hidden, codes[index:index+1], {n: x[index:index+1] for n, x in counts.items()},
                                 frames[position+1:position+2], noise, target=target)['proposals']['assembled']
                rows.append(dict(document=item['document'], region=[float(x) for x in r['discrete']['region']],
                                 counts={n: float(x) for n, x in r['discrete']['counts'].items()},
                                 native=float(r['native']['loss']),
                                 lanes={n: float(v[0]) for n, v in r['native']['lanes'].items()}))
    model.train(); return rows


def fresh(target, target_pin, seed, device):
    model = WideAnswerModel(target, target_pin=target_pin, seed=seed, **ARM).to(device); model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1., (s+1)/WARMUP))
    return dict(model=model, opt=opt, sched=sched, gen=torch.Generator(device=device).manual_seed(seed+7))


def run(arms, order, corpus, target, device):
    """Step every arm on each document, loaded and transferred once; the next document is read on a
    background thread while the arms train (same order, same bytes; Gate B re-proves equality)."""
    t = time.perf_counter(); load = 0.
    with ThreadPoolExecutor(1) as reader:
        ahead = reader.submit(corpus.example, order[0], fitting=True) if order else None
        for step, d in enumerate(order):
            s = time.perf_counter(); item, request, _ = ahead.result(); need(item['document'] == d, 'LOSO_PREFETCH_ORDER')
            if step+1 < len(order): ahead = reader.submit(corpus.example, order[step+1], fitting=True)
            frames = transfer((*item['context'], *item['answers']), device); load += time.perf_counter()-s
            step_arms(arms, item, frames, request, target, device)
            if (step+1) % 500 == 0: print(json.dumps(dict(step=step+1, seconds=round(time.perf_counter()-t), load_wait_seconds=round(load))), flush=True)
    return dict(seconds=time.perf_counter()-t, load_wait_seconds=load)


def step_arms(arms, item, frames, request, target, device):
    for arm in arms.values():
        m = arm['model']; inputs = blind(frames, arm['lens'], None if arm['lens'] is None else m.projectors[arm['lens']].center)
        train_step(m, arm['opt'], item, frames, inputs, request, target, device, arm['gen']); arm['sched'].step()


def mean(rows, key, lens=None):
    return np.array([r[key][lens] if lens else r[key] for r in rows])


def boot(delta, docs, rng):
    keys = sorted(set(docs)); index = {k: i for i, k in enumerate(keys)}; g = np.array([index[d] for d in docs])
    sums = np.bincount(g, weights=delta, minlength=len(keys)); ns = np.bincount(g, minlength=len(keys))
    draws = rng.integers(len(keys), size=(BOOT, len(keys)))
    means = sums[draws].sum(1)/ns[draws].sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--updates', type=int, default=UPDATES)
    p.add_argument('--eval', type=int, default=EVAL); p.add_argument('--lenses', default='')
    a = p.parse_args(); need(not a.output.exists(), 'LOSO_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    pilot = json.loads((PILOT[0]/'report.json').read_bytes())
    need(pilot['results']['w128-l2']['checkpoint'] == PILOT[1] and file_sha(PILOT[0]/'w128-l2.pt') == PILOT[1], 'LOSO_PILOT_PIN')
    gpu_ready(a.output); take_lease('29', 'wide-loso'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT); roster = tuple(target.roster)
        lenses = [x for x in (a.lenses.split(',') if a.lenses else roster)]; need(set(lenses) <= set(roster), 'LOSO_LENSES')
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        full = [int(d) for d in np.random.default_rng(SEED).permutation(train)[:UPDATES]]
        order = full[:a.updates]; need(order == [int(d) for d in np.random.default_rng(pilot['seed']).permutation(train)[:a.updates]]
                                       and pilot['seed'] == SEED and pilot['updates'] == UPDATES, 'LOSO_PILOT_ORDER')
        dev = pilot['evaluation_documents'][:a.eval]; items = [corpus.example(d, fitting=False) for d in dev]
        result = dict(schema='wide-loso-v1', pilot=PILOT[1], arm=ARM, updates=a.updates, eval=len(dev), seed=SEED, boot=BOOT,
                      lenses=lenses, smoke=a.updates != UPDATES or a.eval != EVAL or len(lenses) != len(roster),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/wide_loso.py', 'audit/wide_capacity_pilot.py', 'model/wide_answer_predictor.py',
                             'model/concat_prefix_stream.py', 'model/native_stochastic_placement.py')})
        # base-s0: the pilot's checkpoint. Gate A: this evaluator reproduces the pilot's numbers.
        base = WideAnswerModel(target, target_pin=target_pin, seed=SEED, **ARM).to(device)
        base.load_state_dict(torch.load(PILOT[0]/'w128-l2.pt', map_location=device, weights_only=False)['state'])
        rows = {'base-s0': evaluate(base, items, None, target, device)}; del base
        if a.eval == EVAL:
            ref = pilot['results']['w128-l2']['evaluation']['assembled']
            gap = max([abs(float(np.mean([r['region'][l] for r in rows['base-s0']]))-ref['region'][l]) for l in range(3)]
                      + [abs(float(np.mean([r['native'] for r in rows['base-s0']]))-ref['native'])])
            result['gateA'] = dict(max_gap=gap, tolerance=1e-9); print(json.dumps(result['gateA']), flush=True)
            need(gap <= 1e-9, 'LOSO_GATEA_EVALUATOR')
        # Gate B: an arm stepped in the shared loop equals the same arm trained alone.
        probe = fresh(target, target_pin, SEED, device) | dict(lens=lenses[0])
        other = fresh(target, target_pin, SEED+1, device) | dict(lens=None)
        run({'probe': probe, 'other': other}, order[:GATE_UPDATES], corpus, target, device)
        alone = fresh(target, target_pin, SEED, device) | dict(lens=lenses[0])
        run({'alone': alone}, order[:GATE_UPDATES], corpus, target, device)
        same = fingerprint(probe['model'].state_dict()) == fingerprint(alone['model'].state_dict())
        # ... and, unblinded, this trainer equals the pilot's own train_document (base-s0's trainer).
        mine = fresh(target, target_pin, SEED, device) | dict(lens=None)
        run({'mine': mine}, order[:GATE_UPDATES], corpus, target, device)
        theirs = fresh(target, target_pin, SEED, device)
        for d in order[:GATE_UPDATES]:
            item, request, _ = corpus.example(d, fitting=True)
            train_document(theirs['model'], theirs['opt'], item, request, target, device, theirs['gen']); theirs['sched'].step()
        pilot_same = fingerprint(mine['model'].state_dict()) == fingerprint(theirs['model'].state_dict())
        result['gateB'] = dict(updates=GATE_UPDATES, shared_loop_identical=same, pilot_trainer_identical=pilot_same)
        print(json.dumps(result['gateB']), flush=True)
        need(same, 'LOSO_GATEB_SHARED_LOOP_CHANGES_ARM'); need(pilot_same, 'LOSO_GATEB_NOT_PILOT_TRAINER')
        del probe, other, alone, mine, theirs
        arms = {'base-s1': fresh(target, target_pin, SEED+1, device) | dict(lens=None)}
        arms |= {'blind-'+k: fresh(target, target_pin, SEED, device) | dict(lens=k) for k in lenses}
        result['training'] = run(arms, order, corpus, target, device); result['checkpoints'] = {}
        for name, arm in arms.items():
            path = a.output/f'{name}.pt'; torch.save(dict(arm=ARM, lens=arm['lens'], state={k: v.cpu() for k, v in arm['model'].state_dict().items()}), path)
            back = torch.load(path, map_location='cpu', weights_only=False)['state']
            need(all(torch.equal(back[k], v.cpu()) for k, v in arm['model'].state_dict().items()), 'LOSO_GATEC_CHECKPOINT')
            result['checkpoints'][name] = file_sha(path)
            rows[name] = evaluate(arm['model'], items, arm['lens'], target, device); arm.clear(); torch.cuda.empty_cache()
            print(json.dumps(dict(arm=name, evaluated=True)), flush=True)
        for name, r in rows.items():
            with (a.output/f'{name}.jsonl').open('w') as f:
                for x in r: f.write(json.dumps(x)+'\n')
        docs = [r['document'] for r in rows['base-s0']]; rng = np.random.default_rng(SEED+3)
        need(all([r['document'] for r in v] == docs for v in rows.values()), 'LOSO_ROWS_UNPAIRED')
        lane = {name: {n: mean(v, 'lanes', n) for n in roster} for name, v in rows.items()}
        summary = {name: dict(region=[float(np.mean([r['region'][l] for r in v])) for l in range(3)],
                              lanes={n: float(lane[name][n].mean()) for n in roster}) for name, v in rows.items()}
        reading = {}
        for k in lenses:
            others = [j for j in roster if j != k]
            d = np.mean([lane['blind-'+k][j]-lane['base-s0'][j] for j in others], 0)
            noise = abs(float(np.mean([lane['base-s1'][j]-lane['base-s0'][j] for j in others], 0).mean()))
            ci = boot(d, docs, rng); r1 = np.array([r['region'][0] for r in rows['blind-'+k]])-np.array([r['region'][0] for r in rows['base-s0']])
            reading[k] = dict(others=float(d.mean()), others_ci=ci, noise=noise, used=bool(ci[0] > 0 and d.mean() > noise),
                              own=float((lane['blind-'+k][k]-lane['base-s0'][k]).mean()),
                              region1=float(r1.mean()), region1_ci=boot(r1, docs, rng))
        result.update(summary=summary, reading=reading, used=[k for k in lenses if reading[k]['used']],
                      complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, report=pin, used=result['used'], reading=reading)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
