"""Predeclared equivalence proof: grouped training update vs the reference train_document (#30, issue #5).

Written 2026-11-10 before any comparison was run. model/grouped_training_update.py issues the reference
update's arithmetic once per group instead of once per atom; only matrix-product and reduction row counts
differ. Model: the pinned w512-l8 pilot checkpoint (trained weights, realistic magnitudes), train mode.
Documents: 5796 (3,210 atoms, the largest TRAIN document) and DOCS documents of the epoch-0 order from
OFFSET. Gates (all must hold; thresholds fixed here, the tolerance is the repository's 1e-4 of
concat_stream_equivalence and the trainer's gate 0):
  A  per document, same weights, same generator seed, no optimizer step: the clipped gradients agree,
     max |d grad| / max |grad| <= TOL; the pre-clip gradient norm agrees relatively <= TOL; the logged
     stop, continuation and native losses agree absolutely <= TOL.
  B  controls: the reference run twice gives the determinism floor (reported; must be <= TOL); the grouped
     update with a planted defect (region codes of each loss group shifted by one atom, on document 5796)
     must differ from the reference by more than CONTROL_MIN on the gradients (a comparison blind to a real
     difference fails). v1's control was a different noise seed on the first order document; its smoke
     (grouped-update-equivalence-smoke-v1, GROUPED_EQ_CONTROL_BLIND) measured 0.00535 on a 4-atom document
     against gate-A differences of 1e-7: the noise is a small part of a clipped gradient, so that control
     was weak, not the comparison. The threshold is unchanged; the seed difference is still reported.
  C  trajectory: STEPS AdamW updates from the same weights through each path, same order and seeds; the
     distance between the two final parameter sets is at most TRAJECTORY_TOL of the distance either moved
     from the start (Adam's first steps are sign-like, so last-bit gradient differences are not expected
     to vanish; they must stay small against the movement itself).
  D  speed and memory, reported (not gated): synchronised seconds per document on each path over the same
     documents, and peak allocated memory of each path on document 5796.
D is measured before C, and C also reports the same comparison in the 2-norm (not gated); the v2 smoke (3 small
documents) passed A and B and measured C at 0.01098 against its 1e-2, which stands unchanged for the run of record.
Fails closed on the first violated gate. Adopts nothing: a trainer may use the grouped update only by
pinning this report. CUDA only, under the GPU lease.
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
from text.constellation_corpus import file_sha, need

DOCS, OFFSET, STEPS, TOL, TRAJECTORY_TOL, CONTROL_MIN = 24, 9000, 30, 1e-4, 1e-2, 1e-2
CODE = ('audit/grouped_update_equivalence.py', 'model/grouped_training_update.py', 'audit/wide_capacity_pilot.py', 'model/wide_answer_predictor.py',
        'model/concat_prefix_stream.py', 'model/native_prefix_stream.py', 'model/native_request_stream.py', 'model/native_stochastic_placement.py')


class NoStep:
    """Stands where the optimizer stands; gradients are left for comparison."""
    def __init__(self, model): self.model = model
    def zero_grad(self, set_to_none=True): self.model.zero_grad(set_to_none=set_to_none)
    def step(self): pass


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import CLIP, DECAY, PIPE, ROOT, SAMPLES, SEED, WINDOW, train_document
    from audit.wide_decoding_check import wide
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model import grouped_training_update as grouped
    from model.legal_complete_answer_plan import SIDES
    from model.task_answer_training import extension
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--full', type=Path, required=True); p.add_argument('--full-pin', required=True)
    p.add_argument('--docs', type=int, default=DOCS, help='fewer than DOCS is a smoke')
    a = p.parse_args(); need(not a.output.exists(), 'GROUPED_EQ_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(a.full/'report.json') == a.full_pin, 'GROUPED_EQ_PIN'); ck = json.loads((a.full/'report.json').read_bytes())['final_checkpoint']
    gpu_ready(a.output); take_lease('30', 'grouped-update-equivalence'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT); train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        order = [5796]+[int(d) for d in np.random.default_rng(SEED).permutation(train)[OFFSET:OFFSET+a.docs]]
        items = [corpus.example(d, fitting=True) for d in order]

        def fresh():
            model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device); model.train().requires_grad_(True); return model
        model = fresh(); null = NoStep(model); gen = lambda seed: torch.Generator(device=device).manual_seed(seed)
        reference = lambda it, seed: train_document(model, null, it[0], it[1], target, device, gen(seed))
        fast = lambda it, seed: grouped.train_document(model, null, it[0], it[1], target, device, gen(seed), window=WINDOW, samples=SAMPLES, clip=CLIP)
        grads = lambda: [q.grad.detach().clone() for q in model.parameters() if q.grad is not None]

        def distance(x, y):
            need(len(x) == len(y) and len(x) > 0, 'GROUPED_EQ_GRADIENT_SETS'); scale = max(float(t.abs().max()) for t in x) or 1.
            return max(float((s-t).abs().max()) for s, t in zip(x, y))/scale
        rows = []
        for d, it in zip(order, items):
            seed = SEED+d; r = reference(it, seed); gr = grads(); r2 = reference(it, seed); floor = distance(gr, grads())
            f = fast(it, seed); gf = grads()
            row = dict(document=d, atoms=r['atoms'], gradient=distance(gr, gf), floor=floor, norm=abs(f['grad_norm']-r['grad_norm'])/r['grad_norm'],
                       losses={k: abs(f[k]-r[k]) for k in ('stop', 'continuation', 'native')}, reference={k: r[k] for k in ('stop', 'continuation', 'native', 'grad_norm')})
            rows.append(row); print(json.dumps(row), flush=True)
            need(f['atoms'] == r['atoms'] and row['floor'] <= TOL, 'GROUPED_EQ_REFERENCE_NOT_DETERMINISTIC')
            need(row['gradient'] <= TOL and row['norm'] <= TOL and max(row['losses'].values()) <= TOL, 'GROUPED_EQ_GATE_A_NOT_EQUAL')
        it = items[1]; reference(it, SEED+order[1]); gr = grads(); fast(it, SEED+order[1]+1); seed_control = distance(gr, grads())
        it = items[0]; reference(it, SEED+order[0]); gr = grads(); real = grouped.losses
        grouped.losses = lambda mod, hidden, codes, counts, targets, noise, *, target: real(mod, hidden, codes.roll(1, 0), counts, targets, noise, target=target)
        try: fast(it, SEED+order[0]); control = distance(gr, grads())
        finally: grouped.losses = real
        print(json.dumps(dict(control=control, seed_control=seed_control)), flush=True); need(control > CONTROL_MIN, 'GROUPED_EQ_CONTROL_BLIND')
        del model, null; torch.cuda.empty_cache()
        # D: speed and memory (measured before C so that a failed C still leaves it on the log).
        mod = fresh(); opt = torch.optim.AdamW(mod.parameters(), lr=0., weight_decay=0.); speed = {}
        paths = dict(reference=lambda it, g: train_document(mod, opt, it[0], it[1], target, device, g),
                     grouped=lambda it, g: grouped.train_document(mod, opt, it[0], it[1], target, device, g, window=WINDOW, samples=SAMPLES, clip=CLIP))
        for name, fn in paths.items():
            for it in items[1:4]: fn(it, gen(1))
            secs = []
            for it in items[1:]:
                torch.cuda.synchronize(); t = time.perf_counter(); fn(it, gen(1)); torch.cuda.synchronize(); secs.append(time.perf_counter()-t)
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize(); t = time.perf_counter(); fn(items[0], gen(1)); torch.cuda.synchronize()
            speed[name] = dict(seconds_total=float(sum(secs)), seconds_per_document=float(np.mean(secs)), largest_document_seconds=time.perf_counter()-t,
                               largest_document_peak_bytes=torch.cuda.max_memory_allocated())
        del mod, opt; torch.cuda.empty_cache(); print(json.dumps(dict(speed=speed, speedup=speed['reference']['seconds_total']/speed['grouped']['seconds_total'])), flush=True)
        # C: STEPS real updates through each path.
        finals = []
        for path in ('reference', 'grouped'):
            mod = fresh(); opt = torch.optim.AdamW(mod.parameters(), lr=1e-4, weight_decay=DECAY); g = gen(SEED+7)
            for it in (items[1:]*STEPS)[:STEPS]:
                if path == 'reference': train_document(mod, opt, it[0], it[1], target, device, g)
                else: grouped.train_document(mod, opt, it[0], it[1], target, device, g, window=WINDOW, samples=SAMPLES, clip=CLIP)
            finals.append([q.detach().clone() for q in mod.parameters()]); del mod, opt; torch.cuda.empty_cache()
        trajectory = distance(finals[0], finals[1]); start = [q.detach().clone() for q in fresh().parameters()]; moved = distance(finals[0], start)
        l2 = lambda x, y: float(sum(((u-v).double()**2).sum() for u, v in zip(x, y)))**.5
        rms_ratio = l2(finals[0], finals[1])/l2(finals[0], start)  # reported, not gated: the same comparison in the 2-norm
        print(json.dumps(dict(trajectory=trajectory, moved=moved, ratio=trajectory/moved if moved else None, rms_ratio=rms_ratio)), flush=True)
        need(moved > 0 and trajectory/moved <= TRAJECTORY_TOL, 'GROUPED_EQ_GATE_C_TRAJECTORY')
        del finals, start; torch.cuda.empty_cache()
        atoms = int(sum(len(i[0]['context'])+len(i[0]['answers']) for i in items[1:]))
        report = dict(schema='grouped-update-equivalence-v1', full=a.full_pin, checkpoint=ck['sha256'], documents=order, smoke=a.docs != DOCS,
                      tolerance=TOL, trajectory_tolerance=TRAJECTORY_TOL, control_minimum=CONTROL_MIN, steps=STEPS,
                      gate_a=dict(rows=rows, worst_gradient=max(r['gradient'] for r in rows), worst_norm=max(r['norm'] for r in rows),
                                  worst_loss=max(max(r['losses'].values()) for r in rows), worst_floor=max(r['floor'] for r in rows)),
                      gate_b=dict(control=control, seed_control=seed_control), gate_c=dict(trajectory=trajectory, moved=moved, ratio=trajectory/moved, rms_ratio=rms_ratio),
                      speed=dict(atoms=atoms, **speed, speedup=speed['reference']['seconds_total']/speed['grouped']['seconds_total']),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, equivalent=True, complete=True,
                      seconds=time.perf_counter()-began, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(report=pin, equivalent=True, gate_a={k: v for k, v in report['gate_a'].items() if k != 'rows'}, gate_b=report['gate_b'],
                              gate_c=report['gate_c'], speed=report['speed'])), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
