"""Cost probe for scaling the wide answer predictor (#30, after the full-pool recall result).

Written 2026-11-09 before any larger shape was trained. wide-capacity-pilot-v2 measured the same wall
time per 20,000 updates for 0.38 M, 2.3 M and 8.1 M parameters (9,369 / 9,443 / 9,560 s), and the
seven-arm LOSO run with shared document loads cost the same per arm-update (0.52 s): the update is
not bound by model FLOPs or by loading. Before a scaling pilot is designed, this probe states the
cost against real N (issue #5) for each candidate shape, on the pilot's own trainer
(audit/wide_capacity_pilot.train_document, unchanged):
  peak   doc 5796, the largest TRAIN document (3,210 atoms): one update, peak CUDA memory, seconds
  rate   the first DOCS documents of the pilot's seeded TRAIN order: seconds per update (synchronised),
         seconds per corpus.example load (CPU, timed apart), atoms per document
  where  for the control shape and the largest shape, torch.profiler over PROFILE updates: summed
         CUDA kernel time, kernel-launch count and wall time (GPU busy fraction = kernel / wall)
Nothing is saved but the report; no weights leave the process. Reported, not gated, except that
every shape must finish doc 5796 within the 32 GB card (fail closed: WIDE_PROBE_OOM is recorded per
shape and the shape is excluded, never retried smaller). CUDA only, under the GPU lease.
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
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.legal_complete_answer_consumer import prepare
from audit.wide_capacity_pilot import LR, DECAY, SEED, PIPE, ROOT, train_document
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.legal_complete_answer_plan import SIDES
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from text.constellation_corpus import file_sha, need

SHAPES = tuple(dict(name=f'w{w}-l{l}', width=w, heads=w//32, layers=l)
               for w, l in ((128, 2), (256, 4), (384, 6), (512, 8), (768, 8), (1024, 12)))
DOCS, PROFILE = 200, 10


def sync_time(fn):
    torch.cuda.synchronize(); t = time.perf_counter(); out = fn(); torch.cuda.synchronize()
    return out, time.perf_counter()-t


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--docs', type=int, default=DOCS)
    p.add_argument('--shapes', default=','.join(s['name'] for s in SHAPES))
    a = p.parse_args(); need(not a.output.exists(), 'WIDE_PROBE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    shapes = [s for s in SHAPES if s['name'] in a.shapes.split(',')]; need(len(shapes) > 0, 'WIDE_PROBE_SHAPES')
    gpu_ready(a.output); take_lease('30', 'wide-scale-probe'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT)
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        order = [int(d) for d in np.random.default_rng(SEED).permutation(train)[:a.docs]]
        loads, items = [], []
        for d in order:
            t = time.perf_counter(); items.append(corpus.example(d, fitting=True)); loads.append(time.perf_counter()-t)
        big = corpus.example(5796, fitting=True); need(len(big[0]['context'])+len(big[0]['answers']) == 3210, 'WIDE_PROBE_DOCUMENT')
        atoms = [len(i[0]['context'])+len(i[0]['answers']) for i in items]
        report = dict(schema='wide-scale-probe-v1', docs=order, seed=SEED, lr=LR, decay=DECAY, request=file_sha(PIPE/'request.json'),
                      load_seconds=dict(mean=float(np.mean(loads)), p99=float(np.percentile(loads, 99))),
                      atoms=dict(mean=float(np.mean(atoms)), p50=float(np.median(atoms)), max=int(max(atoms))),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in (
                          'audit/wide_scale_probe.py', 'audit/wide_capacity_pilot.py', 'model/wide_answer_predictor.py')},
                      shapes={})
        print(json.dumps({k: report[k] for k in ('load_seconds', 'atoms')}), flush=True)
        for s in shapes:
            torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            model = WideAnswerModel(target, target_pin=target_pin, width=s['width'], heads=s['heads'], layers=s['layers'],
                                    seed=SEED).to(device); model.train()
            params = sum(q.numel() for q in model.parameters())
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
            gen = torch.Generator(device=device).manual_seed(SEED+7); row = dict(parameters=params)
            try:
                (_, peak_s) = sync_time(lambda: train_document(model, opt, big[0], big[1], target, device, gen))
                row['peak'] = dict(document=5796, seconds=peak_s, max_allocated=torch.cuda.max_memory_allocated(),
                                   max_reserved=torch.cuda.max_memory_reserved())
            except torch.OutOfMemoryError:
                row['peak'] = dict(document=5796, error='WIDE_PROBE_OOM'); report['shapes'][s['name']] = row
                print(json.dumps({s['name']: row}), flush=True); del model, opt; continue
            secs = []
            for item, request, _ in items:
                _, dt = sync_time(lambda: train_document(model, opt, item, request, target, device, gen)); secs.append(dt)
            secs = np.array(secs); per_atom = secs/np.array(atoms)
            row['rate'] = dict(seconds_per_update=dict(mean=float(secs.mean()), p50=float(np.median(secs)), p99=float(np.percentile(secs, 99))),
                               seconds_per_atom_mean=float(per_atom.mean()), updates=len(secs))
            if s is shapes[0] or s is shapes[-1]:
                acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                with torch.profiler.profile(activities=acts) as prof:
                    torch.cuda.synchronize(); t = time.perf_counter()
                    for item, request, _ in items[:PROFILE]: train_document(model, opt, item, request, target, device, gen)
                    torch.cuda.synchronize(); wall = time.perf_counter()-t
                ev = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
                kernel = sum(e.device_time_total for e in ev)/1e6
                row['where'] = dict(updates=PROFILE, wall_seconds=wall, cuda_kernel_seconds=kernel, kernels=len(ev),
                                    gpu_busy_fraction=kernel/wall, atoms=sum(atoms[:PROFILE]))
            report['shapes'][s['name']] = row; print(json.dumps({s['name']: row}), flush=True)
            del model, opt; torch.cuda.empty_cache()
        report.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
