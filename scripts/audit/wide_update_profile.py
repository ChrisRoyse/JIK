"""Where one wide-predictor training update spends its time, by Python function and by operator (#30, issue #5).

Written 2026-11-10. Measured before it: one CPU thread at ~90% while the GPU is 15-45% busy; 257,237 kernels
per 10 updates; wall time per update nearly the same at w128-l2 and w512-l8 (0.48 s vs 0.51 s over 20,000
updates); steady-state document load 0.04-0.07 s. This names the callers. The update is
audit/wide_capacity_pilot.train_document, unchanged, on DOCS documents of the epoch-0 order from OFFSET
(a fresh model of the given shape; nothing is saved or adopted). Three passes over the same documents:
synchronised wall time per document, cProfile (Python frames), torch.profiler (operators, CPU and CUDA).
Proves the bottleneck before any concurrency or batching change; changes nothing. CUDA only, under the lease.
"""
import argparse
import cProfile
import io
import json
from pathlib import Path
import pstats
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from text.constellation_corpus import file_sha, need

DOCS, OFFSET, WARM = 40, 9000, 5


def table(profile, key, n):
    s = io.StringIO(); pstats.Stats(profile, stream=s).strip_dirs().sort_stats(key).print_stats(n); return s.getvalue()


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import PIPE, ROOT, SEED, train_document
    from audit.wide_scale_training import SHAPES, build
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.legal_complete_answer_plan import SIDES
    from model.task_answer_training import extension
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--arm', choices=sorted(SHAPES), default='w512-l8')
    a = p.parse_args(); need(not a.output.exists(), 'UPDATE_PROFILE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    gpu_ready(a.output); take_lease('30', 'wide-update-profile')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        corpus, *_ = prepare(ROOT); train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        order = [int(d) for d in np.random.default_rng(SEED).permutation(train)[OFFSET:OFFSET+DOCS+WARM]]
        loads, items = [], []
        for d in order:
            t = time.perf_counter(); items.append(corpus.example(d, fitting=True)); loads.append(time.perf_counter()-t)
        model, opt, _, gen = build(SHAPES[a.arm], 1e-4, 274620, target, target_pin, device)
        run = lambda it: train_document(model, opt, it[0], it[1], target, device, gen)
        for it in items[:WARM]: run(it)
        items = items[WARM:]; atoms = [len(i[0]['context'])+len(i[0]['answers']) for i in items]; secs = []
        for it in items:
            torch.cuda.synchronize(); t = time.perf_counter(); run(it); torch.cuda.synchronize(); secs.append(time.perf_counter()-t)
        prof = cProfile.Profile(); prof.enable()
        for it in items: run(it)
        torch.cuda.synchronize(); prof.disable()
        (a.output/'python-tottime.txt').write_text(table(prof, 'tottime', 60)); (a.output/'python-cumulative.txt').write_text(table(prof, 'cumulative', 90))
        acts = [torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        with torch.profiler.profile(activities=acts) as tp:
            torch.cuda.synchronize(); t = time.perf_counter()
            for it in items[:10]: run(it)
            torch.cuda.synchronize(); wall = time.perf_counter()-t
        avg = tp.key_averages()
        (a.output/'operators-self-cpu.txt').write_text(avg.table(sort_by='self_cpu_time_total', row_limit=45, max_name_column_width=60))
        (a.output/'operators-count.txt').write_text('\n'.join(f'{e.count:9d} {e.self_cpu_time_total/1e6:9.3f}s {e.key}' for e in sorted(avg, key=lambda e: -e.count)[:60]))
        kernels = [e for e in tp.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        report = dict(schema='wide-update-profile-v1', arm=SHAPES[a.arm], documents=order[WARM:], atoms=dict(total=int(sum(atoms)), mean=float(np.mean(atoms))),
                      load_seconds=dict(mean=float(np.mean(loads)), p50=float(np.median(loads))),
                      update_seconds=dict(mean=float(np.mean(secs)), per_atom=float(sum(secs)/sum(atoms)), total=float(sum(secs))),
                      operators=dict(updates=10, atoms=int(sum(atoms[:10])), wall_seconds=wall, kernels=len(kernels),
                                     cuda_kernel_seconds=sum(e.device_time_total for e in kernels)/1e6),
                      files={n: file_sha(a.output/n) for n in ('python-tottime.txt', 'python-cumulative.txt', 'operators-self-cpu.txt', 'operators-count.txt')},
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in ('audit/wide_update_profile.py', 'audit/wide_capacity_pilot.py', 'model/wide_answer_predictor.py')},
                      complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(report=pin, update_seconds=report['update_seconds'], load_seconds=report['load_seconds'], operators=report['operators'])), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
