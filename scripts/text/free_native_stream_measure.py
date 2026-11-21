"""Stream complete-answer native readings on CUDA, with a full cold recomputation."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'lens')]
import numpy as np
import torch
from claims.process_conditions import write_committed as write
from lens.catalogue import by_name
from lens.learned import LearnedLens, weights_sha256, preprocessing_sha256
from lenscommon import take_lease, release_lease
from model import free_answer_catalog as catalog
from model import free_native_stream as stream
from text.canonical_windows import contract, forward, exact_reference
from text.constellation_corpus import need
from text.legal_native_batch import NativeBatchSession
from text.legal_reuse_input import ReuseInputs


def gpu_owner(output):
    """Fail before model loading; the lease serializes the check with MNLM jobs."""
    resident = subprocess.check_output(['nvidia-smi'], text=True)
    (output / 'gpu-before.txt').write_text(resident)
    active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                     '--format=csv,noheader'], text=True)
    need(not active.strip(), 'FREE_NATIVE_STREAM_GPU_BUSY')
    take_lease('29', 'bounded-complete-answer-native-stream')
    try:
        active = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name',
                                         '--format=csv,noheader'], text=True)
        need(not active.strip(), 'FREE_NATIVE_STREAM_GPU_BUSY')
        need(torch.cuda.is_available(), 'FREE_NATIVE_STREAM_GPU_REQUIRED')
    except BaseException:
        release_lease(); raise


def memory_check(rows, dims, maximum):
    # Conservative physical working-set estimate, never a total-work allowance.
    required = sum(r['bytes'] * 64 + r['windows'] * (maximum * 256 + dims * 12) for r in rows)
    available = int(next(s.split()[1] for s in Path('/proc/meminfo').read_text().splitlines()
                         if s.startswith('MemAvailable:'))) * 1024
    need(required <= available // 4, 'FREE_NATIVE_STREAM_PHYSICAL_TILE_REQUIRED')
    return required


def lane(work, name, output, reader, cold):
    started = tick = time.perf_counter(); expected = work.report['instruments'][name]
    lens = LearnedLens(by_name(name), 'cuda'); writer = None
    try:
        need(contract(lens) == work.contracts[name] and not lens.model.training
             and all(not p.requires_grad for p in lens.model.parameters()), 'FREE_NATIVE_STREAM_FROZEN_LENS')
        torch.cuda.reset_peak_memory_stats()
        writer = stream.Writer(output, name, expected['lens_id'], expected['dims'])
        phases = dict(load=time.perf_counter() - tick, work_read_and_allocate=0., reuse=0., forward=0., checks=0., persist=0.)
        forward_calls = controls = max_payload = 0
        groups = iter(work.groups(name))
        while True:
            tick = time.perf_counter()
            rows = next(groups, None)
            if rows is None:
                phases['work_read_and_allocate'] += time.perf_counter() - tick
                break
            max_payload = max(max_payload, memory_check(rows, lens.dim, lens.spec['max_len']))
            bounds = np.r_[np.int64(0), np.cumsum([r['windows'] for r in rows], dtype=np.int64)]
            values = np.empty((int(bounds[-1]), lens.dim), dtype=np.float32)
            traces = [None] * len(rows); reused = [False] * len(rows)
            reuse = [] if cold else [i for i, r in enumerate(rows) if r['uid'] is not None]
            phases['work_read_and_allocate'] += time.perf_counter() - tick
            tick = time.perf_counter()
            if reuse:
                need(reader is not None, 'FREE_NATIVE_STREAM_REUSE_READER')
                for i in reuse:
                    need(reader.source.input(rows[i]['uid'])['text'].encode() == rows[i]['text'].encode(),
                         'FREE_NATIVE_STREAM_REUSE_BYTES')
                cached = reader.read_many(name, [rows[i]['uid'] for i in reuse])
                need(cached.lens_id == expected['lens_id'], 'FREE_NATIVE_STREAM_REUSE_IDENTITY')
                for j, i in enumerate(reuse):
                    block, trace = cached.input(j)
                    need(len(block) == rows[i]['windows'], 'FREE_NATIVE_STREAM_REUSE_WINDOWS')
                    values[bounds[i]:bounds[i + 1]] = block; traces[i] = trace; reused[i] = True
                del cached, block
            phases['reuse'] += time.perf_counter() - tick; tick = time.perf_counter()
            order = list(reversed(range(len(rows)))) if cold else [i for i in range(len(rows)) if not reused[i]]
            cohort = 8 if cold else 32
            for start in range(0, len(order), cohort):
                selected = order[start:start + cohort]
                v, b, t, _ = forward(lens, [rows[i]['text'] for i in selected]); forward_calls += 1
                for j, i in enumerate(selected):
                    need(int(b[j + 1] - b[j]) == rows[i]['windows'], 'FREE_NATIVE_STREAM_FORWARD_WINDOWS')
                    values[bounds[i]:bounds[i + 1]] = v[b[j]:b[j + 1]]; traces[i] = t[j]
                del v, b, t
            phases['forward'] += time.perf_counter() - tick; tick = time.perf_counter()
            # Every input is cold-recomputed. Additional independent contexts probe the first batch.
            if writer.batches == 0:
                probes = sorted({0, max(range(len(rows)), key=lambda i: rows[i]['windows'])})
                for selection in (probes, list(reversed(probes)), probes + probes, *[[i] for i in probes]):
                    v, b, t, _ = forward(lens, [rows[i]['text'] for i in selection]); forward_calls += 1
                    exact_reference(values, bounds, traces, v, b, t, selection); controls += 1
                    del v, b, t
            phases['checks'] += time.perf_counter() - tick; tick = time.perf_counter()
            writer.add(rows, values, bounds, traces, reused)
            del values, bounds, traces, rows
            phases['persist'] += time.perf_counter() - tick
        tick = time.perf_counter(); result = writer.summary()
        need(all(result[k] == expected[k] for k in ('inputs', 'windows', 'active_tokens', 'batches', 'dims', 'lens_id'))
             and result['reused'] == (0 if cold else expected['reused']), 'FREE_NATIVE_STREAM_LANE_TOTALS')
        need(weights_sha256(lens.snap)[0] == lens.sha256 and preprocessing_sha256(lens.snap) == lens.preprocessing,
             'FREE_NATIVE_STREAM_WEIGHTS_CHANGED')
        work.fresh(); phases['checks'] += time.perf_counter() - tick
        seconds = time.perf_counter() - started
        need(.9 <= sum(phases.values()) / seconds <= 1.001, 'FREE_NATIVE_STREAM_PHASE_COVERAGE')
        result.update(contract=work.contracts[name], encoder_loads=1, forward_calls=forward_calls,
            cohort_controls=controls, all_recomputed=cold, peak_working_estimate=max_payload,
            peak_cuda_allocated=torch.cuda.max_memory_allocated(), peak_cuda_reserved=torch.cuda.max_memory_reserved(),
            phases=phases, seconds=seconds)
        return result
    finally:
        if 'groups' in locals():
            groups.close()
        if writer is not None:
            writer.close()
        del lens; torch.cuda.empty_cache()


def run(a):
    a.output.mkdir(exist_ok=False); started = time.perf_counter(); leased = False; results = {}; errors = []
    pins = stream.code()
    try:
        gpu_owner(a.output); leased = True
        work = stream.NativeWork(a.work, a.pin, a.work_readback, a.work_readback_pin)
        previous = None
        if a.reference is not None:
            previous = catalog.read(a.reference / 'report.json', a.reference_pin)
            need(previous['complete'] is True and previous['schema'] == stream.SCHEMA
                 and previous['work'] == dict(path=str(a.work), pin=a.pin) and previous['code'] == pins
                 and previous['cold_reference'] is None, 'FREE_NATIVE_STREAM_COLD_PARENT')
        torch.set_num_threads(32); torch.use_deterministic_algorithms(True)
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        with ExitStack() as stack:
            reader = None
            if work.report['reused'] and previous is None:
                ref = work.report['cache_source']; source = ReuseInputs(ref['path'], ref['pin'])
                stack.callback(source.table.close)
                for value in source.arrays.values():
                    stack.callback(value._mmap.close)
                reader = NativeBatchSession(work.bank.root, work.bank.pin, source)
            for name in work.bank.config['roster']:
                try:
                    results[name] = lane(work, name, a.output / name, reader, previous is not None)
                except Exception as exc:
                    errors.append(dict(instrument=name, error=repr(exc)))
                    write(a.output / (name + '-failure.json'), errors[-1])
            if reader is not None:
                reader.fresh()
        work.fresh(); need(stream.code() == pins, 'FREE_NATIVE_STREAM_CHANGED')
        result = dict(schema=stream.SCHEMA, complete=not errors, errors=errors, code=pins,
            work=dict(path=str(a.work), pin=a.pin), work_readback=work.cold,
            cold_reference=None if previous is None else dict(path=str(a.reference), pin=a.reference_pin),
            source_counts=work.report['source_counts'], source_scope=work.report['source_scope'], full_query=work.report['full_query'],
            instruments=results, gpu_used=True, scientific_admission=False, serving=False, capability_demonstrated=False,
            independent_readback_pending=True, outcome_checks_pending=True, seconds=time.perf_counter() - started,
            peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024, acceptance='author-checked')
        pin = write(a.output / 'report.json', result); print(json.dumps(dict(pin=pin, complete=not errors)), flush=True)
        need(not errors, 'FREE_NATIVE_STREAM_INCOMPLETE')
    except BaseException as exc:
        write(a.output / 'failure.json', dict(error=repr(exc), instruments=results)); raise
    finally:
        if leased:
            release_lease()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('work', 'work-readback', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    for n in ('pin', 'work-readback-pin'):
        p.add_argument('--' + n, required=True)
    p.add_argument('--reference', type=Path); p.add_argument('--reference-pin')
    run(p.parse_args())
