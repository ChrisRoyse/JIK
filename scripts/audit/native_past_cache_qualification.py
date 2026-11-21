"""Execute repaired cache transport on the real retained CPU cohort, without training."""
import argparse
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import native_past_cache_support as proof
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import file_sha, need


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    helper = proof.device; original = helper.original; original.configure('cpu')
    source, bundle, target, items, pins, previous = proof.sources(a.root)
    prior = proof.original_program(a.root, pins); frozen = fingerprint(target.state_dict())
    with helper.device_scope('cpu', a.output):
        phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
        input_census = proof.census(items[0]); write_committed(a.output/'input.json', input_census)
        for name in proof.NEW:
            path = a.output/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((proof.REPO/name).read_bytes()); need(file_sha(path) == pins[name], 'PAST_CACHE_SOURCE_COPY')
        phases['source_capture'] = time.perf_counter()-tick; tick = time.perf_counter()
        cache = proof.cache_proof(bundle, target, items[0], 'cpu')
        old = original.checked(a.root/proof.CPU[0], 'cache.pt', previous['files']['cache.pt'])
        comparison = helper.exact(proof.legacy_cache(cache), old)
        artifact = original.source.runtime.persist(a.output/'cache.pt', cache)
        helper.exact(cache, original.checked(a.output, 'cache.pt', artifact))
        phases['transport_cache_and_persistence'] = time.perf_counter()-tick; tick = time.perf_counter()
        helper.final_state(target, frozen, pins, 'cpu')
        result = dict(schema='native-past-cache-v1', complete=True, device='cpu', pid=os.getpid(),
            root=str(a.root), code=pins, source_state=source['bundle_state'], input=input_census,
            original_program=prior, source_transforms=proof.source_transforms(),
            checkpoints={'cache.pt':artifact}, original_cache_comparison=comparison,
            transport=cache['transport'], cache_controls=cache['negative_controls'],
            all_exact=True, gpu_qualified=False, optimizer_updates=0,
            scope='Four real native frames, both cache implementations, attached/detached gradients and restored fourth frame. CUDA not executed.')
        helper.finish(a.output, began, cpu0, phases, tick, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root', 'output'): p.add_argument('--'+n, type=Path, required=True)
    a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists(): write_committed(a.output/'failure.json', dict(error=repr(exc), cuda_initialized=torch.cuda.is_initialized()))
        raise
