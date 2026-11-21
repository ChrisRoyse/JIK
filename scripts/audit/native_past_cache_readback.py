"""Separate-process readback of the device-corrected cache's CPU proof."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import native_past_cache_support as proof
from claims.process_conditions import write_committed
from model.native_device_transport import transfer
from model.native_population_training import fingerprint
from text.constellation_corpus import need


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    helper = proof.device; original = helper.original; original.configure('cpu')
    first = proof.load(a.source, a.pin, 'native-past-cache-v1')
    need(first['device'] == 'cpu' and not first['gpu_qualified'] and first['pid'] != os.getpid(), 'PAST_CACHE_COLD_SCOPE')
    source, bundle, target, items, pins, previous = proof.sources(a.root)
    need(first['code'] == pins and first['source_state'] == source['bundle_state']
         and first['root'] == str(a.root) and first['input'] == proof.census(items[0]), 'PAST_CACHE_COLD_INPUT')
    prior = proof.original_program(a.root, pins); need(prior == first['original_program'], 'PAST_CACHE_COLD_PRIOR')
    helper.physical(a.source, first['files']); frozen = fingerprint(target.state_dict())
    with helper.device_scope('cpu', a.output):
        phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
        saved = original.checked(a.source, 'cache.pt', first['checkpoints']['cache.pt'])
        actual = proof.cache_proof(bundle, target, items[0], 'cpu')
        comparison = helper.exact(actual, saved)
        old = original.checked(a.root/proof.CPU[0], 'cache.pt', previous['files']['cache.pt'])
        original_comparison = helper.exact(proof.legacy_cache(actual), old)
        artifact = original.source.runtime.persist(a.output/'cache.pt', actual)
        phases['independent_cache_replay_and_readback'] = time.perf_counter()-tick; tick = time.perf_counter()
        broken = deepcopy(saved)
        next(v for v in broken['values']['candidate-False']['gradients'].values() if v is not None).reshape(-1)[0] += 1
        malformed = list(items[0]['frames'][:4]); malformed[1] = dict(malformed[1]); malformed[1].pop(next(iter(malformed[1])))
        negative = dict(artifact_pin=proof.reject(lambda:original.checked(a.source, 'cache.pt', dict(first['checkpoints']['cache.pt'], sha256='0'*64))),
            report_pin=proof.reject(lambda:proof.load(a.source, '0'*64, 'native-past-cache-v1')),
            gradient=proof.reject(lambda:helper.exact(broken, saved)),
            roster=proof.reject(lambda:transfer(malformed, 'cpu')),
            missing_program=proof.reject(lambda:proof.program_gate(None, pins)),
            signed_zero=proof.reject(lambda:helper.exact(torch.tensor([-0.]), torch.tensor([0.]))))
        need(proof.census(items[0]) == first['input'], 'PAST_CACHE_COLD_SOURCE_MUTATION')
        helper.final_state(target, frozen, pins, 'cpu'); helper.physical(a.source, first['files'])
        result = dict(schema='native-past-cache-cold-v1', complete=True, device='cpu', pid=os.getpid(),
            source=str(a.source), source_pin=a.pin, source_state=source['bundle_state'], code=pins,
            input=first['input'], original_program=prior, source_transforms=proof.source_transforms(),
            checkpoints={'cache.pt':artifact}, comparison=comparison, original_cache_comparison=original_comparison,
            controls=negative, transport=actual['transport'], cache_controls=actual['negative_controls'],
            all_exact=True, cache_cpu_qualified=True, gpu_qualified=False, optimizer_updates=0)
        helper.finish(a.output, began, cpu0, phases, tick, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root', 'source', 'output'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--pin', required=True); a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists(): write_committed(a.output/'failure.json', dict(error=repr(exc), cuda_initialized=torch.cuda.is_initialized()))
        raise
