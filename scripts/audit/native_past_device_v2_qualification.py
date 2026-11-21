"""Explicit CUDA qualification of the CPU-proven past-mask update; no promotion."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if '--cpu-proof' in sys.argv: os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import native_past_cache_support as proof
from audit.native_past_cache_support import legacy_cache
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import file_sha, need


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    runtime = 'cpu' if a.cpu_proof else 'cuda'; helper = proof.device; original = helper.original
    original.configure(runtime)
    source, bundle, target, all_items, pins, previous = proof.sources(a.root)
    items = all_items[:2] if a.cpu_proof else all_items
    program = None if a.program_proof is None else dict(path=str(a.program_proof), pin=a.program_proof_pin)
    if runtime == 'cuda': proof.program_gate(program, pins)
    with helper.device_scope(runtime, a.output):
        target = target.to(runtime); frozen = fingerprint(target.state_dict()); policy = dict(bundle['policy'], device=runtime)
        phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
        for name, pin in pins.items():
            path = a.output/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((proof.REPO/name).read_bytes()); need(file_sha(path) == pin, 'PAST_DEVICE_SOURCE_COPY')
        phases['source_capture'] = time.perf_counter()-tick; tick = time.perf_counter()
        files = {}; cases = {}; timings = []; negatives = {}; comparisons = dict(tensors=0, bytes=0)
        held = next(i for i in bundle['items'] if i['side'] == 'query')
        for architecture in original.base.ARCHITECTURES:
            models = {arm:proof.make(bundle, target, architecture, runtime) for arm in proof.UPDATES}
            helper.exact(original.cpu((models['reference'][0].state_dict(), models['reference'][1].state_dict())),
                         original.cpu((models['candidate'][0].state_dict(), models['candidate'][1].state_dict())))
            states = []
            for step, item in enumerate(items):
                outputs = {}
                for arm in (('reference', 'candidate') if step%2 == 0 else ('candidate', 'reference')):
                    model, opt = models[arm]; original.sync(runtime); start = time.perf_counter()
                    record, gradients, noise = proof.UPDATES[arm](model, opt, item, step, policy, target=target)
                    original.sync(runtime)
                    timings.append(dict(architecture=architecture, arm=arm, step=step+1, seconds=time.perf_counter()-start))
                    value = original.payload(model, opt, record, gradients, noise)
                    name = f'{architecture}-{arm}-{step+1}.pt'
                    files[name] = original.source.runtime.persist(a.output/name, value); outputs[arm] = value
                    if runtime == 'cpu':
                        prior = original.checked(a.root/proof.CPU[0], name, previous['files'][name])
                        helper.exact(value, prior)
                count = helper.exact(outputs['reference'], outputs['candidate'])
                for name in comparisons: comparisons[name] += count[name]
                name = f'{architecture}-candidate-{step+1}.pt'
                saved = original.checked(a.output, name, files[name])
                models['candidate'] = proof.make(bundle, target, architecture, runtime, saved, step+1)
                states.append(fingerprint(saved))
            cases[architecture] = states
            checks = {arm:proof.controls(proof.UPDATES[arm], *models[arm], items[0], held, target, len(items), policy)
                      for arm in proof.UPDATES}
            helper.exact(checks['reference'], checks['candidate']); negatives[architecture] = checks
            write_committed(a.output/f'partial-{architecture}.json', dict(states=states, controls=checks,
                timings=[r for r in timings if r['architecture'] == architecture]))
            print(json.dumps(dict(architecture=architecture, exact_pairs=len(items))), flush=True)
            del models, outputs, model, opt, saved, value; gc.collect()
        phases['updates_persistence_controls'] = time.perf_counter()-tick; tick = time.perf_counter()
        cache = proof.cache_proof(bundle, target, items[0], runtime)
        files['cache.pt'] = original.source.runtime.persist(a.output/'cache.pt', cache)
        if runtime == 'cpu':
            helper.exact(legacy_cache(cache), original.checked(a.root/proof.CPU[0], 'cache.pt', previous['files']['cache.pt']))
        phases['cache_boundaries'] = time.perf_counter()-tick; tick = time.perf_counter()
        helper.final_state(target, frozen, pins, runtime); helper.physical(a.output, files)
        phases['final_source_readback'] = time.perf_counter()-tick; tick = time.perf_counter()
        result = dict(schema='native-past-device-v2', complete=True, pid=os.getpid(), device=runtime,
            code=pins, prior_cpu_pin=proof.CPU[1], prior_cold_pin=proof.COLD[1], program_proof=program,
            source_state=source['bundle_state'], policy=policy, runtime=helper.runtime(runtime),
            documents=len(items), targets=sum(len(i['codes']) for i in items), architectures=3,
            executed_updates=6*len(items), candidate_restarts=3*len(items), checkpoints=files,
            cases=cases, timings=timings, comparisons=comparisons, controls=negatives,
            cache_controls=cache['negative_controls'], all_exact=True, cuda_producer_exact=runtime == 'cuda',
            gpu_qualified=False, qualification_scope='paired device updates; independent cold replay still required')
        helper.finish(a.output, began, cpu0, phases, tick, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root', 'output'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--program-proof', type=Path); p.add_argument('--program-proof-pin')
    p.add_argument('--cpu-proof', action='store_true'); a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists(): write_committed(a.output/'failure.json', dict(error=type(exc).__name__, detail=str(exc),
            cuda_initialized=torch.cuda.is_initialized(), pid=os.getpid()))
        raise
