"""Cold exact replay and balanced warm CUDA timings of the past-mask candidate."""
import argparse
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if '--cpu-proof' in sys.argv: os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import native_past_device_support as proof
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import need


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    runtime = 'cpu' if a.cpu_proof else 'cuda'; helper = proof.device; original = helper.original
    original.configure(runtime)
    r = proof.load(a.source, a.pin, 'native-past-device-v1')
    documents = 2 if a.cpu_proof else 5; repeats = 1 if a.cpu_proof else 4
    need(r['device'] == runtime and r['pid'] != os.getpid() and r['documents'] == documents
         and r['executed_updates'] == 6*documents and r['candidate_restarts'] == 3*documents
         and r['cuda_producer_exact'] == (runtime == 'cuda'), 'PAST_DEVICE_COLD_SCOPE')
    source, bundle, target, all_items, pins, _ = proof.sources(a.root); items = all_items[:documents]
    need(r['code'] == pins and r['source_state'] == source['bundle_state'], 'PAST_DEVICE_COLD_SOURCE')
    if runtime == 'cuda': proof.program_gate(r['program_proof'], pins)
    with helper.device_scope(runtime, a.output):
        target = target.to(runtime); frozen = fingerprint(target.state_dict()); policy = dict(bundle['policy'], device=runtime)
        need(policy == r['policy'] and helper.runtime(runtime) == r['runtime'], 'PAST_DEVICE_COLD_RUNTIME')
        phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
        timings = []; states = []; restarts = []; files = {}; comparisons = dict(tensors=0, bytes=0)
        for architecture in original.base.ARCHITECTURES:
            expected = {arm:[original.checked(a.source, f'{architecture}-{arm}-{step+1}.pt',
                        r['checkpoints'][f'{architecture}-{arm}-{step+1}.pt']) for step in range(documents)] for arm in proof.UPDATES}
            for ref, cand in zip(expected['reference'], expected['candidate']): helper.exact(ref, cand)
            for repetition in range(repeats):
                order = ('reference', 'candidate') if repetition%2 == 0 else ('candidate', 'reference')
                for arm in order:
                    model, opt = proof.make(bundle, target, architecture, runtime); elapsed = []
                    for step, item in enumerate(items):
                        original.sync(runtime); start = time.perf_counter()
                        record, gradients, noise = proof.UPDATES[arm](model, opt, item, step, policy, target=target)
                        original.sync(runtime); elapsed.append(time.perf_counter()-start)
                        actual = original.payload(model, opt, record, gradients, noise)
                        count = helper.exact(actual, expected[arm][step])
                        for name in comparisons: comparisons[name] += count[name]
                        if repetition == 0: states.append(dict(architecture=architecture, arm=arm, step=step+1, state=fingerprint(actual)))
                        restart = (runtime == 'cpu' and arm == 'candidate' and step == 0) or (
                            runtime == 'cuda' and repetition == 3 and step == 2)
                        if restart:
                            name = f'{architecture}-{arm}-restart.pt'
                            files[name] = original.source.runtime.persist(a.output/name, actual)
                            saved = original.checked(a.output, name, files[name])
                            model, opt = proof.make(bundle, target, architecture, runtime, saved, step+1)
                            restarts.append(dict(architecture=architecture, arm=arm, step=step+1, state=files[name]['state']))
                    timings.append(dict(architecture=architecture, arm=arm, repetition=repetition,
                                        order=order, seconds=elapsed, total=sum(elapsed), warmup=repetition == 0))
                    del model, opt, actual; gc.collect()
            del expected
            print(json.dumps(dict(architecture=architecture, replayed_updates=2*documents*repeats, exact=True)), flush=True)
        phases['replay_persistence_timing'] = time.perf_counter()-tick; tick = time.perf_counter()
        cache = original.checked(a.source, 'cache.pt', r['checkpoints']['cache.pt'])
        helper.exact(cache, proof.cache_proof(bundle, target, items[0], runtime))
        name = 'shared-candidate-1.pt'; saved = original.checked(a.source, name, r['checkpoints'][name])
        gradient = deepcopy(saved); next(iter(gradient['gradients'].values())).reshape(-1)[0] += 1
        moment = deepcopy(saved); next(iter(moment['optimizer']['state'].values()))['exp_avg'].reshape(-1)[0] += 1
        negatives = dict(artifact_pin=proof.reject(lambda:original.checked(a.source, name, dict(r['checkpoints'][name], sha256='0'*64))),
            report_pin=proof.reject(lambda:proof.load(a.source, '0'*64, 'native-past-device-v1')),
            gradient=proof.reject(lambda:helper.exact(gradient, saved)), moment=proof.reject(lambda:helper.exact(moment, saved)),
            signed_zero=proof.reject(lambda:helper.exact(torch.tensor([-0.]), torch.tensor([0.]))),
            program_required=proof.reject(lambda:proof.program_gate(None, pins)))
        speed = {}
        if runtime == 'cuda':
            for architecture in original.base.ARCHITECTURES:
                rows = [row for row in timings if row['architecture'] == architecture and not row['warmup']]
                ref = [row['total'] for row in rows if row['arm'] == 'reference']
                candidate = [row['total'] for row in rows if row['arm'] == 'candidate']
                speed[architecture] = dict(reference=ref, candidate=candidate, reference_median=statistics.median(ref),
                    candidate_median=statistics.median(candidate), median_ratio=statistics.median(candidate)/statistics.median(ref))
        helper.final_state(target, frozen, pins, runtime); helper.physical(a.source, r['files'])
        write_committed(a.output/'timings.json', timings); write_committed(a.output/'states.json', states)
        phases['cache_controls_final_readback'] = time.perf_counter()-tick; tick = time.perf_counter()
        result = dict(schema='native-past-device-cold-v1', complete=True, pid=os.getpid(), device=runtime,
            code=pins, source=str(a.source), source_pin=a.pin, source_state=r['source_state'], runtime=r['runtime'],
            documents=documents, targets=r['targets'], all_exact=True, replayed_updates=6*documents*repeats,
            restart_count=len(restarts), restarts=restarts, comparisons=comparisons, controls=negatives,
            speed=speed, checkpoints=files, gpu_qualified=runtime == 'cuda',
            qualification_scope='retained cohort only; production continuation and promotion need a separate handoff')
        helper.finish(a.output, began, cpu0, phases, tick, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root', 'source', 'output'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--pin', required=True); p.add_argument('--cpu-proof', action='store_true'); a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists(): write_committed(a.output/'failure.json', dict(error=type(exc).__name__, detail=str(exc),
            cuda_initialized=torch.cuda.is_initialized(), pid=os.getpid()))
        raise
