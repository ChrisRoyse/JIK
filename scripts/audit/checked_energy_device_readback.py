"""Separate device replay and paired warm timing for checked-energy qualification."""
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

from audit import checked_energy_device_qualification as proof
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import need


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    device = 'cpu' if a.cpu_proof else 'cuda'; proof.original.configure(device)
    report = proof.load_report(a.source, a.pin, 'checked-energy-device-v1')
    need(report['device'] == device and report['pid'] != os.getpid() and report['executed_updates'] == 30
         and report['cuda_producer_exact'] == (device == 'cuda'), 'CHECKED_DEVICE_COLD_SCOPE')
    source, bundle, target, items, pins, cpu_report = proof.sources(a.root)
    need(pins == report['code'] and source['bundle_state'] == report['source_state'], 'CHECKED_DEVICE_COLD_SOURCE')
    if device == 'cuda': proof.program_gate(report['program_proof'], pins)
    with proof.device_scope(device, a.output):
        target = target.to(device); frozen = fingerprint(target.state_dict())
        policy = dict(bundle['policy'], device=device)
        need(policy == report['policy'] and proof.runtime(device) == report['runtime'], 'CHECKED_DEVICE_COLD_RUNTIME')
        phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
        timings = []; states = []; restarts = []; files = {}; comparisons = dict(tensors=0, bytes=0)
        for architecture in proof.original.base.ARCHITECTURES:
            # One architecture's authentic checkpoints are reused across timing passes.
            expected = {arm: [proof.original.checked(a.source, f'{architecture}-{arm}-{step+1}.pt',
                            report['checkpoints'][f'{architecture}-{arm}-{step+1}.pt']) for step in range(len(items))]
                        for arm in ('reference', 'candidate')}
            for reference, candidate in zip(expected['reference'], expected['candidate']):
                proof.exact(reference, candidate)
            for repetition in range(4):
                order = ('reference', 'candidate') if repetition % 2 == 0 else ('candidate', 'reference')
                for arm in order:
                    model, opt = proof.make(bundle, target, architecture, device, arm); elapsed = []
                    # Independent original update on warm-up; active path for timed passes.
                    update = proof.original.base.update if repetition == 0 and arm == 'reference' else proof.original.active.update
                    for step, item in enumerate(items):
                        proof.original.sync(device); start = time.perf_counter()
                        record, gradients, noise = update(model, opt, item, step, policy, target=target)
                        proof.original.sync(device); elapsed.append(time.perf_counter()-start)
                        actual = proof.original.payload(model, opt, record, gradients, noise)
                        count = proof.exact(actual, expected[arm][step])
                        for name in comparisons: comparisons[name] += count[name]
                        if repetition == 0:
                            states.append(dict(architecture=architecture, arm=arm, step=step+1, state=fingerprint(actual)))
                        if repetition == 3 and step == 2:
                            name = f'{architecture}-{arm}-restart.pt'
                            files[name] = proof.original.source.runtime.persist(a.output/name, actual)
                            saved = proof.original.checked(a.output, name, files[name])
                            model, opt = proof.restore(bundle, target, architecture, device, arm, saved, step+1)
                            restarts.append(dict(architecture=architecture, arm=arm, step=step+1, state=files[name]['state']))
                    timings.append(dict(architecture=architecture, arm=arm, repetition=repetition, order=order,
                                        seconds=elapsed, total=sum(elapsed), warmup=repetition == 0))
                    del model, opt, actual; gc.collect()
            del expected
            print(json.dumps(dict(architecture=architecture, replayed_updates=40, exact=True)), flush=True)
        phases['replay_persistence_timing'] = time.perf_counter()-tick; tick = time.perf_counter()
        scores = proof.original.checked(a.source, 'scores.pt', report['checkpoints']['scores.pt'])
        for pair in scores: proof.exact(pair['reference'], pair['candidate'])
        name = 'shared-candidate-1.pt'
        saved = proof.original.checked(a.source, name, report['checkpoints'][name])
        gradient = deepcopy(saved); next(iter(gradient['gradients'].values())).reshape(-1)[0] += 1
        moment = deepcopy(saved); next(iter(moment['optimizer']['state'].values()))['exp_avg'].reshape(-1)[0] += 1
        negatives = {}
        for label, call in (
            ('artifact_pin', lambda: proof.original.checked(a.source, name, dict(report['checkpoints'][name], sha256='0'*64))),
            ('gradient', lambda: proof.exact(gradient, saved)), ('moment', lambda: proof.exact(moment, saved)),
            ('signed_zero', lambda: proof.exact(torch.tensor([-0.]), torch.tensor([0.]))),
            ('program_proof_required', lambda: proof.program_gate(None, pins))):
            try: call()
            except ValueError as exc: negatives[label] = str(exc)
            else: raise AssertionError('CHECKED_DEVICE_COLD_NEGATIVE_ACCEPTED:'+label)
        speed = {}
        for architecture in proof.original.base.ARCHITECTURES:
            rows = [r for r in timings if r['architecture'] == architecture and not r['warmup']]
            ref = [r['total'] for r in rows if r['arm'] == 'reference']
            candidate = [r['total'] for r in rows if r['arm'] == 'candidate']
            speed[architecture] = dict(reference=ref, candidate=candidate,
                reference_median=statistics.median(ref), candidate_median=statistics.median(candidate),
                median_ratio=statistics.median(candidate)/statistics.median(ref))
        proof.final_state(target, frozen, pins, device)
        proof.physical(a.source, report['files'])
        write_committed(a.output/'timings.json', timings); write_committed(a.output/'states.json', states)
        phases['controls_final_source_readback'] = time.perf_counter()-tick; tick = time.perf_counter()
        result = dict(schema='checked-energy-device-cold-v1', complete=True, pid=os.getpid(), device=device,
            code=pins, source=str(a.source), source_pin=a.pin, source_state=report['source_state'],
            runtime=report['runtime'], all_exact=True, replayed_updates=120, distinct_update_cases=15,
            restart_count=len(restarts), restarts=restarts, comparisons=comparisons, controls=negatives,
            speed=speed, checkpoints=files, gpu_qualified=device == 'cuda',
            qualification_scope='retained 5-document cohort; production continuation and promotion require a separate handoff')
        proof.finish(a.output, began, cpu0, phases, tick, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root', 'source', 'output'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--pin', required=True); p.add_argument('--cpu-proof', action='store_true'); a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists():
            write_committed(a.output/'failure.json', dict(error=type(exc).__name__, detail=str(exc),
                            cuda_initialized=torch.cuda.is_initialized(), pid=os.getpid()))
        raise
