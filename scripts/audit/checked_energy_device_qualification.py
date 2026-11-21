"""Explicit device qualification of the CPU-proven energy validation candidate."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import gc
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if '--cpu-proof' in sys.argv:
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import energy_placement_qualification as original
from audit.energy_placement_readback import exact
from claims.process_conditions import write_committed
from model.checked_energy_forecaster import CheckedEnergyForecaster, energy_loss
from model.native_population_training import cpu, fingerprint
from text.constellation_corpus import file_sha, need

REPO = Path(__file__).resolve().parents[1]
CPU = ('checked-energy-cpu-v1-20261025', 'c1aa7a8b76a5dc9d742215eb9c272fc24bdfaea27270b90a72f4606422f747d3')
COLD = ('checked-energy-cold-v1-20261025', 'aa6950019c8fff351a965e2a8bf027511b509ca9e8297f089996e76ad9a5d99a')
NEW = ('audit/checked_energy_device_qualification.py', 'audit/checked_energy_device_readback.py')


def physical(root, files):
    for name, ref in files.items():
        pin = ref['sha256'] if isinstance(ref, dict) else ref
        path = (root/name).resolve()
        need(path.is_relative_to(root.resolve()) and file_sha(path) == pin, 'CHECKED_DEVICE_FILE_PIN')


def cpu_evidence(root):
    first = original.source.pinned(root/CPU[0], CPU[1])
    cold = original.source.pinned(root/COLD[0], COLD[1])
    need(first['schema'] == 'checked-energy-qualification-v1' and first['complete']
         and first['all_updates_exact'] and first['device'] == 'cpu'
         and cold['schema'] == 'checked-energy-readback-v1' and cold['complete']
         and cold['all_exact'] and cold['device'] == 'cpu' and cold['source_pin'] == CPU[1]
         and first['code'] == cold['code'] and cold['paired_states'] == 15
         and cold['replayed_updates'] == 30 and first['scope']['paired_updates'] == 15,
         'CHECKED_DEVICE_CPU_PROOF')
    for name, pin in first['code'].items():
        need(file_sha(REPO/name) == pin, 'CHECKED_DEVICE_CPU_CODE')
    physical(root/CPU[0], first['files']); physical(root/CPU[0], cold['files'])
    return first


def sources(root):
    cpu = cpu_evidence(root)
    report, bundle, target, items, pins = original.sources(root, 'cpu')
    need(report['bundle_state'] == cpu['source_state'], 'CHECKED_DEVICE_SOURCE_STATE')
    pins.update(cpu['code'])
    for module in tuple(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name and Path(name).resolve().is_relative_to(REPO):
            path = Path(name).resolve(); pins[str(path.relative_to(REPO))] = file_sha(path)
    pins.update({name: file_sha(REPO/name) for name in NEW})
    return report, bundle, target, items, pins, cpu


def make(bundle, target, architecture, device, arm):
    need(arm in ('reference', 'candidate'), 'CHECKED_DEVICE_ARM')
    cls = original.base.NativePlacementForecaster if arm == 'reference' else CheckedEnergyForecaster
    p = bundle['policy']
    model = cls(target, target_pin=bundle['target_ref']['pin'], architecture=architecture,
                seed=p['seed'], placement_seed=p['placement_seed'], cache_bytes=p['cache_bytes'],
                output_bytes=p['output_bytes']).to(device)
    return model, original.base.optimizer_for(model, p)


def restore(bundle, target, architecture, device, arm, saved, step):
    model, opt = make(bundle, target, architecture, device, arm)
    model.load_state_dict(saved['model'], strict=True); opt.load_state_dict(saved['optimizer'])
    original.active.validate_optimizer(model, opt, dict(bundle['policy'], device=device), step)
    need(fingerprint((model.state_dict(), opt.state_dict())) ==
         fingerprint((saved['model'], saved['optimizer'])), 'CHECKED_DEVICE_RESTORE')
    return model, opt


def load_report(root, pin, schema):
    report = original.source.pinned(root, pin)
    need(report['schema'] == schema and report['complete'] and report['all_exact']
         and not report['promoted'], 'CHECKED_DEVICE_REPORT_SCOPE')
    for name, value in report['code'].items():
        need(file_sha(REPO/name) == value, 'CHECKED_DEVICE_REPORT_CODE')
    physical(root, report['files'])
    return report


def program_gate(ref, pins):
    need(ref is not None, 'CHECKED_DEVICE_PROGRAM_PROOF_REQUIRED')
    cold = load_report(Path(ref['path']), ref['pin'], 'checked-energy-device-cold-v1')
    need(cold['device'] == 'cpu' and not cold['gpu_qualified'] and cold['code'] == pins
         and cold['replayed_updates'] == 120 and cold['restart_count'] == 6,
         'CHECKED_DEVICE_PROGRAM_PROOF')
    first = load_report(Path(cold['source']), cold['source_pin'], 'checked-energy-device-v1')
    need(first['device'] == 'cpu' and first['code'] == pins and first['executed_updates'] == 30
         and first['source_state'] == cold['source_state'], 'CHECKED_DEVICE_PROGRAM_SOURCE')


@contextmanager
def device_scope(device, output):
    """Check the real owner before the lease, then recheck under the lease."""
    need(device in ('cpu', 'cuda'), 'CHECKED_DEVICE_DEVICE')
    (output/'nvidia-before.txt').write_text(subprocess.check_output(['nvidia-smi'], text=True))
    lease = False
    try:
        if device == 'cuda':
            need(os.environ.get('CUDA_VISIBLE_DEVICES') != '', 'CHECKED_DEVICE_CUDA_MASKED')
            command = ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader']
            before = subprocess.check_output(command, text=True)
            (output/'gpu-residents-before.txt').write_text(before)
            need(not before.strip(), 'CHECKED_DEVICE_GPU_BUSY')
            original.take_lease('29', 'checked-energy-device-qualification'); lease = True
            need(not subprocess.check_output(command, text=True).strip(), 'CHECKED_DEVICE_GPU_BUSY')
            need(torch.cuda.is_available(), 'CHECKED_DEVICE_CUDA_REQUIRED')
        yield
    finally:
        if lease:
            original.release_lease()


def runtime(device):
    row = dict(torch=str(torch.__version__), python=sys.version, cuda_build=torch.version.cuda)
    if device == 'cuda':
        row.update(gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()),
                   driver=subprocess.check_output(['nvidia-smi', '--query-gpu=driver_version',
                                                   '--format=csv,noheader'], text=True).strip())
    return row


def score_checks(probe, device):
    """Exercise candidate energy validation itself on the requested device."""
    s, t, variance = probe
    samples = [{n:x.to(device) for n,x in row.items()} for row in s]
    targets = [{n:x.to(device) for n,x in row.items()} for row in t]
    scores = []; negative = {}
    for empirical in (False, True):
        pair = []
        for fn in (original.base.energy_loss, energy_loss):
            values = deepcopy(samples)
            for row in values:
                for x in row.values(): x.requires_grad_(True)
            out = fn(values, targets, variance, empirical=empirical); out['loss'].backward()
            pair.append(cpu(dict(output=out, gradients=[{n:x.grad for n,x in row.items()} for row in values])))
        exact(*pair); scores.append(dict(empirical=empirical, reference=pair[0], candidate=pair[1]))
    def reject(name, *args, **kwargs):
        codes = []
        for fn in (original.base.energy_loss, energy_loss):
            try: fn(*args, **kwargs)
            except ValueError as exc: codes.append(str(exc))
            else: raise AssertionError('CHECKED_DEVICE_SCORE_NEGATIVE_ACCEPTED:'+name)
        need(codes[0] == codes[1], 'CHECKED_DEVICE_SCORE_REFUSAL_DIFFERENT')
        negative[name] = codes[0]
    reject('empty', [], [], variance)
    reject('memory', samples, targets, variance, working_bytes=1)
    reject('variance', samples, targets, {n:float('nan') for n in variance})
    reject('missing_slot', [{n:x for n,x in samples[0].items() if n != next(iter(variance))}], targets[:1], variance)
    reject('shape', samples, targets[:-1], variance)
    for side, rows in (('samples', samples), ('targets', targets)):
        for row_number, row in enumerate(rows):
            for name, x in row.items():
                index = (0,)*x.ndim; old = x[index].clone(); x[index] = float('nan')
                try: reject(f'nonfinite/{side}/{row_number}/{name}', samples, targets, variance)
                finally: x[index] = old
    return scores, negative


def final_state(target, frozen, pins, device):
    need(fingerprint(target.state_dict()) == frozen, 'CHECKED_DEVICE_TARGET_CHANGED')
    need(all(file_sha(REPO/n) == pin for n, pin in pins.items()), 'CHECKED_DEVICE_CODE_CHANGED')
    need(device != 'cpu' or not torch.cuda.is_initialized(), 'CHECKED_DEVICE_UNEXPECTED_GPU')


def finish(output, began, cpu0, phases, tick, result):
    result['files'] = {str(p.relative_to(output)): file_sha(p) for p in output.rglob('*') if p.is_file()}
    phases['final_readback'] = time.perf_counter()-tick
    seconds = time.perf_counter()-began
    need(.9 <= sum(phases.values())/seconds <= 1.000001, 'CHECKED_DEVICE_PHASE_COVERAGE')
    result.update(phases=phases, seconds=seconds, cpu_seconds=time.process_time()-cpu0,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                  peak_gpu_bytes=torch.cuda.max_memory_allocated() if result['device'] == 'cuda' else 0,
                  promoted=False, acceptance='author-checked only')
    write_committed(output/'report.json', result)
    print(json.dumps(dict(pin=file_sha(output/'report.json'), seconds=seconds,
                          device=result['device'], gpu_qualified=result['gpu_qualified'])), flush=True)


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    device = 'cpu' if a.cpu_proof else 'cuda'; original.configure(device)
    report, bundle, target, items, pins, cpu_report = sources(a.root)
    program = None if a.program_proof is None else dict(path=str(a.program_proof), pin=a.program_proof_pin)
    if device == 'cuda': program_gate(program, pins)
    with device_scope(device, a.output):
        target = target.to(device); policy = dict(bundle['policy'], device=device)
        frozen = fingerprint(target.state_dict()); phases = dict(authentication=time.perf_counter()-tick)
        tick = time.perf_counter()
        for name, pin in pins.items():
            path = a.output/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes((REPO/name).read_bytes()); need(file_sha(path) == pin, 'CHECKED_DEVICE_SOURCE_COPY')
        phases['source_capture'] = time.perf_counter()-tick; tick = time.perf_counter()
        files = {}; timings = []; cases = {}; held = next(i for i in bundle['items'] if i['side'] == 'query')
        for architecture in original.base.ARCHITECTURES:
            models = {arm: make(bundle, target, architecture, device, arm) for arm in ('reference', 'candidate')}
            initial = [fingerprint((m.state_dict(), o.state_dict())) for m, o in models.values()]
            need(initial[0] == initial[1], 'CHECKED_DEVICE_INITIAL')
            states = []
            for step, item in enumerate(items):
                outputs = {}
                for arm in (('reference', 'candidate') if step % 2 == 0 else ('candidate', 'reference')):
                    model, opt = models[arm]; original.sync(device); start = time.perf_counter()
                    record, gradients, noise = original.active.update(model, opt, item, step, policy, target=target)
                    original.sync(device); timings.append(dict(architecture=architecture, arm=arm, step=step+1,
                                                               seconds=time.perf_counter()-start))
                    value = original.payload(model, opt, record, gradients, noise)
                    name = f'{architecture}-{arm}-{step+1}.pt'
                    files[name] = original.source.runtime.persist(a.output/name, value); outputs[arm] = value
                    if device == 'cpu':
                        need(record == bundle['cpu_reference'][architecture]['updates'][step]['record'],
                             'CHECKED_DEVICE_PRIOR_CPU')
                exact(outputs['reference'], outputs['candidate'])
                name = f'{architecture}-candidate-{step+1}.pt'
                saved = original.checked(a.output, name, files[name])
                models['candidate'] = restore(bundle, target, architecture, device, 'candidate', saved, step+1)
                states.append(files[name]['state'])
            model, opt = models['candidate']
            cases[architecture] = dict(initial=initial[0], states=states,
                controls=original.controls(model, opt, items[-1], held, target, len(items), policy))
            print(json.dumps(dict(architecture=architecture, updates=10, restarts=5, exact=True)), flush=True)
            del models, model, opt, outputs, value, saved; gc.collect()
        phases['updates_persistence_controls'] = time.perf_counter()-tick; tick = time.perf_counter()
        probe = original.checked(a.root/CPU[0], 'probe.pt', cpu_report['files']['probe.pt'])
        scores, negatives = score_checks(probe, device)
        files['scores.pt'] = original.source.runtime.persist(a.output/'scores.pt', scores)
        phases['device_scores_controls'] = time.perf_counter()-tick; tick = time.perf_counter()
        final_state(target, frozen, pins, device)
        result = dict(schema='checked-energy-device-v1', complete=True, pid=os.getpid(), device=device,
            code=pins, source_state=report['bundle_state'], cpu_evidence=dict(producer=CPU, cold=COLD),
            program_proof=program, policy=policy, runtime=runtime(device), checkpoints=files, cases=cases,
            timings=timings, score_controls=negatives, documents=5, targets=66, architectures=3, paired_updates=15, executed_updates=30,
            restart_count=15, all_exact=True, cuda_producer_exact=device == 'cuda', gpu_qualified=False)
        finish(a.output, began, cpu0, phases, tick, result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root', 'output'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--cpu-proof', action='store_true')
    p.add_argument('--program-proof', type=Path); p.add_argument('--program-proof-pin')
    a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists():
            write_committed(a.output/'failure.json', dict(error=type(exc).__name__, detail=str(exc),
                            cuda_initialized=torch.cuda.is_initialized(), pid=os.getpid()))
        raise
