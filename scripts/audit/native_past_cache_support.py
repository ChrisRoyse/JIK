"""Versioned repair of cache-probe input transport; learned arithmetic is unchanged."""
from pathlib import Path

import torch

from audit import native_past_device_support as legacy
from model.native_device_transport import transfer
from model.native_population_training import cpu, fingerprint
from text.constellation_corpus import file_sha, need

REPO = legacy.REPO
device = legacy.device
UPDATES = legacy.UPDATES
make, load, reject, controls = legacy.make, legacy.load, legacy.reject, legacy.controls
CPU = legacy.CPU
COLD = legacy.COLD
NEW = ('audit/native_past_cache_support.py', 'audit/native_past_cache_qualification.py',
       'audit/native_past_cache_readback.py', 'audit/native_past_device_v2_qualification.py',
       'audit/native_past_device_v2_readback.py')
PROGRAM = ('native-past-device-cold-v1-20261025',
           '352e3d690cfcd6dbc45dd37bcc8fff24846a280084ffc3a306164202734d4b53')


def source_transforms():
    result = {}
    for name in ('qualification', 'readback'):
        old = REPO/'audit'/f'native_past_device_{name}.py'
        new = REPO/'audit'/f'native_past_device_v2_{name}.py'
        expected = old.read_text().replace('from audit import native_past_device_support as proof',
                                          'from audit import native_past_cache_support as proof')
        expected = expected.replace('native-past-device-v1', 'native-past-device-v2')
        expected = expected.replace('native-past-device-cold-v1', 'native-past-device-cold-v2')
        if name == 'qualification':
            expected = expected.replace('helper.exact(cache, original.checked(a.root/proof.CPU[0]',
                                        'helper.exact(legacy_cache(cache), original.checked(a.root/proof.CPU[0]')
            expected = expected.replace('from claims.process_conditions import write_committed',
                'from audit.native_past_cache_support import legacy_cache\nfrom claims.process_conditions import write_committed')
        need(expected == new.read_text(), 'PAST_CACHE_DRIVER_TRANSFORM')
        result[name] = dict(original=file_sha(old), versioned=file_sha(new))
    return result


def sources(root):
    source, bundle, target, items, pins, previous = legacy.sources(root)
    pins.update({name:file_sha(REPO/name) for name in NEW})
    source_transforms()
    return source, bundle, target, items, pins, previous


def original_program(root, pins):
    ref = dict(path=str(root/PROGRAM[0]), pin=PROGRAM[1])
    cold = load(Path(ref['path']), ref['pin'], 'native-past-device-cold-v1')
    need(all(pins.get(n) == h for n,h in cold['code'].items()), 'PAST_CACHE_PRIOR_CODE')
    legacy.program_gate(ref, cold['code'])
    first = load(Path(cold['source']), cold['source_pin'], 'native-past-device-v1')
    device.physical(Path(ref['path']), cold['files'])
    device.physical(Path(cold['source']), first['files'])
    return dict(cold=ref, first=dict(path=cold['source'], pin=cold['source_pin']))


def census(item):
    frames = item['frames'][:4]
    need(len(frames) == 4, 'PAST_CACHE_FOUR_REAL_FRAMES')
    return dict(frames=4, document=item['document'], native=fingerprint(frames),
        windows={n:[len(f[n]) for f in frames] for n in frames[0]},
        elements=sum(v.numel() for f in frames for v in f.values()),
        bytes=sum(v.numel()*v.element_size() for f in frames for v in f.values()))


def legacy_cache(cache):
    return {k:v for k,v in cache.items() if k != 'transport'}


def cache_proof(bundle, target, item, runtime):
    """Transfer four native frames once, including the restored fourth frame."""
    before = census(item)
    frames = item['frames'][:4]
    need(runtime in ('cpu', 'cuda') and all(v.device.type == 'cpu' for f in frames for v in f.values()),
         'PAST_CACHE_INPUT_DEVICE')
    moved = transfer(frames, runtime)
    comparison = device.exact(cpu(frames), cpu(list(moved) if isinstance(frames, list) else moved))
    need(all(v.device.type == runtime for f in moved for v in f.values()), 'PAST_CACHE_TRANSPORT_DEVICE')
    # This view is solely the cache experiment; no training update consumes its labels or native pin.
    result = legacy.cache_proof(bundle, target, dict(item, frames=moved), runtime)
    failures = {}
    for arm, cls in (('reference', legacy.EfficientNativePrefixStream), ('candidate', legacy.PastNativePrefixStream)):
        model, _ = make(bundle, target, 'shared', runtime); p = model.predictor
        stream = cls(p.encoder, p.projectors, cache_bytes=p.cache_bytes)
        frozen = fingerprint(model.state_dict())
        wrong_dtype = ({n:v.to(torch.float64) for n,v in moved[0].items()},)
        row = dict(dtype=reject(lambda:stream.pack(wrong_dtype, 0)))
        need(row['dtype'] == 'MNLM_CODATA_PREFIX_STREAM_NATIVE', 'PAST_CACHE_DTYPE_CONTROL')
        if runtime == 'cuda':
            row['wrong_device'] = reject(lambda:stream.pack(frames[:1], 0))
            need(row['wrong_device'] == 'MNLM_CODATA_PREFIX_STREAM_NATIVE', 'PAST_CACHE_DEVICE_CONTROL')
        else:
            row['wrong_device'] = 'UNMEASURED_REQUIRES_CUDA'
        need(fingerprint(model.state_dict()) == frozen, 'PAST_CACHE_CONTROL_MUTATION')
        failures[arm] = row
    device.exact(failures['reference'], failures['candidate'])
    need(census(item) == before, 'PAST_CACHE_SOURCE_MUTATION')
    result['transport'] = dict(source=before, device=runtime, comparison=comparison,
                               source_unchanged=True, controls=failures)
    return result


def program_gate(ref, pins):
    need(ref is not None, 'PAST_CACHE_PROGRAM_REQUIRED')
    cold = load(Path(ref['path']), ref['pin'], 'native-past-cache-cold-v1')
    first = load(Path(cold['source']), cold['source_pin'], 'native-past-cache-v1')
    need(cold['device'] == first['device'] == 'cpu' and not cold['gpu_qualified']
         and not first['gpu_qualified'] and cold['code'] == first['code'] == pins
         and cold['all_exact'] and first['all_exact'] and cold['cache_cpu_qualified']
         and cold['source_state'] == first['source_state']
         and cold['source_transforms'] == first['source_transforms'] == source_transforms()
         and cold['input'] == first['input'] and first['input']['frames'] == 4,
         'PAST_CACHE_PROGRAM_PROOF')
    previous = original_program(Path(first['root']), pins)
    need(previous == first['original_program'] == cold['original_program'], 'PAST_CACHE_PROGRAM_PRIOR')
    device.physical(Path(cold['source']), first['files'])
    device.physical(Path(ref['path']), cold['files'])
