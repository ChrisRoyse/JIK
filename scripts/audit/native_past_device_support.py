"""Device-safe proof bindings for the already CPU-proven past-mask update."""
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import sys

import torch

from audit import checked_energy_device_qualification as device
from model import native_past_training as candidate
from model import native_placement_batched_checks as reference
from model.native_device_transport import EfficientNativePrefixStream
from model.native_past_stream import PastNativePrefixStream
from model.native_population_training import cpu, fingerprint
from model.loop_training_checkpoint import tensor_fingerprint
from senses.contract import digest
from text.constellation_corpus import file_sha, need

REPO = device.REPO
CPU = ('native-past-cpu-v2-20261025', '5f8c212ebf937a1dd2bb30357d1ed600c4cca95269d2259d0d1518f5140e8fb3')
COLD = ('native-past-cold-v1-20261025', '6f6b7a6b074a325ea236895a3923a3d493085e00e7ccfbdadaec8e0dd06e4c6c')
NEW = ('audit/native_past_device_support.py', 'audit/native_past_device_qualification.py',
       'audit/native_past_device_readback.py')
UPDATES = dict(reference=reference.update, candidate=candidate.update)


def prior(root):
    first = device.original.source.pinned(root/CPU[0], CPU[1])
    cold = device.original.source.pinned(root/COLD[0], COLD[1])
    need(first['schema'] == 'native-past-qualification-v1' and first['complete'] and first['all_exact']
         and first['device'] == 'cpu' and not first['gpu_qualified'] and not first['promoted']
         and first['scope'] == dict(documents=5, targets=66, architectures=3, paired_updates=15,
                                   executed_updates=30, restarts=15), 'PAST_DEVICE_CPU_PROOF')
    need(cold['schema'] == 'native-past-readback-v1' and cold['complete'] and cold['all_exact']
         and cold['device'] == 'cpu' and not cold['gpu_qualified'] and not cold['promoted']
         and cold['source_pin'] == CPU[1] and cold['source_state'] == first['source_state']
         and cold['code'] == first['code'] and cold['paired_states'] == 15
         and cold['replayed_updates'] == 30 and cold['records'] == first['cases'], 'PAST_DEVICE_CPU_COLD')
    for name, pin in first['code'].items(): need(file_sha(REPO/name) == pin, 'PAST_DEVICE_PRIOR_CODE')
    device.physical(root/CPU[0], first['files'])
    return first


def sources(root):
    previous = prior(root)
    report, bundle, target, items, pins = device.original.sources(root, 'cpu')
    need(report['bundle_state'] == previous['source_state'], 'PAST_DEVICE_SOURCE')
    pins.update(previous['code'])
    for module in tuple(sys.modules.values()):
        name = getattr(module, '__file__', None)
        if name and Path(name).resolve().is_relative_to(REPO):
            path = Path(name).resolve(); pins[str(path.relative_to(REPO))] = file_sha(path)
    pins.update({name:file_sha(REPO/name) for name in NEW})
    need(not torch.cuda.is_initialized(), 'PAST_DEVICE_EARLY_CUDA')
    return report, bundle, target, items, pins, previous


def make(bundle, target, architecture, runtime, saved=None, step=0):
    # Both arms keep the currently running checked-energy model, seeds and Adam.
    if saved is None: return device.make(bundle, target, architecture, runtime, 'candidate')
    return device.restore(bundle, target, architecture, runtime, 'candidate', saved, step)


def load(root, pin, schema):
    return device.load_report(root, pin, schema)


def program_gate(ref, pins):
    need(ref is not None, 'PAST_DEVICE_PROGRAM_REQUIRED')
    cold = load(Path(ref['path']), ref['pin'], 'native-past-device-cold-v1')
    need(cold['device'] == 'cpu' and not cold['gpu_qualified'] and cold['code'] == pins
         and cold['replayed_updates'] == 12 and cold['restart_count'] == 3, 'PAST_DEVICE_PROGRAM_COLD')
    first = load(Path(cold['source']), cold['source_pin'], 'native-past-device-v1')
    need(first['device'] == 'cpu' and first['code'] == pins and first['executed_updates'] == 12
         and first['documents'] == 2 and first['candidate_restarts'] == 6
         and first['source_state'] == cold['source_state'] and first['prior_cpu_pin'] == CPU[1],
         'PAST_DEVICE_PROGRAM_SOURCE')


def reject(call):
    try: call()
    except (ValueError, RuntimeError) as exc: return str(exc)
    raise AssertionError('PAST_DEVICE_NEGATIVE_ACCEPTED')


def controls(fn, model, optimizer, item, held, target, step, policy):
    before = fingerprint((model.state_dict(), optimizer.state_dict()))
    invoke = lambda row=item, opt=optimizer, cursor=step, config=policy: fn(
        model, opt, row, cursor, config, target=target)
    result = dict(nontrain=reject(lambda:invoke(row=held)),
        native_pin=reject(lambda:invoke(row=dict(item, native_pin='0'*64))),
        label_pin=reject(lambda:invoke(row=dict(item, label_pin='0'*64))),
        cursor=reject(lambda:invoke(cursor=step+1)),
        memory=reject(lambda:invoke(config=dict(policy, working_bytes=1))),
        weights_only=reject(lambda:invoke(opt=device.original.base.optimizer_for(model, policy))))
    parameter = next(model.parameters()); state = optimizer.state.pop(parameter)
    try: result['missing_moment'] = reject(invoke)
    finally: optimizer.state[parameter] = state
    old = state['exp_avg'].clone(); state['exp_avg'].reshape(-1)[0] = float('nan')
    try: result['nonfinite_moment'] = reject(invoke)
    finally: state['exp_avg'].copy_(old)
    optimizer.zero_grad(set_to_none=True)
    need(fingerprint((model.state_dict(), optimizer.state_dict())) == before, 'PAST_DEVICE_CONTROL_MUTATION')
    return result


def cache_proof(bundle, target, item, runtime):
    """Original cache formats, attached/detached gradients and device-native refusals."""
    values = {}; negatives = {}; frames = item['frames'][:3]
    need(len(item['frames']) >= 4, 'PAST_DEVICE_FOUR_REAL_FRAMES')
    for detached in (False, True):
        for arm, cls in (('reference', EfficientNativePrefixStream), ('candidate', PastNativePrefixStream)):
            model, _ = make(bundle, target, 'shared', runtime); p = model.predictor
            stream = cls(p.encoder, p.projectors, cache_bytes=p.cache_bytes)
            hidden, state = stream.step(frames[:1], context='real-prefix', offset=0, detach_history=detached)
            outputs = [hidden]
            for index in (1, 2):
                hidden, state = stream.step(frames[index:index+1], context='real-prefix', offset=index,
                                            state=state, detach_history=detached)
                outputs.append(hidden)
            torch.stack([x.square().sum() for x in outputs]).sum().backward()
            values[(arm, detached)] = dict(outputs=cpu(outputs), gradients=cpu({n:x.grad for n,x in p.named_parameters()}))
            if not detached: continue
            payload = stream.export(state)
            restored = cls(p.encoder, p.projectors, cache_bytes=p.cache_bytes)
            cache = restored.restore(payload, context='real-prefix')
            result, _ = restored.step(item['frames'][3:4], context='real-prefix', offset=3,
                                      state=cache, detach_history=True)
            values[(arm, detached)]['restored'] = cpu(result)
            args = dict(context='real-prefix', offset=3, state=state, detach_history=True)
            negatives[arm] = dict(offset=reject(lambda:stream.step(frames[:1], **dict(args, offset=4))),
                context=reject(lambda:stream.step(frames[:1], **dict(args, context='wrong'))))
            tiny = cls(p.encoder, p.projectors, cache_bytes=1)
            negatives[arm]['memory'] = reject(lambda:tiny.step(frames[:1], context='tiny', offset=0, detach_history=True))
            corrupted = deepcopy(payload); corrupted['layers'][0][0]['atoms'][-1] = 999
            corrupted['payload_pin'] = digest(tensor_fingerprint({k:v for k,v in corrupted.items() if k != 'payload_pin'}))
            negatives[arm]['past_order'] = reject(lambda:restored.restore(corrupted, context='real-prefix'))
            if arm == 'candidate':
                negatives['unissued'] = reject(lambda:stream.step(frames[:1], **dict(args, state=replace(state))))
            with torch.no_grad(): state.layers[0][0].atoms[0].add_(1)
            negatives[arm]['mutated_cache'] = reject(lambda:stream.step(frames[:1], **args))
            with torch.no_grad(): next(p.parameters()).add_(1)
            negatives[arm]['stale_weights'] = reject(lambda:stream.step(frames[:1], **args))
    for detached in (False, True): device.exact(values[('reference', detached)], values[('candidate', detached)])
    device.exact(negatives['reference'], negatives['candidate'])
    need(negatives['unissued'] == 'MNLM_CODATA_PREFIX_STREAM_UNISSUED_CACHE', 'PAST_DEVICE_CACHE_REFUSAL')
    return dict(values={f'{a}-{d}':v for (a,d),v in values.items()}, negative_controls=negatives)
