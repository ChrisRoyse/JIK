"""Complete real-document CPU updates for past-mask elimination; never promotion."""
import argparse
from copy import deepcopy
from dataclasses import replace
import gc
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import checked_energy_qualification as existing
from audit.checked_energy_readback import same
from claims.process_conditions import write_committed
from model import native_past_training as candidate
from model import native_placement_batched_checks as reference
from model.native_device_transport import EfficientNativePrefixStream
from model.native_past_stream import PastNativePrefixStream
from model.native_population_training import cpu, fingerprint
from senses.contract import digest
from model.loop_training_checkpoint import tensor_fingerprint
from text.constellation_corpus import file_sha, need

REPO = Path(__file__).resolve().parents[1]


def make(bundle, target, architecture, saved=None, step=0):
    model, optimizer = existing.make(bundle, target, architecture, 'candidate')
    if saved is not None:
        model.load_state_dict(saved['model'], strict=True)
        optimizer.load_state_dict(saved['optimizer'])
        reference.validate_optimizer(model, optimizer, bundle['policy'], step)
        same(cpu((model.state_dict(), optimizer.state_dict())), (saved['model'], saved['optimizer']))
    return model, optimizer


def refuse(fn):
    try: fn()
    except (ValueError, RuntimeError) as error: return str(error)
    raise AssertionError('PAST_NEGATIVE_ACCEPTED')


def cache_proof(bundle, target, item):
    values = {}; negatives = {}; frames = item['frames'][:3]
    need(len(frames) == 3, 'PAST_PROOF_FRAMES')
    for detached in (False, True):
        for arm, cls in (('reference', EfficientNativePrefixStream), ('candidate', PastNativePrefixStream)):
            model, _ = make(bundle, target, 'shared'); p = model.predictor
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
            # A fourth real frame is selected only when present; never fabricated.
            need(len(item['frames']) >= 4, 'PAST_PROOF_FOURTH_FRAME')
            result, _ = restored.step(item['frames'][3:4], context='real-prefix', offset=3,
                                      state=cache, detach_history=True)
            values[(arm, detached)]['restored'] = cpu(result)
            args = dict(context='real-prefix', offset=3, state=state, detach_history=True)
            negatives[arm] = dict(
                offset=refuse(lambda:stream.step(frames[:1], **dict(args, offset=4))),
                context=refuse(lambda:stream.step(frames[:1], **dict(args, context='wrong'))))
            tiny = cls(p.encoder, p.projectors, cache_bytes=1)
            negatives[arm]['memory'] = refuse(lambda:tiny.step(frames[:1], context='tiny', offset=0, detach_history=True))
            corrupted = deepcopy(payload)
            corrupted['layers'][0][0]['atoms'][-1] = 999
            corrupted['payload_pin'] = digest(tensor_fingerprint({k:v for k,v in corrupted.items() if k != 'payload_pin'}))
            negatives[arm]['past_order'] = refuse(lambda:restored.restore(corrupted, context='real-prefix'))
            if arm == 'candidate':
                negatives['unissued'] = refuse(lambda:stream.step(frames[:1], **dict(args, state=replace(state))))
            with torch.no_grad(): state.layers[0][0].atoms[0].add_(1)
            negatives[arm]['mutated_cache'] = refuse(lambda:stream.step(frames[:1], **args))
            with torch.no_grad(): next(p.parameters()).add_(1)
            negatives[arm]['stale_weights'] = refuse(lambda:stream.step(frames[:1], **args))
    for detached in (False, True): same(values[('reference', detached)], values[('candidate', detached)])
    same(negatives['reference'], negatives['candidate'])
    need(negatives['unissued'] == 'MNLM_CODATA_PREFIX_STREAM_UNISSUED_CACHE', 'PAST_PROVENANCE_REFUSAL')
    return dict(values={f'{a}-{d}':v for (a,d),v in values.items()}, negative_controls=negatives)


def run(a):
    began = tick = time.perf_counter(); a.output.mkdir(exist_ok=False)
    existing.original.configure('cpu')
    source, bundle, target, items = existing.cohort.sources(a.root)
    policy = dict(bundle['policy'], device='cpu'); frozen = fingerprint(target.state_dict())
    pins = existing.cohort.code()
    pins['audit/native_past_readback.py'] = file_sha(REPO/'audit/native_past_readback.py')
    files = {}; cases = {}; timings = []; operations = []
    for name, pin in pins.items():
        path = a.output/'source'/name; path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((REPO/name).read_bytes()); need(file_sha(path) == pin, 'PAST_SOURCE_COPY')
    phases = dict(authentication_and_source=time.perf_counter()-tick); tick = time.perf_counter()
    for architecture in existing.base.ARCHITECTURES:
        models = {arm:make(bundle, target, architecture) for arm in ('reference', 'candidate')}
        states = []
        for step, item in enumerate(items):
            outputs = {}
            for arm in (('reference','candidate') if step%2 == 0 else ('candidate','reference')):
                model, opt = models[arm]; fn = reference.update if arm == 'reference' else candidate.update
                start = time.perf_counter()
                if step == 0:
                    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
                        record, gradients, noise = fn(model, opt, item, step, policy, target=target)
                    operations.append(dict(architecture=architecture, arm=arm,
                        counts={e.key:e.count for e in prof.key_averages() if e.key in
                                ('aten::masked_fill', 'aten::masked_fill_', 'aten::gt', 'aten::view_as')}))
                else: record, gradients, noise = fn(model, opt, item, step, policy, target=target)
                timings.append(dict(architecture=architecture, arm=arm, step=step+1,
                                    profiled=step == 0, seconds=time.perf_counter()-start))
                value = existing.original.payload(model, opt, record, gradients, noise)
                name = f'{architecture}-{arm}-{step+1}.pt'
                files[name] = existing.cohort.save(a.output/name, value); outputs[arm] = value
                need(record == bundle['cpu_reference'][architecture]['updates'][step]['record'], 'PAST_PRIOR_CPU')
            same(outputs['reference'], outputs['candidate'])
            saved = existing.original.checked(a.output, f'{architecture}-candidate-{step+1}.pt',
                                               files[f'{architecture}-candidate-{step+1}.pt'])
            models['candidate'] = make(bundle, target, architecture, saved, step+1)
            states.append(fingerprint(outputs['candidate']))
        cases[architecture] = states
        write_committed(a.output/f'partial-{architecture}.json', dict(states=states,
            timings=[r for r in timings if r['architecture'] == architecture],
            operations=[r for r in operations if r['architecture'] == architecture]))
        print(json.dumps(dict(architecture=architecture, exact_pairs=5)), flush=True)
        del models, outputs, value, saved, model, opt; gc.collect()
    phases['updates_and_persistence'] = time.perf_counter()-tick; tick = time.perf_counter()
    proof = cache_proof(bundle, target, items[0]); files['cache.pt'] = existing.cohort.save(a.output/'cache.pt', proof)
    phases['cache_boundaries'] = time.perf_counter()-tick; tick = time.perf_counter()
    need(fingerprint(target.state_dict()) == frozen and not torch.cuda.is_initialized(), 'PAST_FINAL_STATE')
    need(all(file_sha(REPO/n) == pin for n,pin in pins.items()), 'PAST_CODE_CHANGED')
    phases['final_readback'] = time.perf_counter()-tick; elapsed = time.perf_counter()-began
    need(.9 <= sum(phases.values())/elapsed <= 1.000001, 'PAST_PHASE_ACCOUNTING')
    report = dict(schema='native-past-qualification-v1', complete=True, device='cpu', code=pins,
        source=existing.cohort.source.SOURCE, source_state=source['bundle_state'], policy=policy,
        files=files, cases=cases, timings=timings, operations=operations, phases=phases, seconds=elapsed,
        scope=dict(documents=5, targets=66, architectures=3, paired_updates=15, executed_updates=30, restarts=15),
        cache_controls=proof['negative_controls'], all_exact=True, gpu_qualified=False, promoted=False,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024, acceptance='author-checked only')
    write_committed(a.output/'report.json', report)
    print(json.dumps(dict(pin=file_sha(a.output/'report.json'), seconds=elapsed, operations=operations)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True); parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try: run(args)
    except BaseException as error:
        if args.output.exists(): write_committed(args.output/'failure.json', dict(error=type(error).__name__, detail=str(error)))
        raise
