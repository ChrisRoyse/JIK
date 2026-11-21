"""Actual CPU buffer-reuse qualification, explicitly not CUDA qualification."""
import argparse
from copy import deepcopy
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

from audit import checked_energy_qualification as old
from audit.checked_energy_readback import same
from audit import transient_energy_probe as direct
from claims.process_conditions import write_committed
from model import replayed_energy_score as candidate
from model.native_population_training import cpu, fingerprint
from text.constellation_corpus import file_sha, need

REPO = Path(__file__).resolve().parents[1]
NEW = ('model/replayed_energy_score.py', 'audit/replayed_energy_qualification.py',
       'audit/replayed_energy_readback.py')


def refuse(fn):
    try: fn()
    except (ValueError, RuntimeError) as error: return dict(type=type(error).__name__, detail=str(error))
    raise AssertionError('REPLAY_PROOF_NEGATIVE_ACCEPTED')


def inspect_bundle(bundle):
    cases = ('loss', 'joint', 'all_outputs', 'empirical', 'noncontiguous',
             'duplicate_samples', 'zero_distance', 'partial_inputs', *('lane:'+n for n in bundle['variances']))
    rows = []
    with candidate.replayed_energy(backend='cpu_proof') as owner:
        for case in cases:
            expected, _ = direct.differentiated(candidate.ORIGINAL, bundle, case)
            actual, _ = direct.differentiated(owner, bundle, case)
            same(actual, expected)
            rows.append(dict(case=case, actual=actual, expected=expected))
        # Several DIFFERENT real-derived forwards remain pending. Later replay
        # must not overwrite earlier outputs, even after entry eviction.
        pending = []
        for case in ('loss', 'duplicate_samples', 'empirical'):
            s, t = direct.leaf_inputs(bundle, case)
            y = owner(s, t, bundle['variances'], empirical=case == 'empirical')
            pending.append((case, s, y, cpu(y)))
        overlap = []
        for case, s, y, saved in reversed(pending):
            leaves = tuple(x for row in s for x in row.values())
            g1 = torch.autograd.grad(y['loss'], leaves, retain_graph=True, allow_unused=True)
            g2 = torch.autograd.grad(y['loss'], leaves, allow_unused=True)
            expected, _ = direct.differentiated(candidate.ORIGINAL, bundle, case)
            same(cpu(y), saved); same(cpu(g1), expected['gradients']); same(cpu(g2), expected['gradients'])
            overlap.append(dict(case=case, output=cpu(y), first=cpu(g1), repeated=cpu(g2)))
        counts = dict(owner.counts)
    need(owner.closed and not owner.entries, 'REPLAY_PROOF_RETAINED_CACHE')
    # Force genuine eviction with real readings and independently recompute
    # each changed scale. Pending outputs must survive removal of their cache.
    s, t = direct.leaf_inputs(bundle, 'loss')
    native_bytes = sum(x.numel()*x.element_size() for rows in (s,t) for row in rows for x in row.values())
    bounded = []; expected_rows = []
    with candidate.replayed_energy(backend='cpu_proof', working_bytes=4*native_bytes+4096) as owner:
        for scale in range(1,9):
            v = {n:x*scale for n,x in bundle['variances'].items()}
            bounded.append(owner(s,t,v));expected_rows.append(cpu(candidate.ORIGINAL(s,t,v)))
        for y, expected in zip(bounded, expected_rows): same(cpu(y),expected)
        need(owner.counts['evictions']>0 and owner.counts['peak_owned_bytes']<=owner.working_bytes,
             'REPLAY_PROOF_BOUNDED_EVICTION')
        evictions=dict(owner.counts)
    negative = {}
    s, t = direct.leaf_inputs(bundle, 'loss')
    v = bundle['variances']
    with candidate.replayed_energy(backend='cpu_proof') as owner:
        y = owner(s, t, v)
        with torch.no_grad(): next(iter(s[0].values())).add_(1)
        negative['mutated_saved_input'] = refuse(lambda:y['loss'].backward())
    s, t = direct.leaf_inputs(bundle, 'loss')
    with candidate.replayed_energy(backend='cpu_proof') as owner:
        y = owner(s, t, v)
        negative['higher_order'] = refuse(lambda:torch.autograd.grad(y['loss'], tuple(s[0].values()), create_graph=True))
    with candidate.replayed_energy(backend='cpu_proof', working_bytes=2) as owner:
        negative['memory'] = refuse(lambda:owner(s, t, v))
        need(owner.poisoned, 'REPLAY_PROOF_NOT_POISONED')
        negative['poisoned'] = refuse(lambda:owner(s, t, v))
    with candidate.replayed_energy(backend='cpu_proof') as owner:
        owner.lock.acquire()
        try: negative['concurrent'] = refuse(lambda:owner(s, t, v))
        finally: owner.lock.release()
    negative['closed'] = refuse(lambda:owner(s, t, v))
    with candidate.replayed_energy(backend='cuda') as owner:
        negative['cpu_is_not_cuda'] = refuse(lambda:owner(s, t, v))
    def nested():
        with candidate.replayed_energy(backend='cpu_proof'):
            with candidate.replayed_energy(backend='cpu_proof'): pass
    def changed():
        with candidate.replayed_energy(backend='cpu_proof'):
            candidate.forecaster.energy_loss = candidate.ORIGINAL
    negative['nested'] = refuse(nested); negative['ownership'] = refuse(changed)
    for label in ('nonfinite', 'target_grad', 'roster', 'variance', 'allowance'):
        s, t = direct.leaf_inputs(bundle, 'loss'); v = dict(bundle['variances']); kw = {}
        name = next(iter(v))
        if label == 'nonfinite':
            with torch.no_grad(): s[0][name].reshape(-1)[-1] = float('nan')
        elif label == 'target_grad': t[0][name].requires_grad_(True)
        elif label == 'roster': del t[0][name]
        elif label == 'variance': v[name] = 0.
        else: kw['working_bytes'] = 1
        expected = refuse(lambda:candidate.ORIGINAL(s, t, v, **kw))
        with candidate.replayed_energy(backend='cpu_proof') as owner:
            actual = refuse(lambda:owner(s, t, v, **kw))
        same(actual, expected); negative[label] = actual
    need(not torch.cuda.is_initialized() and candidate.forecaster.energy_loss is candidate.ORIGINAL
         and not candidate.ACTIVE, 'REPLAY_PROOF_FINAL_DEVICE')
    return dict(cases=rows, overlapping=overlap, counts=counts, negative=negative,
                evictions=evictions, evicted_outputs=[cpu(y) for y in bounded])


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time()
    a.output.mkdir(exist_ok=False); old.original.configure('cpu')
    source, bundle, target, items = old.cohort.sources(a.root)
    pins = old.code(); pins.update({n:file_sha(REPO/n) for n in NEW})
    for n, p in pins.items():
        dst = a.output/'source'/n; dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes((REPO/n).read_bytes()); need(file_sha(dst) == p, 'REPLAY_PROOF_CODE_COPY')
    policy = dict(bundle['policy'], device='cpu'); frozen = fingerprint(target.state_dict())
    phases = dict(authentication_source=time.perf_counter()-tick); tick = time.perf_counter()
    files = {}; states = {}; counts = {}; timings = []
    for arch in old.base.ARCHITECTURES:
        models = {arm:old.make(bundle, target, arch, 'candidate') for arm in ('reference','candidate')}
        states[arch] = []
        with candidate.replayed_energy(backend='cpu_proof') as owner:
            for step, item in enumerate(items):
                pair = {}
                for arm in (('reference','candidate') if step%2 == 0 else ('candidate','reference')):
                    model, opt = models[arm]
                    candidate.forecaster.energy_loss = candidate.ORIGINAL if arm == 'reference' else owner
                    start = time.perf_counter()
                    try: record, gradients, noise = old.active.update(model, opt, item, step, policy, target=target)
                    finally: candidate.forecaster.energy_loss = owner
                    timings.append(dict(architecture=arch, arm=arm, step=step+1, seconds=time.perf_counter()-start))
                    need(record == bundle['cpu_reference'][arch]['updates'][step]['record'], 'REPLAY_PROOF_PRIOR_UPDATE')
                    value = old.original.payload(model, opt, record, gradients, noise)
                    name = f'{arch}-{arm}-{step+1}.pt'; files[name] = old.cohort.save(a.output/name, value)
                    pair[arm] = value
                same(pair['reference'], pair['candidate'])
                models['candidate'] = old.restore(bundle, target, arch, 'candidate', pair['candidate'], step+1)
                states[arch].append(fingerprint(pair['candidate']))
            counts[arch] = dict(owner.counts)
        need(not owner.entries, 'REPLAY_PROOF_UPDATE_CACHE')
        print(json.dumps(dict(architecture=arch, exact_updates=5, counts=counts[arch])), flush=True)
        del models, pair, value, model, opt; gc.collect()
    phases['updates_persistence']=time.perf_counter()-tick; tick=time.perf_counter()
    real = old.original.source.pinned(a.root/direct.REAL[0], direct.REAL[1]); controls = {}
    for arch in old.base.ARCHITECTURES:
        path = a.root/direct.REAL[0]/(arch+'-controls.pt')
        need(file_sha(path) == real['control_files'][path.name], 'REPLAY_PROOF_REAL_INPUT')
        raw = torch.load(path, map_location='cpu', weights_only=True)
        proof = inspect_bundle(raw); name=arch+'-direct.pt'
        files[name] = old.cohort.save(a.output/name, dict(inputs=raw, result=proof))
        controls[arch] = dict(cases=len(proof['cases']), negative=proof['negative'], counts=proof['counts'])
    phases['direct_reuse_controls']=time.perf_counter()-tick; tick=time.perf_counter()
    need(fingerprint(target.state_dict()) == frozen and not torch.cuda.is_initialized(), 'REPLAY_PROOF_FINAL')
    need(all(file_sha(REPO/n) == p for n,p in pins.items()), 'REPLAY_PROOF_SOURCE_CHANGED')
    phases['final_readback']=time.perf_counter()-tick; elapsed=time.perf_counter()-began
    need(.9 <= sum(phases.values())/elapsed <= 1.000001, 'REPLAY_PROOF_PHASES')
    report=dict(schema='replayed-energy-cpu-v1', complete=True, source_state=source['bundle_state'], code=pins,
        files=files, states=states, counts=counts, controls=controls, timings=timings, phases=phases,
        scope=dict(documents=5, targets=66, architectures=3, executed_updates=30, restarts=15),
        seconds=elapsed, cpu_seconds=time.process_time()-cpu0,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        device='cpu', cuda_graph_created=False, gpu_qualified=False, promoted=False, all_exact=True,
        acceptance='author-checked only')
    write_committed(a.output/'report.json', report)
    print(json.dumps(dict(pin=file_sha(a.output/'report.json'), seconds=elapsed, scope=report['scope'])), flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for n in ('root','output'): p.add_argument('--'+n, type=Path, required=True)
    a=p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists(): write_committed(a.output/'failure.json',dict(error=type(exc).__name__,detail=str(exc)))
        raise
