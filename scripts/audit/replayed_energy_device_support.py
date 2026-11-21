"""Device-safe evidence bindings and real-input tests for typed energy replay."""
from copy import deepcopy
import gc
from pathlib import Path
import sys

import torch

from audit import checked_energy_device_qualification as helper
from model import replayed_energy_score as replay
from model.native_population_training import cpu, fingerprint
from text.constellation_corpus import file_sha, need

REPO = helper.REPO
CPU = ('replayed-energy-cpu-v2-20261025', '1f9f5ee086a30abfcc2a8f30d8cdf8b05df719921f670c2ee0da240df1f3f9f2')
COLD = ('replayed-energy-cold-v2-20261025', '274b87dffc056ca886c18523e680e5db14d4d3c63a4c70a8ec5d86754374012d')
NEW = ('audit/replayed_energy_device_support.py', 'audit/replayed_energy_device_qualification.py',
       'audit/replayed_energy_device_readback.py')


def load(root, pin, schema):
    row = helper.original.source.pinned(root, pin)
    need(row['schema'] == schema and row['complete'] and row['all_exact'] and not row['promoted'], 'REPLAY_DEVICE_REPORT')
    for n,p in row['code'].items(): need(file_sha(REPO/n) == p, 'REPLAY_DEVICE_SOURCE_PIN')
    helper.physical(root, row.get('files', {}))
    return row


def sources(root):
    prior = load(root/CPU[0], CPU[1], 'replayed-energy-cpu-v1')
    cold = load(root/COLD[0], COLD[1], 'replayed-energy-cold-v1')
    need(prior['device'] == cold['device'] == 'cpu' and cold['source_pin'] == CPU[1]
         and prior['code'] == cold['code'] and prior['states'] == cold['states']
         and prior['scope'] == dict(documents=5, targets=66, architectures=3, executed_updates=30, restarts=15)
         and cold['replayed_updates'] == 15 and cold['paired_states'] == 15
         and not any(r[k] for r in (prior,cold) for k in ('cuda_graph_created','gpu_qualified')), 'REPLAY_DEVICE_PRIOR')
    report,bundle,target,items,pins,_ = helper.sources(root)
    need(report['bundle_state'] == prior['source_state'] == cold['source_state'], 'REPLAY_DEVICE_SOURCE')
    pins.update(prior['code'])
    for module in tuple(sys.modules.values()):
        name = getattr(module,'__file__',None)
        if name and Path(name).resolve().is_relative_to(REPO):
            path=Path(name).resolve();pins[str(path.relative_to(REPO))]=file_sha(path)
    pins.update({n:file_sha(REPO/n) for n in NEW})
    need(not torch.cuda.is_initialized(), 'REPLAY_DEVICE_EARLY_CUDA')
    probe=helper.original.checked(root/CPU[0],'shared-direct.pt',prior['files']['shared-direct.pt'])['inputs']
    return report,bundle,target,items,pins,prior,probe


def program_gate(ref, pins):
    need(ref is not None, 'REPLAY_DEVICE_PROGRAM_REQUIRED')
    cold=load(Path(ref['path']),ref['pin'],'replayed-energy-device-cold-v1')
    first=load(Path(cold['source']),cold['source_pin'],'replayed-energy-device-v1')
    need(cold['device'] == first['device'] == 'cpu' and cold['code'] == first['code'] == pins
         and cold['replayed_updates'] == 12 and cold['restart_count'] == 3
         and first['executed_updates'] == 12 and first['candidate_restarts'] == 6
         and first['documents'] == 2 and first['targets'] == 32
         and not cold['gpu_qualified'] and not first['cuda_producer_exact'], 'REPLAY_DEVICE_PROGRAM_SCOPE')


def make(bundle,target,arch,device,saved=None,step=0):
    if saved is None: return helper.make(bundle,target,arch,device,'candidate')
    return helper.restore(bundle,target,arch,device,'candidate',saved,step)


def scope(device, **kwargs):
    return replay.replayed_energy(backend='cuda' if device == 'cuda' else 'cpu_proof', **kwargs)


def update(arm, owner, *args, **kwargs):
    need(arm in ('reference','candidate') and replay.forecaster.energy_loss is owner, 'REPLAY_DEVICE_ROUTE')
    if arm == 'reference': replay.forecaster.energy_loss = replay.ORIGINAL
    try: return helper.original.active.update(*args, **kwargs)
    finally: replay.forecaster.energy_loss = owner


def memory(device, pools=()):
    if device == 'cpu': return dict(allocated=0,reserved=0,private_active=0,private_reserved=0)
    torch.cuda.synchronize()
    segments=[s for s in torch.cuda.memory_snapshot() if tuple(s['segment_pool_id']) in pools]
    return dict(allocated=torch.cuda.memory_allocated(),reserved=torch.cuda.memory_reserved(),
        private_active=sum(s['active_size'] for s in segments),private_reserved=sum(s['total_size'] for s in segments))


def state(owner, device):
    graphs=sum(e.graph is not None for e in owner.entries.values())
    need(graphs == (len(owner.entries) if device == 'cuda' else 0), 'REPLAY_DEVICE_ACTUAL_CAPTURE')
    pools=tuple(tuple(e.graph.pool()) for e in owner.entries.values() if e.graph is not None)
    return dict(counts=dict(owner.counts),entries=len(owner.entries),graphs=graphs,
                entry_bytes=[e.bytes for e in owner.entries.values()],pools=pools,memory=memory(device,pools))


def pool_ids(owner):
    return {tuple(e.graph.pool()) for e in owner.entries.values() if e.graph is not None}


def release(owner, device, previous):
    owner.close();gc.collect()
    value=memory(device,previous['pools'])
    need(not owner.entries and owner.closed and value['private_active']==0, 'REPLAY_DEVICE_POOL_RETAINED')
    return value


def reject(fn):
    try: fn()
    except (ValueError,RuntimeError) as error:return str(error)
    raise AssertionError('REPLAY_DEVICE_NEGATIVE_ACCEPTED')


def leaves(probe,case,device):
    samples=tuple({n:x.to(device).detach().clone().requires_grad_(True) for n,x in row.items()} for row in probe['samples'])
    targets=tuple({n:x.to(device).detach().clone() for n,x in row.items()} for row in probe['targets'])
    if case == 'noncontiguous':
        samples=tuple({n:x.transpose(0,2).contiguous().transpose(0,2).detach().requires_grad_(True) for n,x in row.items()} for row in samples)
    elif case == 'duplicate_samples':
        samples=tuple({n:x[:1].expand_as(x).clone().detach().requires_grad_(True) for n,x in row.items()} for row in samples)
    elif case == 'zero_distance':
        samples=tuple({n:t[n][None].expand_as(x).clone().requires_grad_(True) for n,x in row.items()} for row,t in zip(samples,targets))
    elif case == 'partial_inputs':
        first=next(iter(probe['variances']))
        for row in samples:
            for n,x in row.items():x.requires_grad_(n==first)
    return samples,targets


def differentiated(fn,probe,case,device):
    s,t=leaves(probe,case,device);names=tuple(probe['variances'])
    values=tuple(x for row in s for x in row.values() if x.requires_grad)
    out=fn(s,t,probe['variances'],empirical=case=='empirical')
    selected=(out['lanes'][case[5:]],) if case.startswith('lane:') else (
        (out['joint'],) if case=='joint' else (replay.outputs(out,names) if case=='all_outputs' else (out['loss'],)))
    gradients=torch.autograd.grad(selected,values,tuple(torch.ones_like(x) for x in selected),allow_unused=True)
    return cpu(dict(output=out,gradients=gradients))


def direct_checks(probe,device):
    cases=('loss','joint','all_outputs','empirical','noncontiguous','duplicate_samples','zero_distance','partial_inputs',
           *('lane:'+n for n in probe['variances']))
    rows=[];negative={};owner=replay.ReplayedEnergy(backend='cuda' if device=='cuda' else 'cpu_proof')
    before=memory(device);seen=set()
    try:
        for case in cases:
            expected=differentiated(replay.ORIGINAL,probe,case,device)
            actual=differentiated(owner,probe,case,device);helper.exact(expected,actual)
            seen.update(pool_ids(owner))
            rows.append(dict(case=case,reference=expected,candidate=actual))
        pending=[]
        for case in ('loss','duplicate_samples','empirical'):
            s,t=leaves(probe,case,device);out=owner(s,t,probe['variances'],empirical=case=='empirical')
            pending.append((case,s,out,cpu(out)))
        overlaps=[]
        for case,s,out,saved in reversed(pending):
            inputs=tuple(x for row in s for x in row.values())
            first=torch.autograd.grad(out['loss'],inputs,retain_graph=True,allow_unused=True)
            second=torch.autograd.grad(out['loss'],inputs,allow_unused=True)
            ref=differentiated(replay.ORIGINAL,probe,case,device)
            helper.exact(cpu(out),saved);helper.exact(cpu(first),ref['gradients']);helper.exact(cpu(second),ref['gradients'])
            overlaps.append(dict(case=case,output=cpu(out),first=cpu(first),second=cpu(second)))
            seen.update(pool_ids(owner))
        evidence=state(owner,device)
    finally: owner.close()
    after=release(owner,device,dict(pools=tuple(seen)))
    # Reserve from measured entry size, within the unchanged 512 MiB maximum.
    # Capture allocator rounding is therefore counted, not guessed from elements.
    allowance=4*max(evidence['entry_bytes'])+4096
    need(allowance<=512<<20,'REPLAY_DEVICE_EVICTION_ALLOWANCE')
    bounded=replay.ReplayedEnergy(backend='cuda' if device=='cuda' else 'cpu_proof',working_bytes=allowance)
    eviction=[];seen=set()
    try:
        for scale in range(1,9):
            s,t=leaves(probe,'loss',device);v={n:x*scale for n,x in probe['variances'].items()}
            out=bounded(s,t,v);gradient=torch.autograd.grad(out['loss'],tuple(x for r in s for x in r.values()))
            expected=replay.ORIGINAL(s,t,v)
            refgrad=torch.autograd.grad(expected['loss'],tuple(x for r in s for x in r.values()))
            helper.exact(cpu(out),cpu(expected));helper.exact(cpu(gradient),cpu(refgrad))
            seen.update(pool_ids(bounded))
            eviction.append(dict(scale=scale,output=cpu(out),gradients=cpu(gradient)))
        bound=state(bounded,device)
        need(bound['counts']['evictions']>0 and bound['counts']['peak_owned_bytes']<=allowance,'REPLAY_DEVICE_EVICTION')
    finally: bounded.close()
    closed=release(bounded,device,dict(pools=tuple(seen)))
    s,t=leaves(probe,'loss',device)
    for label in ('memory','mutation','higher_order','stream'):
        if label=='stream' and device=='cpu':
            negative[label]='UNMEASURED_REQUIRES_CUDA';continue
        with scope(device,working_bytes=2 if label=='memory' else 512<<20) as obj:
            if label=='memory':
                negative[label]=reject(lambda:obj(s,t,probe['variances']));continue
            out=obj(s,t,probe['variances'])
            if label=='mutation':
                with torch.no_grad():next(iter(s[0].values())).add_(1)
                negative[label]=reject(lambda:out['loss'].backward())
                s,t=leaves(probe,'loss',device)
            elif label=='higher_order':
                negative[label]=reject(lambda:torch.autograd.grad(out['loss'],tuple(s[0].values()),create_graph=True))
            else:
                with torch.cuda.stream(torch.cuda.Stream()):
                    negative[label]=reject(lambda:obj(s,t,probe['variances']))
    negative['closed']=reject(lambda:obj(s,t,probe['variances']))
    return dict(rows=rows,overlaps=overlaps,eviction=eviction,controls=negative,
        before=before,active=evidence,after_close=after,bounded=bound,bounded_after_close=closed,
        bounded_allowance=allowance,cuda_capture_executed=device=='cuda')
