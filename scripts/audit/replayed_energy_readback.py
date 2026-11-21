"""Cold complete-update replay and independent differentiation of saved scores."""
import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import replayed_energy_qualification as producer
from audit.checked_energy_readback import same
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import file_sha, need


def read(source, pin):
    need(file_sha(source/'report.json') == pin, 'REPLAY_COLD_REPORT_PIN')
    r=json.loads((source/'report.json').read_bytes())
    need(r['schema']=='replayed-energy-cpu-v1' and r['complete'] and r['all_exact']
         and r['device']=='cpu' and not any(r[n] for n in ('gpu_qualified','cuda_graph_created','promoted')),
         'REPLAY_COLD_SCOPE')
    for n,p in r['code'].items(): need(file_sha(producer.REPO/n)==p,'REPLAY_COLD_CODE')
    for n,p in r['files'].items(): need(file_sha(source/n)==p['sha256'],'REPLAY_COLD_FILE')
    return r


def run(a):
    began=tick=time.perf_counter(); cpu0=time.process_time(); a.output.mkdir(exist_ok=False)
    producer.old.original.configure('cpu'); r=read(a.source,a.pin)
    s,bundle,target,items=producer.old.cohort.sources(a.root)
    need(s['bundle_state']==r['source_state'],'REPLAY_COLD_SOURCE')
    frozen=fingerprint(target.state_dict()); phases=dict(authentication=time.perf_counter()-tick);tick=time.perf_counter()
    states={}; counts={}; compared=0; controls={}; direct_rows=0
    for arch in producer.old.base.ARCHITECTURES:
        states[arch]=[]
        with producer.candidate.replayed_energy(backend='cpu_proof') as owner:
            for step,item in enumerate(items):
                values={}
                for arm in ('reference','candidate'):
                    name=f'{arch}-{arm}-{step+1}.pt'
                    values[arm]=producer.old.original.checked(a.source,name,r['files'][name])
                same(values['reference'],values['candidate']);compared+=1
                if step==0:model,opt=producer.old.make(bundle,target,arch,'candidate')
                else:
                    name=f'{arch}-candidate-{step}.pt'
                    previous=producer.old.original.checked(a.source,name,r['files'][name])
                    model,opt=producer.old.restore(bundle,target,arch,'candidate',previous,step)
                record,gradients,noise=producer.old.active.update(model,opt,item,step,dict(bundle['policy'],device='cpu'),target=target)
                actual=producer.old.original.payload(model,opt,record,gradients,noise)
                same(actual,values['reference']); states[arch].append(fingerprint(actual))
            counts[arch]=dict(owner.counts)
        need(owner.closed and not owner.entries,'REPLAY_COLD_CLOSED')
        name=arch+'-direct.pt'; saved=producer.old.original.checked(a.source,name,r['files'][name])
        for row in saved['result']['cases']:
            expected,_=producer.direct.differentiated(producer.candidate.ORIGINAL,saved['inputs'],row['case'])
            same(row['actual'],expected); same(row['expected'],expected);direct_rows+=1
        for row in saved['result']['overlapping']:
            expected,_=producer.direct.differentiated(producer.candidate.ORIGINAL,saved['inputs'],row['case'])
            same(row['output'],expected['value']);same(row['first'],expected['gradients']);same(row['repeated'],expected['gradients'])
        samples,targets=producer.direct.leaf_inputs(saved['inputs'],'loss')
        for scale,out in enumerate(saved['result']['evicted_outputs'],1):
            v={n:x*scale for n,x in saved['inputs']['variances'].items()}
            same(out,producer.cpu(producer.candidate.ORIGINAL(samples,targets,v)))
        native_bytes=sum(x.numel()*x.element_size() for rows in (samples,targets) for row in rows for x in row.values())
        need(saved['result']['evictions']['evictions']>0
             and saved['result']['evictions']['peak_owned_bytes']<=4*native_bytes+4096,
             'REPLAY_COLD_EVICTION_BOUND')
        print(json.dumps(dict(architecture=arch,paired_disk_states=5,candidate_replayed=5,exact=True)),flush=True)
    phases['updates_and_original_score_readback']=time.perf_counter()-tick;tick=time.perf_counter()
    same(states,r['states']);same(counts,r['counts'])
    controls['wrong_report_pin']=producer.refuse(lambda:read(a.source,'0'*64))
    original=deepcopy(values['reference']); changed=deepcopy(original)
    tensor=next(iter(changed['gradients'].values()));tensor.reshape(-1)[0]+=1
    controls['changed_gradient']=producer.refuse(lambda:same(original,changed))
    changed=deepcopy(original); next(iter(changed['optimizer']['state'].values()))['exp_avg'].reshape(-1)[0]+=1
    controls['changed_moment']=producer.refuse(lambda:same(original,changed))
    controls['signed_zero']=producer.refuse(lambda:same(torch.tensor([-0.]),torch.tensor([0.])))
    phases['corruption_controls']=time.perf_counter()-tick;tick=time.perf_counter()
    read(a.source,a.pin)
    need(fingerprint(target.state_dict())==frozen and not torch.cuda.is_initialized(),'REPLAY_COLD_FINAL')
    phases['final_physical_readback']=time.perf_counter()-tick;elapsed=time.perf_counter()-began
    need(.9<=sum(phases.values())/elapsed<=1.000001,'REPLAY_COLD_PHASES')
    result=dict(schema='replayed-energy-cold-v1',complete=True,source=str(a.source),source_pin=a.pin,
        source_state=r['source_state'],code=r['code'],paired_states=compared,replayed_updates=15,
        restored_updates=12,direct_original_cases=direct_rows,overlapping_original_cases=9,
        counts=counts,states=states,controls=controls,phases=phases,seconds=elapsed,
        cpu_seconds=time.process_time()-cpu0,peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        device='cpu',cuda_graph_created=False,gpu_qualified=False,promoted=False,all_exact=True,
        acceptance='author-checked only')
    write_committed(a.output/'report.json',result)
    print(json.dumps(dict(pin=file_sha(a.output/'report.json'),seconds=elapsed,paired_states=compared)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','source','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=type(exc).__name__,detail=str(exc)))
        raise
