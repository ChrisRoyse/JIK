"""Cold CUDA state/gradient readback and paired complete-update replay timings."""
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
if '--cpu-proof' in sys.argv:os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import replayed_energy_device_support as proof
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import need


def run(a):
    began=tick=time.perf_counter();cpu0=time.process_time();a.output.mkdir(exist_ok=False)
    device='cpu' if a.cpu_proof else 'cuda';h=proof.helper;h.original.configure(device)
    report=proof.load(a.source,a.pin,'replayed-energy-device-v1')
    need(report['pid']!=os.getpid() and report['device']==device
         and report['cuda_producer_exact']==(device=='cuda'),'REPLAY_DEVICE_COLD_SCOPE')
    source,bundle,target,items,pins,prior,probe=proof.sources(a.root)
    if device=='cpu':items=items[:2]
    need(report['documents']==len(items) and report['targets']==sum(len(i['codes']) for i in items)
         and report['executed_updates']==6*len(items) and report['candidate_restarts']==3*len(items)
         and report['code']==pins and report['source_state']==source['bundle_state'],'REPLAY_DEVICE_COLD_SOURCE')
    if device=='cuda':proof.program_gate(report['program_proof'],pins)
    with h.device_scope(device,a.output):
        target=target.to(device);frozen=fingerprint(target.state_dict());policy=dict(bundle['policy'],device=device)
        need(policy==report['policy'] and h.runtime(device)==report['runtime'],'REPLAY_DEVICE_COLD_RUNTIME')
        phases=dict(authentication=time.perf_counter()-tick);tick=time.perf_counter()
        timings=[];states=[];restarts=[];files={};compared=dict(tensors=0,bytes=0);caches={}
        repetitions=1 if device=='cpu' else 4
        for arch in h.original.base.ARCHITECTURES:
            expected={arm:[h.original.checked(a.source,f'{arch}-{arm}-{i+1}.pt',report['checkpoints'][f'{arch}-{arm}-{i+1}.pt'])
                           for i in range(len(items))] for arm in ('reference','candidate')}
            for ref,new in zip(expected['reference'],expected['candidate']):h.exact(ref,new)
            # One cache survives all paired repetitions: warm timing therefore
            # includes normal copies/checks, without silently recapturing per pass.
            with proof.scope(device) as owner:
                for repetition in range(repetitions):
                    order=('reference','candidate') if repetition%2==0 else ('candidate','reference')
                    for arm in order:
                        model,opt=proof.make(bundle,target,arch,device);elapsed=[]
                        before=dict(owner.counts)
                        for step,item in enumerate(items):
                            h.original.sync(device);start=time.perf_counter()
                            record,gradients,noise=proof.update(arm,owner,model,opt,item,step,policy,target=target)
                            h.original.sync(device);elapsed.append(time.perf_counter()-start)
                            actual=h.original.payload(model,opt,record,gradients,noise)
                            count=h.exact(actual,expected[arm][step])
                            for n in compared:compared[n]+=count[n]
                            if repetition==0:states.append(dict(architecture=arch,arm=arm,step=step+1,state=fingerprint(actual)))
                            restart=(device=='cpu' and arm=='candidate' and step==0) or (device=='cuda' and repetition==3 and step==2)
                            if restart:
                                name=f'{arch}-{arm}-restart.pt';files[name]=h.original.source.runtime.persist(a.output/name,actual)
                                saved=h.original.checked(a.output,name,files[name]);model,opt=proof.make(bundle,target,arch,device,saved,step+1)
                                restarts.append(dict(architecture=arch,arm=arm,step=step+1,state=files[name]['state']))
                        timings.append(dict(architecture=arch,arm=arm,repetition=repetition,order=order,seconds=elapsed,total=sum(elapsed),
                                            warmup=repetition==0,cache_before=before,cache_after=dict(owner.counts)))
                        del model,opt,actual;gc.collect()
                caches[arch]=dict(active=proof.state(owner,device))
            caches[arch]['closed']=proof.release(owner,device,caches[arch]['active'])
            del expected
            print(json.dumps(dict(architecture=arch,replayed_updates=2*len(items)*repetitions,exact=True)),flush=True)
        phases['updates_restart_timing']=time.perf_counter()-tick;tick=time.perf_counter()
        direct=h.original.checked(a.source,'direct.pt',report['checkpoints']['direct.pt'])
        # Independently differentiate the original score on the actual device.
        for row in direct['result']['rows']:
            reference=proof.differentiated(proof.replay.ORIGINAL,direct['inputs'],row['case'],device)
            h.exact(reference,row['reference']);h.exact(reference,row['candidate'])
        for row in direct['result']['overlaps']:
            reference=proof.differentiated(proof.replay.ORIGINAL,direct['inputs'],row['case'],device)
            h.exact(row['output'],reference['output']);h.exact(row['first'],reference['gradients']);h.exact(row['second'],reference['gradients'])
        reproduced=proof.direct_checks(probe,device)
        for key in ('rows','overlaps','eviction','controls'):h.exact(reproduced[key],direct['result'][key])
        files['direct-cold.pt']=h.original.source.runtime.persist(a.output/'direct-cold.pt',reproduced)
        negatives={};saved=h.original.checked(a.source,'shared-candidate-1.pt',report['checkpoints']['shared-candidate-1.pt'])
        bad_gradient=deepcopy(saved);next(iter(bad_gradient['gradients'].values())).reshape(-1)[0]+=1
        bad_moment=deepcopy(saved);next(iter(bad_moment['optimizer']['state'].values()))['exp_avg'].reshape(-1)[0]+=1
        for label,call in (
            ('report_pin',lambda:proof.load(a.source,'0'*64,'replayed-energy-device-v1')),
            ('artifact_pin',lambda:h.original.checked(a.source,'shared-candidate-1.pt',dict(report['checkpoints']['shared-candidate-1.pt'],sha256='0'*64))),
            ('gradient',lambda:h.exact(saved,bad_gradient)),('moment',lambda:h.exact(saved,bad_moment)),
            ('signed_zero',lambda:h.exact(torch.tensor([-0.]),torch.tensor([0.]))),
            ('program_required',lambda:proof.program_gate(None,pins))):negatives[label]=proof.reject(call)
        phases['independent_scores_capture_controls']=time.perf_counter()-tick;tick=time.perf_counter()
        speed={}
        for arch in h.original.base.ARCHITECTURES:
            rows=[r for r in timings if r['architecture']==arch and not r['warmup']]
            if not rows:continue
            ref=[r['total'] for r in rows if r['arm']=='reference'];new=[r['total'] for r in rows if r['arm']=='candidate']
            speed[arch]=dict(reference=ref,candidate=new,median_ratio=statistics.median(new)/statistics.median(ref),
                candidate_recaptures=[r['cache_after']['builds']-r['cache_before']['builds'] for r in rows if r['arm']=='candidate'])
        h.final_state(target,frozen,pins,device);h.physical(a.source,report['files'])
        write_committed(a.output/'timings.json',timings);write_committed(a.output/'states.json',states)
        phases['final_physical_readback']=time.perf_counter()-tick;tick=time.perf_counter()
        result=dict(schema='replayed-energy-device-cold-v1',complete=True,pid=os.getpid(),device=device,code=pins,
            source=str(a.source),source_pin=a.pin,source_state=report['source_state'],runtime=report['runtime'],
            all_exact=True,replayed_updates=3*2*len(items)*repetitions,restart_count=len(restarts),restarts=restarts,
            comparisons=compared,controls=negatives,cache=caches,checkpoints=files,speed=speed,gpu_qualified=device=='cuda',
            qualification_scope='retained placement cohort and pending energy VJPs; full answer update integration and production handoff remain required')
        h.finish(a.output,began,cpu0,phases,tick,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','source','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--cpu-proof',action='store_true');a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=type(exc).__name__,detail=str(exc),
            cuda_initialized=torch.cuda.is_initialized(),pid=os.getpid()))
        raise
