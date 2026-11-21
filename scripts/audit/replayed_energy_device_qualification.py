"""Lease-gated actual CUDA replay proof; explicit CPU mode checks runner wiring."""
import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if '--cpu-proof' in sys.argv: os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import replayed_energy_device_support as proof
from claims.process_conditions import write_committed
from model.native_population_training import fingerprint
from text.constellation_corpus import file_sha,need


def run(a):
    began=tick=time.perf_counter();cpu0=time.process_time();a.output.mkdir(exist_ok=False)
    device='cpu' if a.cpu_proof else 'cuda';h=proof.helper;h.original.configure(device)
    source,bundle,target,items,pins,prior,probe=proof.sources(a.root)
    if device=='cpu':items=items[:2]
    program=None if a.program_proof is None else dict(path=str(a.program_proof),pin=a.program_proof_pin)
    if device=='cuda':proof.program_gate(program,pins)
    with h.device_scope(device,a.output):
        target=target.to(device);policy=dict(bundle['policy'],device=device);frozen=fingerprint(target.state_dict())
        phases=dict(authentication=time.perf_counter()-tick);tick=time.perf_counter()
        for n,p in pins.items():
            dst=a.output/'source'/n;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes((proof.REPO/n).read_bytes())
            need(file_sha(dst)==p,'REPLAY_DEVICE_COPY')
        phases['source_capture']=time.perf_counter()-tick;tick=time.perf_counter()
        files={};states={};timings=[];cache={};compared=dict(tensors=0,bytes=0)
        for arch in h.original.base.ARCHITECTURES:
            models={arm:proof.make(bundle,target,arch,device) for arm in ('reference','candidate')}
            states[arch]=[]
            with proof.scope(device) as owner:
                for step,item in enumerate(items):
                    pair={}
                    for arm in (('reference','candidate') if step%2==0 else ('candidate','reference')):
                        model,opt=models[arm];h.original.sync(device);start=time.perf_counter()
                        record,gradients,noise=proof.update(arm,owner,model,opt,item,step,policy,target=target)
                        h.original.sync(device);timings.append(dict(architecture=arch,arm=arm,step=step+1,seconds=time.perf_counter()-start))
                        value=h.original.payload(model,opt,record,gradients,noise)
                        if device=='cpu':need(record==bundle['cpu_reference'][arch]['updates'][step]['record'],'REPLAY_DEVICE_CPU_REFERENCE')
                        name=f'{arch}-{arm}-{step+1}.pt';files[name]=h.original.source.runtime.persist(a.output/name,value);pair[arm]=value
                    count=h.exact(pair['reference'],pair['candidate'])
                    for n in compared:compared[n]+=count[n]
                    name=f'{arch}-candidate-{step+1}.pt';saved=h.original.checked(a.output,name,files[name])
                    models['candidate']=proof.make(bundle,target,arch,device,saved,step+1)
                    states[arch].append(fingerprint(saved))
                cache[arch]=dict(active=proof.state(owner,device))
            cache[arch]['closed']=proof.release(owner,device,cache[arch]['active'])
            print(json.dumps(dict(architecture=arch,paired_updates=len(items),cuda_capture=device=='cuda',exact=True)),flush=True)
            del models,pair,value,saved,model,opt;gc.collect()
        phases['updates_restart_persistence']=time.perf_counter()-tick;tick=time.perf_counter()
        direct=proof.direct_checks(probe,device)
        files['direct.pt']=h.original.source.runtime.persist(a.output/'direct.pt',dict(inputs=probe,result=direct))
        phases['real_score_gradients_memory_controls']=time.perf_counter()-tick;tick=time.perf_counter()
        h.final_state(target,frozen,pins,device)
        result=dict(schema='replayed-energy-device-v1',complete=True,pid=os.getpid(),device=device,code=pins,
            source_state=source['bundle_state'],prior_cpu=proof.CPU,prior_cold=proof.COLD,program_proof=program,
            policy=policy,runtime=h.runtime(device),documents=len(items),targets=sum(len(i['codes']) for i in items),
            architectures=3,executed_updates=6*len(items),candidate_restarts=3*len(items),states=states,
            checkpoints=files,timings=timings,cache=cache,comparisons=compared,all_exact=True,
            direct_controls=direct['controls'],cuda_producer_exact=device=='cuda',gpu_qualified=False,
            qualification_scope='placement updates and pending score VJPs; independent CUDA cold replay still required')
        h.finish(a.output,began,cpu0,phases,tick,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--program-proof',type=Path);p.add_argument('--program-proof-pin');p.add_argument('--cpu-proof',action='store_true')
    a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=type(exc).__name__,detail=str(exc),
            cuda_initialized=torch.cuda.is_initialized(),pid=os.getpid()))
        raise
