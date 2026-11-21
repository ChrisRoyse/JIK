"""Run the original complete continuation with explicit bounded energy replay."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
if '--cpu-proof' in sys.argv: os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import replayed_continuation_contract as contract
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need


def run(a):
    began=tick=time.perf_counter();cpu0=time.process_time();a.output.mkdir(exist_ok=False)
    device='cpu' if a.cpu_proof else 'cuda';proof=contract.proof;driver=contract.driver
    execution=contract.code();contract.restored()
    need(a.boundary_step is None, 'REPLAY_CONTINUATION_COMPLETE_ONLY')
    args=argparse.Namespace(**vars(a));args.output=a.output/'experiment';args.implementation='checked_energy'
    if a.previous:
        old=contract.load(a.previous,a.previous_pin,'replayed-continuation-v1')
        args.previous,inner=contract.experiment(old);args.previous_pin=old['experiment']['pin']
    phases=dict(authentication=time.perf_counter()-tick);tick=time.perf_counter();events=[]
    try:
        with proof.scope(device) as owner:
            with contract.installed(owner,events): driver.run(args)
            active=proof.state(owner,device)
        closed=proof.release(owner,device,active)
        contract.restored();phases['complete_experiment_and_cache_close']=time.perf_counter()-tick;tick=time.perf_counter()
        need(execution==contract.code(), 'REPLAY_CONTINUATION_CODE_CHANGED')
        inner=driver.original.pinned(args.output,file_sha(args.output/'report.json'))
        need(inner['complete'] and inner['execution']['code']==execution
             and all(e['continuation']=='ReplayedEnergyContinuation' for e in events), 'REPLAY_CONTINUATION_RUN')
        result=dict(schema='replayed-continuation-v1',complete=True,pid=os.getpid(),device=device,code=execution,
            implementation='replayed_energy',experiment=dict(path=str(args.output),pin=file_sha(args.output/'report.json')),
            previous_pin=a.previous_pin,results_pin=inner['results_pin'],constructions=events,
            cache=dict(active=active,closed=closed),bindings_restored=True,gpu_qualified=False,
            qualification_scope='complete placement experiment; full-answer decoder trajectory is a separate boundary')
        proof.helper.finish(a.output,began,cpu0,phases,tick,result)
    finally: driver.release_lease()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('/zfs/archive/mnlm/evidence/fsv/29'))
    p.add_argument('--output',type=Path,required=True);p.add_argument('--scope',choices=('small','full'),required=True)
    p.add_argument('--cpu-proof',action='store_true');p.add_argument('--boundary-step',type=int)
    for n in ('resume','previous','runtime','runtime-cold','qualification','qualification-cold','match','cpu-qualification'):
        p.add_argument('--'+n,type=Path);p.add_argument('--'+n+'-pin')
    a=p.parse_args()
    try: run(a)
    except BaseException as error:
        if a.output.exists(): write_committed(a.output/'failure.json',dict(error=repr(error),cuda_initialized=torch.cuda.is_initialized()))
        raise
