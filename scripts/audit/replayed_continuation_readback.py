"""Cold full-experiment readback, with real fault controls using replay continuation."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import replayed_continuation_contract as contract
from audit import checked_energy_continuation_readback as original
from claims.process_conditions import write_committed
from model.replayed_energy_continuation import ReplayedEnergyContinuation
from text.constellation_corpus import file_sha, need


def reject(call, code):
    try: call()
    except (ValueError,RuntimeError) as error:
        need(code in str(error), 'REPLAY_READBACK_WRONG_REFUSAL:'+str(error));return str(error)
    raise AssertionError('REPLAY_READBACK_NEGATIVE_ACCEPTED:'+code)


def run(a):
    began=tick=time.perf_counter();cpu0=time.process_time();a.output.mkdir(exist_ok=False);torch.set_num_threads(1)
    proof=contract.proof;contract.restored();execution=contract.code()
    candidate=contract.load(a.candidate,a.candidate_pin,'replayed-continuation-v1')
    cold=contract.load(a.cold,a.cold_pin,'replayed-continuation-v1')
    need(candidate['pid']!=cold['pid'] and cold['previous_pin']==a.candidate_pin
         and candidate['constructions']==cold['constructions'] and candidate['bindings_restored'] and cold['bindings_restored'],
         'REPLAY_READBACK_COLD')
    args=argparse.Namespace(**vars(a));args.output=a.output/'comparison'
    args.candidate,q=contract.experiment(candidate);args.candidate_pin=candidate['experiment']['pin']
    args.cold,c=contract.experiment(cold);args.cold_pin=cold['experiment']['pin']
    need(q['binding']==c['binding'] and candidate['device']==cold['device']==q['binding']['device'], 'REPLAY_READBACK_DEVICE')
    phases=dict(authentication=time.perf_counter()-tick);tick=time.perf_counter();events=[]
    old_class=original.CheckedEnergyContinuation
    with proof.scope('cpu') as owner:
        with contract.installed(owner,events) as make:
            original.CheckedEnergyContinuation=make
            try: original.run(args)
            finally: original.CheckedEnergyContinuation=old_class
        active=proof.state(owner,'cpu')
    closed=proof.release(owner,'cpu',active);contract.restored()
    phases['complete_readback_and_original_fault_controls']=time.perf_counter()-tick;tick=time.perf_counter()
    inner=contract.driver.original.pinned(args.output,file_sha(args.output/'report.json'))
    expected=[dict(e,continuation='ReplayedEnergyContinuation') for e in inner['constructions']]
    need(candidate['constructions']==cold['constructions']==expected, 'REPLAY_READBACK_CONSTRUCTIONS')
    # Use real retained bindings/readings; no synthetic numerical fixture.
    _,bundle,target,items,_=original.energy.sources(a.root,'cpu')
    boundary_root=a.root/'mixed-placement-boundary-cpu-v1-20261025/boundary'
    boundary,census=original.publication.boundary(boundary_root,'bc4e6c80b45666bc600c6fd39f465b35d5f02dbf6586233cab5ef32c053408bd',execution=original.publication.code())
    binding=dict(boundary['binding'],architecture='own_slot');controls={}
    with proof.scope('cpu') as owner:
        engine=ReplayedEnergyContinuation(bundle,target,binding,census,owner=owner,events=[])
        other=proof.replay.ReplayedEnergy(backend='cpu_proof');engine.replay_owner=other
        try: controls['wrong_owner']=reject(engine.fresh,'CONTINUATION_OWNER')
        finally: engine.replay_owner=owner;other.close()
        owner.backend='cuda'
        try: controls['wrong_backend']=reject(engine.fresh,'CONTINUATION_DEVICE')
        finally: owner.backend='cpu_proof'
        controls['missing_cuda_runtime']=reject(lambda:contract.device_gate(argparse.Namespace(root=a.root,runtime=None,runtime_cold=None),'cuda'),'CUDA_REQUIRED')
        controls['missing_cpu_continuation']=reject(lambda:contract.gpu_gate(argparse.Namespace(cpu_qualification=None,cpu_qualification_pin=None),execution,None),'CPU_CONTINUATION_REQUIRED')
        class WitnessError(RuntimeError): pass
        try:
            with contract.installed(owner,[]): raise WitnessError('planned adapter failure')
        except WitnessError: pass
        need(all(getattr(contract.driver,n) is v for n,v in contract.ORIGINAL.items()),'REPLAY_READBACK_FAILED_RESTORE')
        controls['adapter_exception']='original bindings restored after exception'
    controls['closed_owner']=reject(engine.fresh,'CONTINUATION_CLOSED');contract.restored()
    need(not torch.cuda.is_initialized() and execution==contract.code(),'REPLAY_READBACK_FINAL')
    phases['replay_owner_and_adapter_controls']=time.perf_counter()-tick;tick=time.perf_counter()
    result=dict(schema='replayed-continuation-readback-v1',complete=True,pid=os.getpid(),device=candidate['device'],code=execution,
        candidate_pin=a.candidate_pin,cold_pin=a.cold_pin,boundary_pin=a.boundary_pin,implementation='replayed_energy',
        comparison=dict(path=str(args.output),pin=file_sha(args.output/'report.json')),
        same_complete_comparison=inner['same_complete_comparison'],mixed_branch_roles=inner['mixed_branch_roles'],
        results_pin=inner['results_pin'],constructions=expected,comparison_counts=inner['comparison'],
        evaluation_rows=inner['evaluation_rows'],updates=inner['updates'],targets=inner['targets'],
        replay_controls=controls,cache=dict(active=active,closed=closed),gpu_qualified=False,bindings_restored=True)
    # The compared experiment's device and the reader's device are separate.
    files={str(p.relative_to(a.output)):file_sha(p) for p in a.output.rglob('*') if p.is_file()}
    phases['final_readback']=time.perf_counter()-tick;seconds=time.perf_counter()-began
    need(.9<=sum(phases.values())/seconds<=1.000001,'REPLAY_READBACK_PHASE_COVERAGE')
    result.update(files=files,phases=phases,seconds=seconds,cpu_seconds=time.process_time()-cpu0,
        reader_device='cpu',gpu_used=False,peak_gpu_bytes=0,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        promoted=False,acceptance='author-checked only')
    pin=write_committed(a.output/'report.json',result)
    print(json.dumps(dict(pin=pin,comparison=result['comparison_counts'],evaluation_rows=result['evaluation_rows'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('original','candidate','cold','boundary'):
        p.add_argument('--'+n,type=Path,required=True);p.add_argument('--'+n+'-pin',required=True)
    p.add_argument('--root',type=Path,default=Path('/zfs/archive/mnlm/evidence/fsv/29'))
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try: run(a)
    except BaseException as error:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=repr(error)))
        raise
