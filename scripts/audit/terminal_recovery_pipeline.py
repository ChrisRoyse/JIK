"""Resume terminal placement, then execute the unchanged complete pipeline."""
import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import terminal_recovery_contract as recovery
from audit import replayed_pipeline as original
from audit import replayed_placement_program as placement
from audit.legal_answer_successor import Children,paired_args
from audit.surface_device_queue import identity,need,sha,write


def authenticated(a):
    m,r=recovery.authenticate(a.boundary,a.boundary_pin,a.readback,a.readback_pin)
    cfg,_,_,fresh=recovery.pipeline.authenticate(recovery.AUTHORITY,recovery.PIN)
    def check():
        fresh();recovery.terminal(m['owners'])
        need(recovery.code()==m['recovery_code'],'TERMINAL_RECOVERY_CODE_CHANGED')
    check();return m,r,cfg,check


def placement_run(a):
    began=time.perf_counter();m,r,cfg,fresh=authenticated(a)
    need(a.owner_fd is not None,'TERMINAL_RECOVERY_OWNER_FD');os.fstat(a.owner_fd)
    a.output.mkdir(exist_ok=False)
    write(a.output/'launch.json',dict(pid=os.getpid(),starttime=identity(os.getpid()),
        authority=recovery.PIN,driver_pin=sha(__file__),boundary=a.boundary_pin,readback=a.readback_pin,
        work_root=str(recovery.WORK)))
    children=Children(a.output,fresh,a.owner_fd);selection=m['recovery']['selection']
    need(selection['implementation']=='replayed_energy' and selection['cuda_equivalence'],
         'TERMINAL_RECOVERY_QUALIFIED_IMPLEMENTATION')
    refs=dict(selection['qualification_outputs'])
    for ref in refs.values():
        need(recovery.pipeline.read(ref,'report.json')['complete'],'TERMINAL_RECOVERY_QUALIFICATION')
    # Keep the actual failed worker's argument vector; replace only resume/output destinations.
    command=list(m['recovery']['command']);args=command[3:]
    i=args.index('--output');need(i==len(args)-2,'TERMINAL_RECOVERY_OUTPUT_POSITION');args=args[:i]
    for flag,value in (('--resume',str(a.boundary)),('--resume-pin',a.boundary_pin)):
        args[args.index(flag)+1]=value
    write(a.output/'selection.json',dict(selection,recovery_boundary=a.boundary_pin))
    need(a.boundary==recovery.WORK/'seal' and recovery.WORK.is_dir(),'TERMINAL_RECOVERY_WORK_SCOPE')
    full=children.run('full-replay','replayed_continuation_training.py',args,recovery.WORK/'full-replay')
    cpu=recovery.pipeline.cpu_ref(cfg,'match')
    code=recovery.pipeline.read(cpu,'report.json')['code']
    refs['full-replay']=full;refs['full']=placement.experiment_ref(full,code)
    refs['full-readback']=children.run('full-readback','legal_grouped_placement_readback.py',
        paired_args('input',refs['full']),a.output/'full-readback')
    inner=recovery.pipeline.read(refs['full'],'report.json')
    need(set(inner['execution']['completed_branches_reused'])=={'shared','own_slot'},
         'TERMINAL_RECOVERY_COMPLETED_REUSE')
    fresh();write(a.output/'report.json',dict(complete=True,driver_pin=sha(__file__),authority=recovery.PIN,
        outputs=refs,selection=selection,mode='qualify',full_placement_compared=True,
        full_population_trained=False,scientific_admission=False,architecture_winner=False,
        recovery_boundary=a.boundary_pin,recovery_readback=a.readback_pin,
        seconds=time.perf_counter()-began,acceptance='author-checked'))


def pipeline_run(a):
    m,_,cfg,fresh=authenticated(a)
    old=original.Children;retired=recovery.read(recovery.MANAGER/'retired.json')
    extra=[*paired_args('boundary',dict(path=str(a.boundary),pin=a.boundary_pin)),
           *paired_args('readback',dict(path=str(a.readback),pin=a.readback_pin))]
    class RecoveryChildren(old):
        def run(self,label,script,args,dest,report='report.json'):
            if label=='placement':
                need(script=='replayed_placement_program.py' and report=='report.json'
                     and self.fd is not None,'TERMINAL_RECOVERY_DISPATCH')
                self.event('terminal-recovery-dispatch',boundary=a.boundary_pin,readback=a.readback_pin,
                           original_script=script,recovery_code=m['recovery_code'])
                script='terminal_recovery_pipeline.py'
                args=['--mode','placement','--owner-fd',str(self.fd),*extra]
            return super().run(label,script,args,dest,report)
    # Only placement dispatch changes. All 43 stages, locks, scopes and completion gates stay original.
    original.Children=RecoveryChildren
    params=argparse.Namespace(authority=recovery.AUTHORITY,pin=recovery.PIN,
        handoff=Path(retired['handoff']['path']),handoff_pin=retired['handoff']['pin'],
        proof=recovery.ROOT/'replayed-executable-cold-v1-20261025',proof_pin=m['recovery']['launch']['proof'],
        output=a.output,placement_mode='qualify')
    try:original.run(params)
    finally:
        intact=original.Children is RecoveryChildren;original.Children=old
        need(intact,'TERMINAL_RECOVERY_DISPATCH_CHANGED')
    fresh()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('pipeline','placement'),required=True)
    for n in ('boundary','readback','output'):p.add_argument('--'+n,type=Path,required=True)
    for n in ('boundary-pin','readback-pin'):p.add_argument('--'+n,required=True)
    p.add_argument('--owner-fd',type=int);a=p.parse_args()
    try:(pipeline_run if a.mode=='pipeline' else placement_run)(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(e)))
        raise
