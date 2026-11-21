"""Pinned terminal-run recovery; original numerical and pipeline sources stay frozen."""
import json
from pathlib import Path

from audit import replayed_pipeline_contract as pipeline
from audit.surface_device_queue import identity, need, sha

ROOT = pipeline.ROOT
WORK = Path('/zfs/hot/mnlm/evidence/fsv/29/terminal-recovery-work-v2-20261028')
FAILED = ROOT/'replayed-complete-pipeline-v1-20261025'
MANAGER = ROOT/'replayed-transition-execution-v1-20261025'
JOB = FAILED/'placement/full-replay/experiment'
AUTHORITY = ROOT/'replayed-executable-authority-v1-20261025/authority.json'
PIN = '7fc54c224ee89294968efe9d699eb308a85908d1d7ada88b407a05d3445f8415'
NEW = tuple('audit/terminal_recovery_'+n+'.py' for n in ('contract','seal','readback','pipeline'))


def code():
    return {n:sha(pipeline.REPO/'scripts'/n) for n in NEW}


def read(path):
    return json.loads(Path(path).read_bytes())


def terminal(owners):
    need(len(owners)==4, 'TERMINAL_RECOVERY_OWNER_COUNT')
    for owner in owners:
        need(type(owner['pid']) is int and owner['pid']>0 and isinstance(owner['starttime'],str),
             'TERMINAL_RECOVERY_OWNER_IDENTITY')
        need(identity(owner['pid']) is None, 'TERMINAL_RECOVERY_OWNER_PRESENT')


def evidence():
    manager=read(MANAGER/'launch.json'); parent=read(FAILED/'launch.json')
    placement=read(FAILED/'placement/launch.json')
    events=[json.loads(line) for line in (FAILED/'placement/events.jsonl').read_bytes().splitlines()]
    running=[r for r in events if r['stage']=='running' and r['label']=='full-replay']
    ended=[r for r in events if r['stage']=='terminal' and r['label']=='full-replay']
    need(len(running)==len(ended)==1 and ended[0]['exit_code']==1, 'TERMINAL_RECOVERY_FAILED_WORKER')
    worker=running[0]
    owners=[dict(pid=r['pid'],starttime=r['starttime']) for r in (manager,parent,placement,worker)]
    need([r['pid'] for r in owners]==[3940023,3946579,3946591,3947765], 'TERMINAL_RECOVERY_RUN_IDENTITY')
    terminal(owners)
    paths=[MANAGER/'launch.json',MANAGER/'failure.json',FAILED/'launch.json',FAILED/'failure.json',
           FAILED/'placement/launch.json',FAILED/'placement/failure.json',FAILED/'placement/events.jsonl',
           FAILED/'placement/selection.json',FAILED/'placement/full-replay/failure.json',
           MANAGER/'retired.json']
    refs={str(p):sha(p) for p in paths}
    need(refs[str(FAILED/'failure.json')]=='6bd46625c778f4e7ef326cd847d02cf555b30d5e67629e5a8745b3d9d4ab3b36',
         'TERMINAL_RECOVERY_FAILURE_IDENTITY')
    need(manager['authority']==parent['authority']==placement['authority']==PIN,
         'TERMINAL_RECOVERY_AUTHORITY')
    command=worker['command']
    need(command[1]=='-I' and Path(command[2]).name=='replayed_continuation_training.py'
         and command[command.index('--scope')+1]=='full'
         and command[command.index('--output')+1]==str(FAILED/'placement/full-replay'),
         'TERMINAL_RECOVERY_COMMAND')
    return dict(owners=owners,references=refs,command=command,launch=parent,
                selection=read(FAILED/'placement/selection.json'),failure=read(paths[-2]))


def pinned(path,pin):
    need(sha(path)==pin,'TERMINAL_RECOVERY_PIN')
    return read(path)


def authenticate(boundary,pin,readback,readback_pin):
    m=pinned(boundary/'boundary.json',pin)
    r=pinned(readback/'report.json',readback_pin)
    need(m['recovery_code']==r['code']==code() and r['complete'] and r['boundary']==pin
         and r['all_checkpoint_bytes_exact'] and r['retained_tail_bytes_exact']
         and r['completed_branch_bytes_exact'] and all(r['negative_controls'].values()),
         'TERMINAL_RECOVERY_READBACK')
    need(m['source_job']==str(JOB) and m['recovery']['owners']==m['owners']
         and m['recovery']==evidence(), 'TERMINAL_RECOVERY_SOURCE')
    need({n:b['step'] for n,b in m['branches'].items()}==
         dict(shared=91540,own_slot=91540,whole_proposals=88064)
         and m['branches']['whole_proposals']['tail']['end']['step']==88942,
         'TERMINAL_RECOVERY_PROGRESS')
    for name,h in m['recovery']['references'].items():
        need(sha(name)==h,'TERMINAL_RECOVERY_EVIDENCE_CHANGED')
    return m,r
