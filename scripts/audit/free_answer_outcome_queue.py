"""Run original-task outcomes after the registered full-answer catalog seals."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import free_native_stream_queue as prior
from audit.surface_device_queue import check_owner, identity, need, sha, stamp, write

P=prior.P; REPO=prior.REPO; read=prior.read
SELF='audit/free_answer_outcome_queue.py'
LOCK=REPO/'.lease/free-answer-outcomes'
WAIT=P/'free-native-stream-successor-queue-v1-20261025'
PARENT=dict(path=str(P/'free-native-stream-authority-v1-20261025/authority.json'),
    pin='48df78e543208d104a4e65f063d1b441362ea307601876fe4d54af1daf791a6a')
REGISTRY=dict(path=str(P/'answer-task-oracles-v1-20261025'),
    pin='bdbe17ed1b615f9c4b0d339db2241fc6cfc1d2872d207a627c93fedfd64abe42')
QUALIFIED=dict(path=str(P/'answer-task-execution-cold-v2-20261025'),
    pin='b574be6163e6e400e8381cf9b80e9d56879a59f5c541da07c1b58e6549ea2cc8')
BOUNDARY=dict(path=str(P/'answer-task-outcome-readback-v1-20261025'),
    pin='a190bc2c09e32aa5a41bb06d265d1e83fcf2639645667b8d00c6412bf2f8bc0d')
NEW=('oracle/answer_task_execution.py','audit/free_answer_task_execution.py',
     'audit/free_answer_task_readback.py',SELF)
STAGES=('score','readback')
POLICY=dict(query_cases=170,coding_cases=16,original_tasks=2,required_tests=56,device='cpu',
    all_proposals=True,all_decoder_arms=True,best_of_proposals=False,reference_visible=False,
    reuse_catalog=True,wait='actual_native_stream_exit_and_authenticated_cold_catalog',
    native_failure_preserved=True,automatic_retry=False,total_work_cap=None,serving=False,
    architecture_winner=False,retention_owner='ChrisRoyse/MNLM#29')


def owner_fd(fd):
    need(type(fd) is int and fd>=0,'OUTCOME_QUEUE_OWNER_FD')
    a=os.fstat(fd);b=LOCK.stat()
    need((a.st_dev,a.st_ino)==(b.st_dev,b.st_ino),'OUTCOME_QUEUE_OWNER_IDENTITY')
    with LOCK.open('a+b') as other:
        try:fcntl.flock(other,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:return
        raise ValueError('OUTCOME_QUEUE_OWNER_UNLOCKED')


def base():
    parent,fresh=prior.authenticate(**PARENT);fresh();codes=dict(parent['code']);files={Path(PARENT['path']):PARENT['pin']}
    reports={}
    for name,ref in (('registry',REGISTRY),('qualified',QUALIFIED),('boundary',BOUNDARY)):
        path=Path(ref['path'])/'report.json';r=read(path,ref['pin']);files[path]=ref['pin'];reports[name]=r
        need(r['complete'] is True,'OUTCOME_QUEUE_PROOF_INCOMPLETE')
        for n,h in r['code'].items():
            need(n not in codes or codes[n]==h,'OUTCOME_QUEUE_CODE_CONFLICT');codes[n]=h
    r=reports['registry'];q=reports['qualified'];b=reports['boundary']
    need(r['coding_cases']==16 and r['original_tasks']==2 and r['required_tests']==56
         and r['model_generated_actions']==0 and r['serving'] is False,'OUTCOME_QUEUE_REGISTRY')
    need(q['model_generated_successes']==0 and len(q['controls'])==6
         and q['actual_control_outcomes']=={'mggg__GerryChain-316':1,'reata__sqllineage-19':1},'OUTCOME_QUEUE_QUALIFICATION')
    need(b['registry']==REGISTRY and b['counts']=={'no_task_oracle':2} and b['query_cases']==1 and b['full_query'] is False
         and b['all_execution_outputs_recounted'] and b['all_arm_denominators_retained']
         and b['architecture_winner'] is False and b['serving'] is False,'OUTCOME_QUEUE_BOUNDARY')
    for n in NEW:
        h=sha(REPO/'scripts'/n);need(n not in codes or codes[n]==h,'OUTCOME_QUEUE_NEW_CODE_CONFLICT');codes[n]=h
    need(all(sha(REPO/'scripts'/n)==h for n,h in codes.items()),'OUTCOME_QUEUE_CODE')
    return codes,files


def prepare(output):
    codes,_=base();p=WAIT/'launch.json';launch=read(p,sha(p))
    need(launch['authority']==PARENT['pin'] and launch['driver_pin']==codes['audit/free_native_stream_queue.py'],
         'OUTCOME_QUEUE_PARENT_LAUNCH')
    wait=dict(path=str(WAIT),pid=launch['pid'],starttime=str(launch['starttime']),launch_pin=sha(p))
    check_owner(wait);need(identity(wait['pid'])==wait['starttime'],'OUTCOME_QUEUE_PREPARE_LIVE')
    output.mkdir(exist_ok=False)
    write(output/'authority.json',dict(schema='free-answer-outcome-successor-v1',parent=PARENT,registry=REGISTRY,
        qualified=QUALIFIED,boundary=BOUNDARY,wait=wait,code=codes,policy=POLICY,stages=list(STAGES)))
    return sha(output/'authority.json')


def authenticate(path,pin):
    cfg=read(path,pin);codes,files=base()
    need(set(cfg)=={'schema','parent','registry','qualified','boundary','wait','code','policy','stages'}
         and cfg['schema']=='free-answer-outcome-successor-v1' and cfg['parent']==PARENT and cfg['registry']==REGISTRY
         and cfg['qualified']==QUALIFIED and cfg['boundary']==BOUNDARY and cfg['code']==codes
         and cfg['policy']==POLICY and cfg['stages']==list(STAGES),'OUTCOME_QUEUE_AUTHORITY')
    wait=cfg['wait'];need(wait['path']==str(WAIT),'OUTCOME_QUEUE_WAIT_PATH');check_owner(wait)
    launch=read(WAIT/'launch.json',wait['launch_pin'])
    need(launch['authority']==PARENT['pin'] and launch['driver_pin']==codes['audit/free_native_stream_queue.py'],
         'OUTCOME_QUEUE_PARENT_LAUNCH')
    files[Path(path)]=pin;files[WAIT/'launch.json']=wait['launch_pin'];stamps={p:stamp(p) for p in files}
    def fresh():
        need(all(stamp(p)==s for p,s in stamps.items()),'OUTCOME_QUEUE_SOURCE_CHANGED')
        need(all(sha(REPO/'scripts'/n)==h for n,h in codes.items()),'OUTCOME_QUEUE_CODE_CHANGED');check_owner(wait)
    fresh();return cfg,fresh


def catalog_pair(catalog,cold,handoff):
    r=read(Path(catalog['path'])/'report.json',catalog['pin']);c=read(Path(cold['path'])/'report.json',cold['pin'])
    need(r['complete'] is True and c['complete'] is True and r['full_query'] is True and r['full_training'] is True
         and r['scope']=='full_original_task_population' and r['evaluated_cases']==r['declared_cases']==170
         and r['source']==handoff['source'] and r['readback']==handoff['readback']
         and c['input']==catalog and c['counts']==r['counts'] and c['full_query'] is True
         and all(c[k] is True for k in ('population_coverage_exact','all_raw_spans_exact','all_native_joins_exact')),
         'OUTCOME_QUEUE_FULL_CATALOG')
    return r,c


def predecessor(cfg):
    check_owner(cfg['wait']);need(identity(cfg['wait']['pid']) is None,'OUTCOME_QUEUE_PREDECESSOR_LIVE')
    parent,fresh=prior.authenticate(**PARENT);handoff=prior.predecessor(parent);fresh()
    need(json.loads((WAIT/'handoff.json').read_bytes())==handoff,'OUTCOME_QUEUE_PARENT_ANCESTRY')
    events=WAIT/'events.jsonl';event_pin=sha(events)
    completed=[v for v in map(json.loads,events.read_text().splitlines()) if v['stage']=='completed']
    need([v['label'] for v in completed]==list(prior.STAGES[:len(completed)]),'OUTCOME_QUEUE_PARENT_STAGE_ORDER')
    refs={}
    for v in completed:
        need(Path(v['path'])==WAIT/v['label'],'OUTCOME_QUEUE_PARENT_OUTPUT_PATH')
        refs[v['label']]=dict(path=v['path'],pin=v['pin'])
    need({'catalog','catalog-readback'}<=refs.keys(),'OUTCOME_QUEUE_NO_COLD_CATALOG')
    if (WAIT/'report.json').exists():
        need(not (WAIT/'failure.json').exists(),'OUTCOME_QUEUE_PARENT_CONFLICT')
        terminal=WAIT/'report.json';r=read(terminal,sha(terminal))
        need(r['complete'] is True and r['authority']==PARENT['pin'] and r['driver_pin']==cfg['code']['audit/free_native_stream_queue.py']
             and r['outputs']==[dict(label=v['label'],path=v['path'],pin=v['pin']) for v in completed]
             and len(completed)==len(prior.STAGES),'OUTCOME_QUEUE_PARENT_TERMINAL')
        state='complete'
    else:
        terminal=WAIT/'failure.json';r=read(terminal,sha(terminal));need(r.get('error'),'OUTCOME_QUEUE_PARENT_FAILURE')
        state='failed_after_cold_catalog'
    cat,cold=refs['catalog'],refs['catalog-readback'];catalog_pair(cat,cold,handoff)
    need(sha(events)==event_pin,'OUTCOME_QUEUE_PARENT_EVENTS_CHANGED')
    return dict(catalog=cat,readback=cold,native_status=state,native_terminal=dict(path=str(terminal),pin=sha(terminal)),
        parent_events=event_pin,upstream=handoff)


def execute(label,script,args,output,fd,fresh):
    owner_fd(fd);fresh();need(label in STAGES,'OUTCOME_QUEUE_STAGE')
    command=[sys.executable,'-I',str(REPO/'scripts'/script),*args,'--output',str(output)]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    with output.with_suffix('.log').open('xb') as log:
        child=subprocess.Popen(command,cwd=REPO,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,env=env,pass_fds=(fd,))
        write(output.with_suffix('.launch.json'),dict(pid=child.pid,starttime=identity(child.pid),command=command,device='cpu'))
        status=child.wait();log.flush();os.fsync(log.fileno())
    need(status==0,'OUTCOME_QUEUE_CHILD_FAILED:'+label);fresh()
    path=output/'report.json';pin=sha(path);r=read(path,pin)
    need(r['complete'] is True and r['capability_demonstrated'] is False and r['serving'] is False,'OUTCOME_QUEUE_CHILD_SCOPE')
    return dict(label=label,path=str(output),pin=pin),r


def run(a):
    cfg,fresh=authenticate(a.authority,a.pin);proof=read(a.proof/'report.json',a.proof_pin)
    need(proof['complete'] is True and proof['authority']==a.pin and proof['code']==cfg['code']
         and proof['real_boundary_exercised'] and proof['ownership_controls_passed'],'OUTCOME_QUEUE_PROOF')
    need('torch' not in sys.modules,'OUTCOME_QUEUE_EARLY_TORCH')
    with LOCK.open('a+b') as owner:
        fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB);a.output.mkdir(exist_ok=False)
        write(a.output/'launch.json',dict(pid=os.getpid(),starttime=identity(os.getpid()),authority=a.pin,driver_pin=sha(__file__),proof=a.proof_pin,wait=cfg['wait']))
        def event(stage,**v):
            with (a.output/'events.jsonl').open('a') as f:
                f.write(json.dumps(dict(stage=stage,time=time.time(),**v),sort_keys=True)+'\n');f.flush();os.fsync(f.fileno())
        wait=cfg['wait'];fresh()
        if identity(wait['pid'])==wait['starttime']:
            try:fd=os.pidfd_open(wait['pid'])
            except ProcessLookupError:pass
            else:
                try:
                    check_owner(wait);event('waiting',owner=wait,method='kernel_pidfd',torch_loaded=False)
                    select.select([fd],[],[])
                finally:os.close(fd)
        began=tick=time.perf_counter();fresh();handoff=predecessor(cfg);write(a.output/'handoff.json',handoff)
        phases=dict(handoff=time.perf_counter()-tick);outputs=[]
        def call(label,script,args):
            tick=time.perf_counter();event('launching',label=label)
            ref,r=execute(label,script,args,a.output/label,owner.fileno(),fresh)
            outputs.append(ref);phases[label]=time.perf_counter()-tick;event('completed',**ref);return ref,r
        cat,cold=handoff['catalog'],handoff['readback']
        score,r=call('score','audit/free_answer_task_execution.py',['--registry',REGISTRY['path'],'--registry-pin',REGISTRY['pin'],
            '--input',cat['path'],'--pin',cat['pin'],'--readback',cold['path'],'--readback-pin',cold['pin']])
        result,c=call('readback','audit/free_answer_task_readback.py',['--input',score['path'],'--pin',score['pin']])
        need(r['full_query'] is True and r['full_training'] is True and r['coding_cases']==16
             and r['catalog']==cat and r['readback']==cold and c['input']==dict(path=score['path'],pin=score['pin'])
             and c['full_query'] is True and c['query_cases']==170 and c['counts']==r['counts']
             and c['all_execution_outputs_recounted'] and c['all_query_denominators_retained']
             and c['all_arm_denominators_retained'],'OUTCOME_QUEUE_FULL_RESULT')
        fresh();seconds=time.perf_counter()-began
        need(.9<=sum(phases.values())/seconds<=1.001,'OUTCOME_QUEUE_PHASES')
        write(a.output/'report.json',dict(complete=True,authority=a.pin,proof=a.proof_pin,driver_pin=sha(__file__),
            handoff=sha(a.output/'handoff.json'),outputs=outputs,policy=POLICY,counts=r['counts'],
            full_query=True,query_cases=170,coding_cases=16,native_status=handoff['native_status'],
            original_task_outcomes_and_cold_readback_complete=True,native_guard_pending=True,noncoding_oracles_pending=True,
            capability_demonstrated=False,architecture_winner=False,serving=False,phases=phases,seconds_after_wait=seconds,
            acceptance='author-checked'))
        event('terminal',pin=sha(a.output/'report.json'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true')
    for n in ('authority','proof','output'):p.add_argument('--'+n,type=Path)
    p.add_argument('--pin');p.add_argument('--proof-pin');a=p.parse_args()
    try:
        if a.prepare:print(json.dumps(dict(pin=prepare(a.output))),flush=True)
        else:run(a)
    except BaseException as exc:
        if a.output is not None and a.output.exists():write(a.output/'failure.json',dict(error=repr(exc)))
        raise
