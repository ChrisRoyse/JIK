"""Exercise successor request bindings with real saved tasks before any retirement."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import checked_pipeline_contract as contract
from audit import checked_pipeline_followons as followons
from audit import protected_corpus_queue_contract as decoder
from audit import task_transfer_contract as task
from audit import task_transfer_proof as worker
from audit.surface_device_queue import need,sha,write


def seal_source_transform():
    """The already exercised branch/readback algorithms are byte-identical imports."""
    root=contract.REPO/'scripts/audit'; result={}
    old=(root/'energy_pipeline_seal.py').read_text()
    expected=old.replace('from audit import energy_pipeline_contract as contract',
        'from audit import checked_pipeline_contract as contract').replace('job=contract.SOURCE',
        "job=Path(cfg['source_job'])").replace('ENERGY_PIPELINE_','CHECKED_PIPELINE_')
    need((root/'checked_pipeline_seal.py').read_text()==expected,'CHECKED_SEAL_ALGORITHM_CHANGED')
    old=(root/'energy_pipeline_seal_readback.py').read_text()
    expected=old.replace('three-owner','nine-owner').replace('from audit import energy_pipeline_contract as contract',
        'from audit import checked_pipeline_contract as contract').replace("len(m['owners'])==3","len(m['owners'])==9")
    expected=expected.replace('str(contract.SOURCE)',"cfg['source_job']").replace('inspect(a.input,contract.SOURCE,',
        "inspect(a.input,Path(cfg['source_job']),").replace('ENERGY_PIPELINE_','CHECKED_PIPELINE_')
    need((root/'checked_pipeline_seal_readback.py').read_text()==expected,'CHECKED_SEAL_READER_CHANGED')
    for n in ('answer_refresh_seal.py','answer_refresh_seal_readback.py','energy_pipeline_seal.py',
              'energy_pipeline_seal_readback.py','checked_pipeline_seal.py','checked_pipeline_seal_readback.py'):
        result[n]=sha(root/n)
    return result


def retained_seal(cfg):
    owner=contract.read(cfg['owner']); ref=owner['proofs']['coordinator']; value=contract.read(ref)
    seal=value['seal_branch_proof']
    need(value['complete'] and value['cold_readback_exact'] and seal['complete']
         and seal['roles']==['completed','partial','fresh'] and seal['predictor_forwards']==0
         and not seal['gpu_used'],'CHECKED_SEAL_RETAINED_PROOF')
    for n,pin in value['files'].items():need(sha(Path(ref['path']).parent/n)==pin,'CHECKED_SEAL_RETAINED_BYTES')
    return ref, seal, seal_source_transform()


def wiring(cfg,d,root):
    outputs={}; recipes={}
    for label in decoder.STAGES:
        script,args=decoder.arguments(label,d,outputs)
        recipes[label]=dict(script=script,arguments=args)
        # Unevaluated dependency labels, never usable proof pins or fake success.
        outputs[label]=dict(path=str(root/('decoder-'+label)),pin='UNEXECUTED')
    return dict(answer=cfg['answer_stages'],decoder=recipes,followons=cfg['followon_stages'],
        dependencies=dict(task=['answer','decoder'],paired=['task','decoder'],native_guard=['paired'],
            free_answer=['native_guard','task','decoder'],native_stream=['free_answer'],outcome=['native_stream']),
        total_scientific_stages=43,completed_reuse=cfg['completed_stages'])


def run(a):
    began=tick=time.perf_counter();a.output.mkdir(exist_ok=False)
    if a.prepare:
        cfg=contract.prepare();write(a.output/'authority.json',cfg)
        print(json.dumps(dict(pin=sha(a.output/'authority.json'))),flush=True);return
    cfg,_,d,fresh=contract.authenticate(a.authority,a.pin);before=contract.live(cfg)
    wanted=deepcopy(cfg);controls={}
    def reject(label,call,error):
        try:call()
        except (ValueError,BlockingIOError) as exc:
            need(error in str(exc),'CHECKED_PROOF_WRONG_REFUSAL:'+label);controls[label]=str(exc)
        else:raise ValueError('CHECKED_PROOF_ACCEPTED:'+label)
    for label,change,key in (
        ('drop_waiter',lambda c:c['owners'].pop('outcome'),'owners'),
        ('drop_followon',lambda c:c['followon_stages']['native_stream'].pop(),'followon_stages'),
        ('change_followon_address',lambda c:c['followon_authorities']['task'].update(path='/tmp/other'),'followon_authorities'),
        ('drop_prior_receipt',lambda c:c['completed_stages'].clear(),'completed_stages'),
        ('lower_population',lambda c:c['counts']['shared'].update(documents=91539),'counts'),
        ('truncate_generation',lambda c:c['execution'].update(length_limit=16),'execution'),
        ('select_best_proposal',lambda c:c['execution'].update(best_of_proposals=True),'execution'),
        ('weaken_equality',lambda c:c['execution'].update(numerical_equality='tolerance'),'execution'),
        ('wrong_source_job',lambda c:c.update(source_job='/tmp/old'),'source_job')):
        bad=deepcopy(cfg);change(bad);reject(label,lambda:contract.scope(bad,wanted),'CHECKED_EXEC_SCOPE:'+key)
    for script in ('checked_pipeline.py','checked_placement_program.py'):
        for mode in ('qualify','reference'):
            label=Path(script).stem+'-'+mode;dest=a.output/(label+'-refused');log=a.output/(label+'.log')
            command=[sys.executable,'-I',str(contract.REPO/'scripts/audit'/script),'--authority',str(a.authority),
                '--pin',a.pin,'--handoff',str(a.output/'missing'),'--handoff-pin','0'*64,'--output',str(dest)]
            if script=='checked_pipeline.py':command+=['--proof',str(a.output/'missing'),'--proof-pin','0'*64]
            command+=['--placement-mode' if script=='checked_pipeline.py' else '--mode',mode]
            with log.open('xb') as stream:status=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT).returncode
            need(status!=0 and 'CHECKED_EXEC_LIVE_PREDECESSOR' in log.read_text() and not dest.exists(),
                 'CHECKED_PROOF_LIVE_LAUNCH');controls[label]='CHECKED_EXEC_LIVE_PREDECESSOR'
    # The live task waiter actually holds this lock; do not create another queue.
    group=followons.Group(a.output,'task',cfg['code'],a.pin,fresh,{})
    def lock_probe():
        with group.own():raise ValueError('CHECKED_PROOF_UNEXPECTED_OWNER')
    reject('live_followon_lock',lock_probe,'Resource temporarily unavailable')
    need(not group.root.exists(),'CHECKED_PROOF_DUPLICATE_QUEUE')
    source=followons.read(task.SOURCE)
    m=followons.task_request(cfg['code'],a.pin,source,source,None,full=False)
    for label,change,error in (
        ('different_proof_runtime',lambda s:s.update(runtime={}), 'CHECKED_TASK_PROOF_SOURCE'),
        ('empty_proof_plan',lambda s:s.update(plan={}), 'CHECKED_TASK_PROOF_SOURCE')):
        bad=deepcopy(source);change(bad)
        reject(label,lambda:followons.task_request(cfg['code'],a.pin,source,bad,None,full=False),error)
    reject('missing_full_handoff',lambda:followons.task_request(cfg['code'],a.pin,source,source,None,full=True),'CHECKED_TASK_HANDOFF_REQUIRED')
    reject('small_checkpoint_as_full',lambda:followons.task_request(cfg['code'],a.pin,source,source,{'unexecuted':True},full=True),
           'TASK_DEVICE_FULL_POLICY')
    write(a.output/'request.json',m);request=sha(a.output/'request.json')
    plan=wiring(cfg,d,a.output);write(a.output/'wiring.json',plan)
    seal_ref,seal,transforms=retained_seal(cfg)
    phases=dict(authenticate_controls_and_retained_proof=time.perf_counter()-tick);tick=time.perf_counter()
    args=['--request',str(a.output/'request.json'),'--pin',request]
    inspected=worker.execute('inspect',['--inspect',*args],a.output/'inspect')
    produced=worker.execute('cpu',['--cpu-proof',*args],a.output/'cpu')
    scored=worker.execute('score',['--score',*args,'--generated',produced['path'],'--generated-pin',produced['pin']],a.output/'score')
    phases['real_request_workers']=time.perf_counter()-tick;tick=time.perf_counter()
    cold=worker.compare(dict(path=str(worker.BASELINE/'report.json'),pin=worker.BASELINE_PIN),produced)
    need(cold==dict(cases=3,trajectories=56,events=600,ends=0,refusals=56,all_events_exact=True),'CHECKED_PROOF_REAL_TRACES')
    fresh();after=contract.live(cfg)
    phases['readback_and_final_state']=time.perf_counter()-tick
    result=dict(complete=True,authority=a.pin,code=cfg['code'],request=request,controls=controls,
        outputs=[inspected,produced,scored],cold=cold,live_launch_refused=True,
        seal_branch_proof=seal,retained_seal_proof=seal_ref,seal_source_transform=transforms,
        answer_stages=cfg['answer_stages'],decoder_stages=cfg['decoder_stages'],followon_stages=cfg['followon_stages'],
        wiring=sha(a.output/'wiring.json'),before=before,after=after,process_signals=0,gpu_used=False,
        cuda_qualification_executed=False,full_followons_executed=False,retirement_performed=False,
        seconds=time.perf_counter()-began,phases=phases,
        files={str(p.relative_to(a.output)):sha(p) for p in a.output.rglob('*') if p.is_file()},acceptance='author-checked')
    write(a.output/'report.json',result);print(json.dumps(dict(pin=sha(a.output/'report.json'),seconds=result['seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true')
    for n in ('authority','output'):p.add_argument('--'+n,type=Path)
    p.add_argument('--pin');a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(e)))
        raise
