"""Execute new owner/wiring controls and bind unchanged, retained real task evidence."""
import argparse
from copy import deepcopy
import fcntl
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import past_pipeline_contract as contract
from audit import checked_pipeline_proof as previous
from audit import checked_pipeline_followons as followons
from audit import task_transfer_contract as task
from audit import task_transfer_proof as worker
from audit.surface_device_queue import need,sha,write

wiring = previous.wiring


def seal_source_transform():
    result=previous.seal_source_transform();root=contract.REPO/'scripts/audit'
    for stem in ('pipeline','pipeline_seal','pipeline_seal_readback','pipeline_retirement'):
        text=(root/('checked_'+stem+'.py')).read_text()
        for a,b in (('checked_pipeline_contract','past_pipeline_contract'),
                    ('checked_pipeline_retirement','past_pipeline_retirement'),
                    ('checked_pipeline_seal','past_pipeline_seal'),
                    ('checked_placement_program','past_placement_program'),
                    ('CHECKED_PIPELINE_','PAST_PIPELINE_'),
                    ('checked-complete-pipeline-retirement-v1','past-complete-pipeline-retirement-v1')):
            text=text.replace(a,b)
        if stem=='pipeline_seal_readback': text=text.replace('nine-owner','three-owner').replace("len(m['owners'])==9","len(m['owners'])==3")
        if stem=='pipeline_retirement':text=text.replace('Nine-owner','Three-owner')
        name='past_'+stem+'.py'
        need((root/name).read_text()==text,'PAST_PIPELINE_ALGORITHM_CHANGED:'+stem);result[name]=sha(root/name)
    return result


def retained(cfg):
    back=contract.read(cfg['retained_proof']);old=contract.read(back['source'])
    need(back['complete'] and back['cold_readback_exact'] and back['all_metrics_exact'] and back['cases']==3
         and back['authority']==contract.PARENT['pin'] and back['previous']==back['source']['pin']
         and old['complete'] and old['authority']==back['authority'] and old['code']==back['code']
         and old['seal_branch_proof']==back['seal_branch_proof'] and old['cold']==back['cold'],
         'PAST_PIPELINE_RETAINED_TASK')
    for ref,value in ((cfg['retained_proof'],back),(back['source'],old)):
        for rel,h in value['files'].items():need(sha(Path(ref['path']).parent/rel)==h,'PAST_PIPELINE_RETAINED_BYTES')
    for name,h in old['code'].items():need(cfg['code'].get(name)==h,'PAST_PIPELINE_RETAINED_WORKER_CHANGED')
    seal=back['seal_branch_proof']
    need(seal['complete'] and seal['roles']==['completed','partial','fresh']
         and seal['predictor_forwards']==0 and not seal['gpu_used'],'PAST_PIPELINE_RETAINED_SEAL')
    return back,old


def request(cfg,pin):
    source=followons.read(task.SOURCE)
    return followons.task_request(cfg['code'],pin,source,source,None,full=False)


def scientific_request(m):
    value=deepcopy(m);value.pop('code')
    for k in ('successor','code'):value['authority'].pop(k)
    return value


def task_readback(cfg,pin):
    back,old=retained(cfg);root=Path(back['source']['path']).parent
    actual=task.read(root/'request.json',old['request']);new=request(cfg,pin)
    need(scientific_request(actual)==scientific_request(new),'PAST_PIPELINE_REQUEST_SCIENTIFIC_INPUTS')
    outputs={r['label']:r for r in old['outputs']}
    need(set(outputs)=={'inspect','cpu','score'},'PAST_PIPELINE_RETAINED_OUTPUTS')
    for name,ref in outputs.items():
        need(Path(ref['path'])==root/name/'report.json' and task.read(ref['path'],ref['pin'])['request']==old['request'],
             'PAST_PIPELINE_RETAINED_REQUEST_LINK')
    cold=worker.compare(dict(path=str(worker.BASELINE/'report.json'),pin=worker.BASELINE_PIN),outputs['cpu'])
    need(cold==old['cold']==back['cold'],'PAST_PIPELINE_RETAINED_TRACES')
    a=task.read(worker.BASE_SCORE/'report.json',worker.BASE_SCORE_PIN)
    b=task.read(outputs['score']['path'],outputs['score']['pin']);count=0
    for x,y in zip(a['cases'],b['cases'],strict=True):
        left=task.read(worker.BASE_SCORE/x['path'],x['pin']);right=task.read(root/'score'/y['path'],y['pin'])
        for v in (left,right):
            for arm in v['arms']:arm.pop('trace')
        need(left==right,'PAST_PIPELINE_RETAINED_METRICS');count+=1
    need(count==3,'PAST_PIPELINE_RETAINED_CASE_COUNT')
    return dict(cold=cold,cases=count,all_metrics_exact=True,retained_execution=True,
        newly_executed_tasks=0,scientific_inputs_exact=True,source=cfg['retained_proof'],
        producer=back['source'],original_request=old['request'],seal=back['seal_branch_proof'])


def run(a):
    began=tick=time.perf_counter();a.output.mkdir(exist_ok=False)
    if a.prepare:
        cfg=contract.prepare();write(a.output/'authority.json',cfg)
        print(json.dumps(dict(pin=sha(a.output/'authority.json'),sources=len(cfg['code']))),flush=True);return
    cfg,_,d,fresh=contract.authenticate(a.authority,a.pin);before=contract.live(cfg);protected=contract.protected(cfg)
    need('torch' not in sys.modules,'PAST_PIPELINE_PROOF_EARLY_MODEL_IMPORT')
    wanted=deepcopy(cfg);controls={}
    def reject(label,call,error):
        try:call()
        except (ValueError,BlockingIOError) as exc:
            need(error in str(exc),'PAST_PIPELINE_WRONG_REFUSAL:'+label);controls[label]=str(exc)
        else:raise ValueError('PAST_PIPELINE_ACCEPTED:'+label)
    for label,change,key in (
        ('drop_worker',lambda c:c['owners'].pop('worker'),'owners'),
        ('drop_followon',lambda c:c['followon_stages']['native_stream'].pop(),'followon_stages'),
        ('wrong_followon',lambda c:c['followon_authorities']['task'].update(path='/tmp/other'),'followon_authorities'),
        ('drop_receipt',lambda c:c['completed_stages'].clear(),'completed_stages'),
        ('lower_population',lambda c:c['counts']['shared'].update(documents=91539),'counts'),
        ('truncate',lambda c:c['execution'].update(length_limit=16),'execution'),
        ('best_proposal',lambda c:c['execution'].update(best_of_proposals=True),'execution'),
        ('tolerance',lambda c:c['execution'].update(numerical_equality='tolerance'),'execution'),
        ('cpu_execution',lambda c:c['execution'].update(device='cpu'),'execution'),
        ('wrong_source',lambda c:c.update(source_job='/tmp/old'),'source_job'),
        ('wrong_order',lambda c:c['stop_order'].reverse(),'stop_order'),
        ('wrong_device_proof',lambda c:c['candidate_qualifications']['device_cold'].update(pin='0'*64),'candidate_qualifications'),
        ('wrong_continuation',lambda c:c['candidate_qualifications']['match'].update(pin='0'*64),'candidate_qualifications')):
        bad=deepcopy(cfg);change(bad);reject(label,lambda:contract.scope(bad,wanted),'PAST_PIPELINE_SCOPE:'+key)
    for script in ('past_pipeline.py','past_placement_program.py'):
        for mode in ('qualify','reference'):
            label=Path(script).stem+'-'+mode;dest=a.output/(label+'-refused');log=a.output/(label+'.log')
            args=[sys.executable,'-I',str(contract.REPO/'scripts/audit'/script),'--authority',str(a.authority),
                '--pin',a.pin,'--handoff',str(a.output/'missing'),'--handoff-pin','0'*64,'--output',str(dest)]
            if script=='past_pipeline.py':args+=['--proof',str(a.output/'missing'),'--proof-pin','0'*64]
            args+=['--placement-mode' if script=='past_pipeline.py' else '--mode',mode]
            with log.open('xb') as f:status=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT).returncode
            need(status!=0 and 'PAST_PIPELINE_LIVE_PREDECESSOR' in log.read_text() and not dest.exists(),
                 'PAST_PIPELINE_LIVE_LAUNCH');controls[label]='PAST_PIPELINE_LIVE_PREDECESSOR'
    def lock_probe():
        with (contract.REPO/'.lease/legal-answer-successor').open('r+') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise ValueError('PAST_PIPELINE_UNEXPECTED_FREE_COORDINATOR_LOCK')
    reject('live_coordinator_lock',lock_probe,'Resource temporarily unavailable')
    source=followons.read(task.SOURCE)
    reject('missing_full_handoff',lambda:followons.task_request(cfg['code'],a.pin,source,source,None,full=True),
           'CHECKED_TASK_HANDOFF_REQUIRED')
    reject('small_as_full',lambda:followons.task_request(cfg['code'],a.pin,source,source,{'unexecuted':True},full=True),
           'TASK_DEVICE_FULL_POLICY')
    write(a.output/'request.json',request(cfg,a.pin));write(a.output/'wiring.json',wiring(cfg,d,a.output))
    transforms=seal_source_transform();phases=dict(authority_and_actual_controls=time.perf_counter()-tick);tick=time.perf_counter()
    traces=task_readback(cfg,a.pin);phases['retained_trace_and_metric_readback']=time.perf_counter()-tick;tick=time.perf_counter()
    fresh();after=contract.live(cfg);protected_after=contract.protected(cfg)
    phases['final_state']=time.perf_counter()-tick
    r=dict(complete=True,authority=a.pin,code=cfg['code'],request=sha(a.output/'request.json'),
        wiring=sha(a.output/'wiring.json'),controls=controls,live_launch_refused=True,
        retained=traces,retained_execution=True,newly_executed_tasks=0,seal_branch_proof=traces['seal'],
        seal_source_transform=transforms,answer_stages=cfg['answer_stages'],decoder_stages=cfg['decoder_stages'],
        followon_stages=cfg['followon_stages'],before=before,after=after,protected_before=protected,protected_after=protected_after,
        process_signals=0,gpu_used=False,cuda_qualification_executed=False,full_followons_executed=False,retirement_performed=False,
        phases=phases,seconds=time.perf_counter()-began,
        files={str(p.relative_to(a.output)):sha(p) for p in a.output.rglob('*') if p.is_file()},acceptance='author-checked')
    write(a.output/'report.json',r);print(json.dumps(dict(pin=sha(a.output/'report.json'),seconds=r['seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--prepare',action='store_true')
    for n in ('authority','output'):p.add_argument('--'+n,type=Path)
    p.add_argument('--pin');a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(e)))
        raise
