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
from audit import replayed_pipeline_contract as contract
from audit import past_pipeline_proof as previous
from audit import replayed_placement_program as placement
from audit import checked_pipeline_followons as followons
from audit import task_transfer_contract as task
from audit import task_transfer_proof as worker
from audit.surface_device_queue import need,sha,write

wiring = previous.wiring


def seal_source_transform():
    result=previous.seal_source_transform();root=contract.REPO/'scripts/audit'
    for stem in ('pipeline','pipeline_seal','pipeline_seal_readback','pipeline_retirement'):
        text=(root/('past_'+stem+'.py')).read_text()
        for a,b in (('past_pipeline_contract','replayed_pipeline_contract'),
                    ('past_pipeline_retirement','replayed_pipeline_retirement'),
                    ('past_pipeline_seal','replayed_pipeline_seal'),
                    ('past_placement_program','replayed_placement_program'),
                    ('PAST_PIPELINE_','REPLAYED_PIPELINE_'),
                    ('past-complete-pipeline-retirement-v1','replayed-complete-pipeline-retirement-v1')):
            text=text.replace(a,b)
        name='replayed_'+stem+'.py'
        need((root/name).read_text()==text,'REPLAYED_PIPELINE_ALGORITHM_CHANGED:'+stem);result[name]=sha(root/name)
    return result


def retained(cfg):
    back=contract.read(cfg['retained_proof']);old=contract.read(back['source'])
    need(back['complete'] and back['cold_readback_exact'] and back['all_metrics_exact'] and back['cases']==3
         and back['authority']==contract.PARENT['pin'] and back['previous']==back['source']['pin']
         and old['complete'] and old['authority']==back['authority'] and old['code']==back['code']
         and old['seal_branch_proof']==back['seal_branch_proof'] and old['retained']==back['retained'],
         'REPLAYED_PIPELINE_RETAINED_TASK')
    for ref,value in ((cfg['retained_proof'],back),(back['source'],old)):
        for rel,h in value['files'].items():need(sha(Path(ref['path']).parent/rel)==h,'REPLAYED_PIPELINE_RETAINED_BYTES')
    for name,h in old['code'].items():need(cfg['code'].get(name)==h,'REPLAYED_PIPELINE_RETAINED_WORKER_CHANGED')
    seal=back['seal_branch_proof']
    need(seal['complete'] and seal['roles']==['completed','partial','fresh']
         and seal['predictor_forwards']==0 and not seal['gpu_used'],'REPLAYED_PIPELINE_RETAINED_SEAL')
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
    need(scientific_request(actual)==scientific_request(new),'REPLAYED_PIPELINE_REQUEST_SCIENTIFIC_INPUTS')
    # Recount the original retained real traces; no task or neural forward is repeated.
    parent=contract.read(contract.PARENT)
    trace=previous.task_readback(parent,contract.PARENT['pin'])
    need(trace==old['retained']==back['retained'],'REPLAYED_PIPELINE_RETAINED_TRACES')
    return dict(cold=trace['cold'],cases=trace['cases'],all_metrics_exact=True,retained_execution=True,
        newly_executed_tasks=0,scientific_inputs_exact=True,source=cfg['retained_proof'],
        producer=back['source'],original_request=old['request'],seal=back['seal_branch_proof'])


def routing(cfg):
    ref=contract.cpu_ref(cfg,'continuation');outer=contract.read(ref,'report.json')
    inner=placement.experiment_ref(ref,outer['code'])
    need(inner==outer['experiment'] and inner['path']!=ref['path'],'REPLAYED_PIPELINE_REPORT_ROUTING')
    # Exercise original downstream locator on the authenticated full-report shape.
    inner_report=contract.read(inner,'report.json')
    need(inner_report['results_pin']==outer['results_pin'],'REPLAYED_PIPELINE_REPORT_RESULTS')
    controls={}
    for name,call,expected in (
        ('inner_as_outer',lambda:placement.experiment_ref(inner,outer['code']),'REPLAYED_PLACEMENT_OUTER_REPORT'),
        ('wrong_code',lambda:placement.experiment_ref(ref,{}),'REPLAYED_PLACEMENT_OUTER_REPORT'),
        ('cpu_as_cuda',lambda:placement.choose(contract.read(contract.cpu_ref(cfg,'device'),'report.json'),
            contract.read(contract.cpu_ref(cfg,'device_cold'),'report.json'),contract.CPU['device'][1],[]),
            'REPLAYED_PLACEMENT_CUDA_PROOF')):
        try:call()
        except ValueError as e:
            need(expected in str(e),'REPLAYED_PIPELINE_ROUTING_REFUSAL');controls[name]=str(e)
        else:raise ValueError('REPLAYED_PIPELINE_ROUTING_ACCEPTED:'+name)
    return dict(outer=ref,inner=inner,results=outer['results_pin'],controls=controls,
        device_proof_required=True,torch_imported='torch' in sys.modules)


def run(a):
    began=tick=time.perf_counter();a.output.mkdir(exist_ok=False)
    if a.prepare:
        cfg=contract.prepare();write(a.output/'authority.json',cfg)
        print(json.dumps(dict(pin=sha(a.output/'authority.json'),sources=len(cfg['code']))),flush=True);return
    cfg,_,d,fresh=contract.authenticate(a.authority,a.pin);before=contract.live(cfg);protected=contract.protected(cfg)
    need('torch' not in sys.modules,'REPLAYED_PIPELINE_PROOF_EARLY_MODEL_IMPORT')
    wanted=deepcopy(cfg);controls={}
    def reject(label,call,error):
        try:call()
        except (ValueError,BlockingIOError) as exc:
            need(error in str(exc),'REPLAYED_PIPELINE_WRONG_REFUSAL:'+label);controls[label]=str(exc)
        else:raise ValueError('REPLAYED_PIPELINE_ACCEPTED:'+label)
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
        bad=deepcopy(cfg);change(bad);reject(label,lambda:contract.scope(bad,wanted),'REPLAYED_PIPELINE_SCOPE:'+key)
    for script in ('replayed_pipeline.py','replayed_placement_program.py'):
        for mode in ('qualify','reference'):
            label=Path(script).stem+'-'+mode;dest=a.output/(label+'-refused');log=a.output/(label+'.log')
            args=[sys.executable,'-I',str(contract.REPO/'scripts/audit'/script),'--authority',str(a.authority),
                '--pin',a.pin,'--handoff',str(a.output/'missing'),'--handoff-pin','0'*64,'--output',str(dest)]
            if script=='replayed_pipeline.py':args+=['--proof',str(a.output/'missing'),'--proof-pin','0'*64]
            args+=['--placement-mode' if script=='replayed_pipeline.py' else '--mode',mode]
            with log.open('xb') as f:status=subprocess.run(args,stdout=f,stderr=subprocess.STDOUT).returncode
            need(status!=0 and 'REPLAYED_PIPELINE_LIVE_PREDECESSOR' in log.read_text() and not dest.exists(),
                 'REPLAYED_PIPELINE_LIVE_LAUNCH');controls[label]='REPLAYED_PIPELINE_LIVE_PREDECESSOR'
    def lock_probe():
        with (contract.REPO/'.lease/legal-answer-successor').open('r+') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            raise ValueError('REPLAYED_PIPELINE_UNEXPECTED_FREE_COORDINATOR_LOCK')
    reject('live_coordinator_lock',lock_probe,'Resource temporarily unavailable')
    source=followons.read(task.SOURCE)
    reject('missing_full_handoff',lambda:followons.task_request(cfg['code'],a.pin,source,source,None,full=True),
           'CHECKED_TASK_HANDOFF_REQUIRED')
    reject('small_as_full',lambda:followons.task_request(cfg['code'],a.pin,source,source,{'unexecuted':True},full=True),
           'TASK_DEVICE_FULL_POLICY')
    write(a.output/'request.json',request(cfg,a.pin));write(a.output/'wiring.json',wiring(cfg,d,a.output))
    routes=routing(cfg);need(not routes['torch_imported'],'REPLAYED_PIPELINE_ROUTING_EARLY_MODEL')
    transforms=seal_source_transform();phases=dict(authority_and_actual_controls=time.perf_counter()-tick);tick=time.perf_counter()
    traces=task_readback(cfg,a.pin);phases['retained_trace_and_metric_readback']=time.perf_counter()-tick;tick=time.perf_counter()
    fresh();after=contract.live(cfg);protected_after=contract.protected(cfg)
    phases['final_state']=time.perf_counter()-tick
    r=dict(complete=True,authority=a.pin,code=cfg['code'],request=sha(a.output/'request.json'),
        wiring=sha(a.output/'wiring.json'),controls=controls,live_launch_refused=True,
        retained=traces,retained_execution=True,newly_executed_tasks=0,seal_branch_proof=traces['seal'],
        seal_source_transform=transforms,report_routing=routes,answer_stages=cfg['answer_stages'],decoder_stages=cfg['decoder_stages'],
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
