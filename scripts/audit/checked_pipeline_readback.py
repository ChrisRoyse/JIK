"""Separate request reconstruction, exact task trace/score and code readback."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import checked_pipeline_contract as contract
from audit import checked_pipeline_proof as proof
from audit import task_transfer_contract as task
from audit import task_transfer_proof as worker
from audit.surface_device_queue import need,sha,write


def run(a):
    began=time.perf_counter();a.output.mkdir(exist_ok=False)
    r=contract.read(dict(path=str(a.input/'report.json'),pin=a.pin))
    cfg,_,d,fresh=contract.authenticate(a.authority,a.authority_pin)
    need(r['complete'] and r['authority']==a.authority_pin and r['code']==cfg['code'],'CHECKED_BACK_SOURCE')
    before=contract.live(cfg)
    for n,pin in r['files'].items():need(sha(a.input/n)==pin,'CHECKED_BACK_PHYSICAL_SOURCE')
    source=task.read(**task.SOURCE);m=task.read(a.input/'request.json',r['request'])
    expected={k:deepcopy(source[k]) for k in ('runtime','checkpoints','intervention')}
    expected.update(schema='task-answer-device-request-v1',code=cfg['code'],pack=source['pack'],plan=source['plan'],
        plan_pin=source['plan_pin'],ordinals=source['ordinals'],device='cpu',full_training=False,
        authority=dict(source['authority'],successor=a.authority_pin,handoff=None,scope='CPU_device_handoff_mechanics',code=task.sha_json(cfg['code'])))
    need(m==expected,'CHECKED_BACK_REQUEST')
    need(task.read(a.input/'wiring.json',r['wiring'])==proof.wiring(cfg,d,a.input),'CHECKED_BACK_WIRING')
    need(proof.seal_source_transform()==r['seal_source_transform'],'CHECKED_BACK_SEAL_TRANSFORM')
    outputs={v['label']:v for v in r['outputs']};need(set(outputs)=={'inspect','cpu','score'},'CHECKED_BACK_WORKERS')
    for name,ref in outputs.items():
        need(Path(ref['path'])==a.input/name/'report.json','CHECKED_BACK_OUTPUT_PATH')
        need(task.read(ref['path'],ref['pin'])['request']==r['request'],'CHECKED_BACK_OUTPUT_REQUEST')
    cold=worker.compare(dict(path=str(worker.BASELINE/'report.json'),pin=worker.BASELINE_PIN),outputs['cpu'])
    need(cold==r['cold'],'CHECKED_BACK_TRACES')
    old=task.read(worker.BASE_SCORE/'report.json',worker.BASE_SCORE_PIN)
    scored=task.read(outputs['score']['path'],outputs['score']['pin']);checked=0
    for x,y in zip(old['cases'],scored['cases'],strict=True):
        aa=task.read(worker.BASE_SCORE/x['path'],x['pin']);bb=task.read(a.input/'score'/y['path'],y['pin'])
        for value in (aa,bb):
            for arm in value['arms']:arm.pop('trace')
        need(aa==bb,'CHECKED_BACK_METRICS');checked+=1
    fresh();after=contract.live(cfg)
    need({v['pid']:v['starttime'] for v in before}=={v['pid']:v['starttime'] for v in after},'CHECKED_BACK_OWNERS')
    result=dict(complete=True,previous=a.pin,authority=a.authority_pin,code=cfg['code'],cold_readback_exact=True,
        source=dict(path=str(a.input/'report.json'),pin=a.pin),request_reconstructed=True,all_metrics_exact=True,
        cases=checked,cold=cold,live_launch_refused=r['live_launch_refused'],controls=r['controls'],
        seal_branch_proof=r['seal_branch_proof'],retained_seal_proof=r['retained_seal_proof'],
        seal_source_transform=r['seal_source_transform'],answer_stages=cfg['answer_stages'],decoder_stages=cfg['decoder_stages'],
        followon_stages=cfg['followon_stages'],before=before,after=after,process_signals=0,gpu_used=False,
        full_followons_executed=False,retirement_performed=False,
        files={},seconds=time.perf_counter()-began,acceptance='author-checked')
    write(a.output/'report.json',result);print(json.dumps(dict(pin=sha(a.output/'report.json'),seconds=result['seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('input','authority','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--authority-pin',required=True);a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(e)))
        raise
