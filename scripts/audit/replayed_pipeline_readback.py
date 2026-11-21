"""Independent new authority/request reconstruction and retained task-byte readback."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import replayed_pipeline_contract as contract
from audit import replayed_pipeline_proof as proof
from audit import task_transfer_contract as task
from audit.surface_device_queue import need,sha,write


def run(a):
    began=time.perf_counter();a.output.mkdir(exist_ok=False)
    r=contract.read(dict(path=str(a.input/'report.json'),pin=a.pin))
    cfg,_,d,fresh=contract.authenticate(a.authority,a.authority_pin)
    need(r['complete'] and r['authority']==a.authority_pin and r['code']==cfg['code'],'REPLAYED_PIPELINE_BACK_SOURCE')
    before=contract.live(cfg)
    for rel,h in r['files'].items():need(sha(a.input/rel)==h,'REPLAYED_PIPELINE_BACK_BYTES')
    source=task.read(**task.SOURCE);actual=task.read(a.input/'request.json',r['request'])
    expected={k:deepcopy(source[k]) for k in ('runtime','checkpoints','intervention')}
    expected.update(schema='task-answer-device-request-v1',code=cfg['code'],pack=source['pack'],plan=source['plan'],
        plan_pin=source['plan_pin'],ordinals=source['ordinals'],device='cpu',full_training=False,
        authority=dict(source['authority'],successor=a.authority_pin,handoff=None,
            scope='CPU_device_handoff_mechanics',code=task.sha_json(cfg['code'])))
    need(actual==expected,'REPLAYED_PIPELINE_BACK_REQUEST')
    need(task.read(a.input/'wiring.json',r['wiring'])==proof.wiring(cfg,d,a.input),'REPLAYED_PIPELINE_BACK_WIRING')
    need(proof.seal_source_transform()==r['seal_source_transform'],'REPLAYED_PIPELINE_BACK_ALGORITHMS')
    routes=proof.routing(cfg)
    need(routes==r['report_routing'] and not routes['torch_imported'],'REPLAYED_PIPELINE_BACK_REPORT_ROUTING')
    traces=proof.task_readback(cfg,a.authority_pin)
    need(traces==r['retained'] and r['retained_execution'] and r['newly_executed_tasks']==0,'REPLAYED_PIPELINE_BACK_RETAINED')
    fresh();after=contract.live(cfg)
    need({v['pid']:v['starttime'] for v in before}=={v['pid']:v['starttime'] for v in after},'REPLAYED_PIPELINE_BACK_OWNERS')
    result=dict(complete=True,previous=a.pin,source=dict(path=str(a.input/'report.json'),pin=a.pin),
        authority=a.authority_pin,code=cfg['code'],cold_readback_exact=True,request_reconstructed=True,
        all_metrics_exact=traces['all_metrics_exact'],cases=traces['cases'],retained_execution=True,newly_executed_tasks=0,
        retained=traces,live_launch_refused=r['live_launch_refused'],controls=r['controls'],
        seal_branch_proof=r['seal_branch_proof'],seal_source_transform=r['seal_source_transform'],report_routing=routes,
        answer_stages=cfg['answer_stages'],decoder_stages=cfg['decoder_stages'],followon_stages=cfg['followon_stages'],
        before=before,after=after,process_signals=0,gpu_used=False,full_followons_executed=False,retirement_performed=False,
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
