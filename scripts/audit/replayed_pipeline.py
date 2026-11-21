"""One serial successor for all 43 stages, with immutable completed-stage reuse."""
import argparse
import fcntl
import os
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import replayed_pipeline_contract as contract
from audit import checked_pipeline_followons as followons
from audit import protected_corpus_queue_contract as decoder
from audit.legal_answer_successor import Children, queue_steps
from audit.surface_device_queue import identity, need, sha, write


def run(a):
    began=time.perf_counter();cfg,old,d,fresh=contract.authenticate(a.authority,a.pin)
    contract.terminal(cfg)
    from audit.replayed_pipeline_retirement import handoff, qualifications
    handoff(cfg,a.pin,a.handoff,a.handoff_pin)
    qualifications(cfg,a.pin,a.proof,a.proof_pin)
    need('torch' not in sys.modules,'REPLAYED_PIPELINE_EARLY_MODEL_IMPORT')
    with (contract.REPO/'.lease/legal-answer-successor').open('a+') as lock,decoder.lock() as decoder_lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        a.output.mkdir(exist_ok=False)
        write(a.output/'launch.json',dict(pid=os.getpid(),starttime=identity(os.getpid()),authority=a.pin,
            driver_pin=sha(__file__),handoff=a.handoff_pin,proof=a.proof_pin,placement_mode=a.placement_mode))
        children=Children(a.output,fresh,lock.fileno());outputs={}
        common=['--authority',contract.ANSWER['path'],'--pin',contract.ANSWER['pin'],'--owner-fd',str(lock.fileno())]
        for stage in contract.answer.STAGES:
            path=a.output/f'inputs-{stage}.json';write(path,outputs);extra=['--inputs',str(path),'--inputs-pin',sha(path)]
            if stage=='prior-readback':
                saved=cfg['completed_stages'][stage]
                need(contract.read(saved['receipt'])==saved['result'],'CHECKED_COMPLETED_RECEIPT')
                ref=saved['result'];need(contract.read(ref,'report.json')['complete'],'CHECKED_COMPLETED_RESULT')
                children.event('reused',label=stage,receipt=saved['receipt'],result=ref)
            elif stage=='placement':
                ref=children.run(stage,'replayed_placement_program.py',[
                    '--authority',str(a.authority),'--pin',a.pin,'--handoff',str(a.handoff),'--handoff-pin',a.handoff_pin,
                    '--owner-fd',str(lock.fileno()),'--mode',a.placement_mode],a.output/stage)
            elif stage in ('capacity','training-readback'):
                ref=children.run(stage,'legal_answer_successor_worker.py',['--stage',stage,*common,*extra],a.output/stage)
            elif stage in ('tile','epoch','source'):
                previous={'tile':'placement','epoch':'tile','source':'epoch'}[stage]
                ref=queue_steps(children,old,stage,contract.answer.owner(Path(outputs[previous]['path'])),a.output)
            elif stage=='training':
                value=contract.read(outputs['capacity'],'report.json')
                need(value['capacity_qualified'] and not value['full_population_trained'],'REPLAYED_PIPELINE_CAPACITY')
                ref=children.run(stage,'legal_answer_source_training.py',value['arguments'],a.output/stage)
            else:ref=children.run(stage,'legal_answer_successor_evaluation.py',['--cuda',*common,*extra],a.output/stage)
            outputs[stage]=ref;write(a.output/f'completed-{stage}.json',ref)
        answer_pins=contract.answer_complete(a.output,outputs,cfg)
        write(a.output/'answer-complete.json',dict(complete=True,outputs=outputs,stages=answer_pins,
            full_population_trained=True,full_population_evaluated=True,architecture_winner=False))
        decoder_outputs={};children=Children(a.output,fresh,decoder_lock.fileno())
        for label in decoder.STAGES:
            script,args=decoder.arguments(label,d,decoder_outputs)
            ref=children.run('decoder-'+label,script,args,a.output/('decoder-'+label))
            decoder.child_scope(label,contract.read(ref,'report.json'),d,decoder_outputs)
            decoder_outputs[label]=ref;write(a.output/f'completed-decoder-{label}.json',ref)
        write(a.output/'answer-decoder-complete.json',dict(complete=True,outputs=outputs,decoder_outputs=decoder_outputs))
        # Retain main/decoder ownership until all follow-ons finish; children remain serial.
        followon=followons.run(a.output/'followons',cfg,a.pin,a.output,outputs,decoder_outputs,fresh)
        tail=contract.read(followon);fresh()
        write(a.output/'report.json',dict(complete=tail['complete'],authority=a.pin,driver_pin=sha(__file__),
            outputs=outputs,decoder_outputs=decoder_outputs,followons=followon,full_population_trained=True,
            full_population_evaluated=True,protected_decoder_complete=True,original_complete=False,
            native_status=tail['native_status'],outcome_complete=tail['outcome_complete'],
            scientific_admission=False,architecture_winner=False,capability_demonstrated=False,
            seconds=time.perf_counter()-began,acceptance='author-checked'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('authority','handoff','proof','output'):p.add_argument('--'+n,type=Path,required=True)
    for n in ('pin','handoff-pin','proof-pin'):p.add_argument('--'+n,required=True)
    p.add_argument('--placement-mode',choices=('qualify','reference'),default='qualify');a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(e)))
        raise
