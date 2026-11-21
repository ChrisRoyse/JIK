"""Qualify replay on the actual GPU, preserving the original experiment report."""
import argparse
import math
import os
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from audit import replayed_pipeline_contract as contract
from audit.legal_answer_successor import Children, paired_args
from audit.surface_device_queue import identity, need, sha, write


def choose(first,cold,pin,timings):
    need(first['schema']=='replayed-energy-device-v1' and cold['schema']=='replayed-energy-device-cold-v1'
         and first['complete'] and cold['complete'] and first['device']==cold['device']=='cuda'
         and first['cuda_producer_exact'] and cold['gpu_qualified'] and first['all_exact'] and cold['all_exact']
         and cold['source_pin']==pin and first['code']==cold['code'] and first['source_state']==cold['source_state']
         and first['executed_updates']==30 and cold['replayed_updates']==120 and cold['restart_count']==6,
         'REPLAYED_PLACEMENT_CUDA_PROOF')
    speeds={}
    for name,v in cold['speed'].items():
        rows=[r for r in timings if r['architecture']==name]
        need(len(rows)==8 and {(r['arm'],r['repetition']) for r in rows}==
             {(arm,k) for arm in ('reference','candidate') for k in range(4)},'REPLAYED_PLACEMENT_TIMING_ROWS')
        for arm in ('reference','candidate'):
            selected=[r for r in rows if r['arm']==arm]
            need([r['total'] for r in selected if not r['warmup']]==v[arm]
                 and all(r['warmup']==(r['repetition']==0) and r['total']==sum(r['seconds'])
                         and all(math.isfinite(t) and t>0 for t in r['seconds']) for r in selected),
                 'REPLAYED_PLACEMENT_TIMING_TOTAL')
        need(v['candidate_recaptures']==[0,0,0], 'REPLAYED_PLACEMENT_RECAPTURE')
        speeds[name]=dict(reference=statistics.median(v['reference']),candidate=statistics.median(v['candidate']),
            reference_total=sum(r['total'] for r in rows if r['arm']=='reference'),
            candidate_total=sum(r['total'] for r in rows if r['arm']=='candidate'))
    need(set(speeds)=={'shared','own_slot','whole_proposals'}
         and all(v[k]>0 for v in speeds.values() for k in ('reference','candidate')),'REPLAYED_PLACEMENT_TIMING')
    benefit=all(v['candidate']<v['reference'] and v['candidate_total']<v['reference_total'] for v in speeds.values())
    return dict(implementation='replayed_energy' if benefit else 'checked_energy',
        reason='exact_and_faster_on_each_structure' if benefit else 'candidate_has_no_uniform_measured_gain',
        candidate_promoted=benefit,per_architecture_median_seconds=speeds,cuda_equivalence=True,
        capture_cost_included=True,scope='same_5_documents_66_targets')


def experiment_ref(ref,code):
    """Only this authenticated inner report may enter the existing scientific stages."""
    inputs=contract.Inputs();root=Path(ref['path'])
    outer=inputs.read(dict(path=str(root/'report.json'),pin=ref['pin']))
    need(outer.get('schema')=='replayed-continuation-v1' and outer['complete']
         and outer['implementation']=='replayed_energy' and outer['code']==code,
         'REPLAYED_PLACEMENT_OUTER_REPORT')
    inner_ref=outer['experiment'];inner_root=Path(inner_ref['path'])
    need(inner_root==root/'experiment','REPLAYED_PLACEMENT_REPORT_PATH')
    inner=inputs.read(dict(path=str(inner_root/'report.json'),pin=inner_ref['pin']))
    need(inner['complete'] and inner['execution']['code']==code
         and inner['execution']['implementation']=='checked_energy' and inner['results_pin']==outer['results_pin'],
         'REPLAYED_PLACEMENT_INNER_REPORT')
    inputs.physical(root,outer['files']);inputs.fresh()
    return inner_ref


def reference_args(cfg):
    cpu=cfg['reference_cpu_qualification']
    args=['--root',str(contract.ROOT),'--implementation','checked_energy',
          *paired_args('cpu-qualification',dict(path=str(Path(cpu['path']).parent),pin=cpu['pin']))]
    for name,ref in cfg['reference_proofs'].items(): args+=paired_args(name,ref)
    return args


def run(a):
    began=time.perf_counter();cfg,_,_,fresh=contract.authenticate(a.authority,a.pin)
    contract.terminal(cfg)
    from audit.replayed_pipeline_retirement import handoff
    retired=handoff(cfg,a.pin,a.handoff,a.handoff_pin)
    need('torch' not in sys.modules,'REPLAYED_PLACEMENT_EARLY_MODEL_IMPORT')
    a.output.mkdir(exist_ok=False)
    write(a.output/'launch.json',dict(pid=os.getpid(),starttime=identity(os.getpid()),authority=a.pin,
        driver_pin=sha(__file__),mode=a.mode))
    children=Children(a.output,fresh,a.owner_fd);refs={};common=['--root',str(contract.ROOT)]
    def child(label,script,args):
        ref=children.run(label,script,args,a.output/label);refs[label]=ref;return ref
    selected=dict(implementation='checked_energy',reason='explicit_reference_mode',
        candidate_promoted=False,cuda_equivalence=None)
    replay_args=None;first=cold=match=None
    if a.mode=='qualify':
        runtime=child('replay-runtime','replayed_energy_device_qualification.py',
            [*common,*paired_args('program-proof',contract.cpu_ref(cfg,'device_cold'))])
        runtime_cold=child('replay-runtime-cold','replayed_energy_device_readback.py',
            [*common,'--source',runtime['path'],'--pin',runtime['pin']])
        back=contract.read(runtime_cold,'report.json')
        timings=contract.read(dict(path=str(Path(runtime_cold['path'])/'timings.json'),pin=back['files']['timings.json']))
        selected=choose(contract.read(runtime,'report.json'),back,runtime['pin'],timings)
        if selected['implementation']=='replayed_energy':
            replay_args=[*common,*paired_args('runtime',runtime),
                *paired_args('runtime-cold',runtime_cold),*paired_args('cpu-qualification',contract.cpu_ref(cfg,'match'))]
            resume=cfg['cuda_boundary']
            first=child('resumed','replayed_continuation_training.py',
                ['--scope','small',*replay_args,*paired_args('resume',resume)])
            cold=child('cold','replayed_continuation_training.py',
                ['--scope','small',*replay_args,*paired_args('resume',resume),*paired_args('previous',first)])
            match=child('match','replayed_continuation_readback.py',
                [*common,*paired_args('original',cfg['cuda_reference']),*paired_args('candidate',first),
                 *paired_args('cold',cold),*paired_args('boundary',resume)])
            code=contract.read(contract.cpu_ref(cfg,'match'),'report.json')['code']
            child('source-readback','legal_grouped_placement_readback.py',paired_args('input',experiment_ref(first,code)))
    # A failed child raises and persists failure; it cannot become candidate success.
    # Reference execution is explicit, or follows a successful exact/no-benefit comparison.
    write(a.output/'selection.json',dict(**selected,mode=a.mode,qualification_outputs=refs))
    if selected['implementation']=='replayed_energy':
        args=[*replay_args,*paired_args('qualification',first),*paired_args('qualification-cold',cold),*paired_args('match',match)]
        script='replayed_continuation_training.py'
    else:
        args=reference_args(cfg);script='checked_energy_training.py'
    label='full-replay' if selected['implementation']=='replayed_energy' else 'full'
    full=child(label,script,['--scope','full',*args,*paired_args('resume',retired['boundary'])])
    if selected['implementation']=='replayed_energy':full=experiment_ref(full,code)
    refs['full']=full
    child('full-readback','legal_grouped_placement_readback.py',paired_args('input',full))
    fresh();write(a.output/'report.json',dict(complete=True,driver_pin=sha(__file__),authority=a.pin,
        outputs=refs,selection=selected,mode=a.mode,full_placement_compared=True,full_population_trained=False,
        scientific_admission=False,architecture_winner=False,seconds=time.perf_counter()-began,acceptance='author-checked'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('authority','handoff','output'):p.add_argument('--'+n,type=Path,required=True)
    for n in ('pin','handoff-pin'):p.add_argument('--'+n,required=True)
    p.add_argument('--mode',choices=('qualify','reference'),default='qualify');p.add_argument('--owner-fd',type=int)
    a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(e),mode=a.mode))
        raise
