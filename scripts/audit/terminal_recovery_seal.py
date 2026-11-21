"""Seal latest checkpoints and committed tails after a recorded terminal failure."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import terminal_recovery_contract as contract
from audit import legal_grouped_placement_training as original
from audit import legal_placement_resume_training as driver
from audit.answer_refresh_seal import branch
from audit.surface_device_queue import stamp
from claims.process_conditions import write_committed
from model import placement_resume_publication as publication
from model.legal_placement_resume import Census
from text.constellation_corpus import file_sha,need


def run(a):
    began=time.perf_counter();a.output.mkdir(exist_ok=False);torch.set_num_threads(1)
    recovery=contract.evidence();cfg,_,_,fresh=contract.pipeline.authenticate(contract.AUTHORITY,contract.PIN)
    need(recovery['launch']['driver_pin']==cfg['code']['audit/replayed_pipeline.py'],
         'TERMINAL_RECOVERY_ORIGINAL_DRIVER')
    (a.output/'nvidia-before.txt').write_text(subprocess.check_output(['nvidia-smi','-q'],text=True))
    kernel=subprocess.check_output(['sudo','-n','journalctl','-k','--since','2026-10-28 11:00:00 UTC',
        '--until','2026-10-28 11:20:00 UTC','--no-pager'],text=True)
    (a.output/'kernel-exception.txt').write_text('\n'.join(x for x in kernel.splitlines() if 'NVRM:' in x)+'\n')
    write_committed(a.output/'before.json',dict(recovery=recovery,code=contract.code(),time=time.time()))
    chosen={n:max(int(p.stem.split('-')[-1]) for p in (contract.JOB/n).glob('checkpoint-*.pt'))
            for n in original.runtime.original.ARCHITECTURES}
    need(chosen==dict(shared=91540,own_slot=91540,whole_proposals=88064),'TERMINAL_RECOVERY_LATEST')
    inventory={}
    for name,step in chosen.items():
        root=contract.JOB/name; paths=[root/'steps.jsonl',*root.glob('checkpoint-*.pt')]
        for stage in (('initial','final') if step==91540 else ('initial',)):
            paths.extend((root/stage).iterdir())
        inventory[name]=dict(files=len(paths),bytes=sum(p.stat().st_size for p in paths),step=step)
    write_committed(a.output/'cost-census.json',dict(branches=inventory,documents=91540,
        replay_updates=878,new_updates=2598,copy_buffer_bytes=1<<20,algorithm='linear named bytes; bounded tiles'))
    print(json.dumps(dict(stage='census',branches=inventory)),flush=True)
    value=torch.load(contract.JOB/'whole_proposals/checkpoint-88064.pt',map_location='cpu',weights_only=True)
    binding={k:v for k,v in value['binding'].items() if k!='architecture'}
    source,bundle=original.source_bundle(a.root)
    need(binding['code']==original.code(source) and binding['scope']=='full' and binding['device']=='cuda',
         'TERMINAL_RECOVERY_BINDING')
    data=original.load_data(argparse.Namespace(scope='full',root=a.root),bundle)
    census=driver.load_census(argparse.Namespace(scope='full',root=a.root),data)
    need(Census.load(torch.load(contract.JOB/'census.pt',map_location='cpu',weights_only=True)).pin==census.pin
         and binding['source']==data['binding'],'TERMINAL_RECOVERY_CENSUS')
    donor=contract.JOB/'donors.json';metadata=original.measure.metadata(data['items'])
    need(file_sha(donor)==binding['donors'] and json.loads(donor.read_bytes())==json.loads(json.dumps(
        dict(metadata=metadata,donors=original.measure.donor_plan(metadata)))),'TERMINAL_RECOVERY_DONORS')
    publication.copy_file(donor,a.output/'donors.json',binding['donors'])
    original.measure.persist(a.output/'census.pt',census.value())
    execution=publication.code();source_pins={str(donor):binding['donors']}
    for name,h in {**binding['code'],**execution,**contract.code()}.items():
        publication.copy_file(contract.pipeline.REPO/'scripts'/name,a.output/'source'/name,h)
    branches={};cuts={}
    for name,step in chosen.items():
        print(json.dumps(dict(stage='seal',branch=name,step=step)),flush=True)
        branches[name],pins,cuts[name]=branch(contract.JOB,a.output,name,step,binding,census,
                                             data['items'],data['labels'].roster)
        source_pins.update(pins)
    need(branches['whole_proposals']['tail']['records']==878
         and branches['whole_proposals']['tail']['end']['step']==88942,'TERMINAL_RECOVERY_TAIL')
    data['close']();contract.terminal(recovery['owners'])
    for name,cut in cuts.items():
        need(stamp(contract.JOB/name/'steps.jsonl')==cut['stat'],'TERMINAL_RECOVERY_JOURNAL_CHANGED')
    need(all(file_sha(p)==h for p,h in source_pins.items()),'TERMINAL_RECOVERY_SOURCE_CHANGED')
    fresh();need(not torch.cuda.is_initialized(),'TERMINAL_RECOVERY_GPU_USED')
    files={str(p.relative_to(a.output)):file_sha(p) for p in a.output.rglob('*') if p.is_file()}
    m=dict(complete=True,kind='placement-resume-boundary-v1',training_complete=False,binding=binding,
        execution=execution,census=census.pin,branches=branches,owners=recovery['owners'],
        source_job=str(contract.JOB),files=files,source_pins=source_pins,journal_cuts=cuts,
        recovery=recovery,recovery_code=contract.code(),gpu_used=False,optimizer_updates=0,
        seconds=time.perf_counter()-began,acceptance='author-checked',number_status='measured')
    pin=write_committed(a.output/'boundary.json',m)
    publication.boundary(a.output,pin,execution=execution)
    print(json.dumps(dict(pin=pin,steps=chosen,seconds=time.perf_counter()-began)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,default=contract.ROOT)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=repr(e)))
        raise
