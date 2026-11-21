"""Cold readback of the terminal seal, with checkpoint/owner/tail refusals."""
import argparse
from copy import deepcopy
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit import terminal_recovery_contract as contract
from audit.answer_refresh_seal_readback import inspect
from claims.process_conditions import write_committed
from model import placement_resume_publication as publication
from model.legal_placement_resume import recount
from model.placement_resume_tail import Replay
from text.constellation_corpus import file_sha,need


def refused(action,code):
    try:action()
    except (ValueError,RuntimeError) as error:
        need(code in str(error),'TERMINAL_RECOVERY_WRONG_REFUSAL:'+str(error));return True
    raise ValueError('TERMINAL_RECOVERY_NEGATIVE_ACCEPTED:'+code)


def run(a):
    began=time.perf_counter();a.output.mkdir(exist_ok=False);torch.set_num_threads(1)
    m,census=publication.boundary(a.input,a.pin,execution=publication.code())
    need(m['recovery']==contract.evidence() and m['recovery_code']==contract.code(),
         'TERMINAL_RECOVERY_READBACK_BINDING')
    before=contract.evidence();physical=0
    for path,h in m['source_pins'].items():
        need(file_sha(path)==h,'TERMINAL_RECOVERY_ORIGINAL_BYTES');physical+=Path(path).stat().st_size
    rows={n:inspect(a.input,contract.JOB,n,b,census,m['journal_cuts'][n]) for n,b in m['branches'].items()}
    need(rows['shared']['completed'] and rows['own_slot']['completed']
         and not rows['whole_proposals']['completed'] and rows['whole_proposals']['observed_step']==88942,
         'TERMINAL_RECOVERY_READBACK_PROGRESS')
    root=a.input/'whole_proposals';saved=torch.load(root/'checkpoint-88064.pt',map_location='cpu',weights_only=True)
    zero=torch.load(root/'checkpoint-0.pt',map_location='cpu',weights_only=True)
    negative={};broken=deepcopy(saved);broken['noise_cursor']+=1
    negative['changed_noise_cursor']=refused(lambda:recount(root/'steps.jsonl',broken,zero,census),
                                            'PLACEMENT_RESUME_CHECKPOINT_CURSOR')
    broken=deepcopy(saved);state=next(iter(broken['optimizer']['state'].values()))
    state['exp_avg'].view(-1)[0]+=1
    negative['changed_adam_moment']=refused(lambda:recount(root/'steps.jsonl',broken,zero,census),
                                           'PLACEMENT_RESUME_STATE')
    owners=deepcopy(m['owners']);owners[0]['pid']=os.getpid()
    negative['live_owner']=refused(lambda:contract.terminal(owners),'TERMINAL_RECOVERY_OWNER_PRESENT')
    tail=m['branches']['whole_proposals']['tail'];bad=deepcopy(tail);bad['sha256']='0'*64
    negative['changed_tail_pin']=refused(lambda:Replay(root/'retained-tail.jsonl',bad,88064),'REPLAY_SOURCE')
    after=contract.evidence();need(before==after,'TERMINAL_RECOVERY_SOURCE_MOVED')
    need(not torch.cuda.is_initialized(),'TERMINAL_RECOVERY_READBACK_GPU')
    r=dict(complete=True,boundary=a.pin,code=contract.code(),results=rows,negative_controls=negative,
        all_checkpoint_bytes_exact=True,retained_tail_bytes_exact=True,completed_branch_bytes_exact=True,
        before=before,after=after,original_bytes=physical,gpu_used=False,optimizer_updates=0,
        seconds=time.perf_counter()-began,acceptance='author-checked',number_status='measured')
    pin=write_committed(a.output/'report.json',r)
    contract.authenticate(a.input,a.pin,a.output,pin)
    print(dict(pin=pin,results=rows,negative_controls=negative),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('input','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);a=p.parse_args()
    try:run(a)
    except BaseException as e:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=repr(e)))
        raise
