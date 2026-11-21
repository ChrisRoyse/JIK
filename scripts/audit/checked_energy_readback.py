"""Separate disk readback and exact optimizer replay for the energy-check candidate."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path[:0]=[str(Path(__file__).resolve().parents[1]),str(Path(__file__).resolve().parents[1]/'lens')]
import torch

from audit import checked_energy_qualification as producer
from claims.process_conditions import write_committed
from model.native_population_training import cpu, fingerprint
from text.constellation_corpus import file_sha, need


def same(a,b,path='root'):
    need(type(a) is type(b),'CHECKED_ENERGY_TYPE:'+path)
    if isinstance(a,torch.Tensor):
        need(a.shape==b.shape and a.dtype==b.dtype and
             a.detach().cpu().contiguous().numpy().tobytes()==b.detach().cpu().contiguous().numpy().tobytes(),
             'CHECKED_ENERGY_TENSOR:'+path)
    elif isinstance(a,dict):
        need(a.keys()==b.keys(),'CHECKED_ENERGY_KEYS:'+path)
        for key in a:same(a[key],b[key],path+'/'+str(key))
    elif isinstance(a,(list,tuple)):
        need(len(a)==len(b),'CHECKED_ENERGY_LENGTH:'+path)
        for i,(x,y) in enumerate(zip(a,b)):same(x,y,path+'/'+str(i))
    elif isinstance(a,float):need(a.hex()==b.hex(),'CHECKED_ENERGY_FLOAT:'+path)
    else:need(a==b,'CHECKED_ENERGY_VALUE:'+path)


def load_report(path,pin):
    need(file_sha(path/'report.json')==pin,'CHECKED_ENERGY_REPORT_PIN')
    r=json.loads((path/'report.json').read_bytes())
    need(r['schema']=='checked-energy-qualification-v1' and r['complete'] and r['device']=='cpu'
         and r['all_updates_exact'] and not r['gpu_qualified'] and not r['promoted'], 'CHECKED_ENERGY_SCOPE')
    for n,p in r['code'].items():need(file_sha(producer.REPO/n)==p,'CHECKED_ENERGY_CODE_PIN')
    for n,p in r['files'].items():need(file_sha(path/n)==p['sha256'],'CHECKED_ENERGY_FILE_PIN')
    return r


def run(a):
    started=time.perf_counter();a.output.mkdir(exist_ok=False);producer.original.configure('cpu')
    r=load_report(a.source,a.pin);report,bundle,target,items=producer.cohort.sources(a.root)
    need(r['source_state']==report['bundle_state'],'CHECKED_ENERGY_SOURCE_STATE')
    frozen=fingerprint(target.state_dict());checked={};compared=0;replayed=0;records={}
    for architecture in producer.base.ARCHITECTURES:
        reference,optimizer=producer.make(bundle,target,architecture,'reference')
        records[architecture]=[]
        for step,item in enumerate(items):
            values={}
            for arm in ('reference','candidate'):
                name=f'{architecture}-{arm}-{step+1}.pt'
                values[arm]=producer.original.checked(a.source,name,r['files'][name]);checked[name]=r['files'][name]['sha256']
            same(values['reference'],values['candidate']);compared+=1
            update,gradients,noise=producer.active.update(reference,optimizer,item,step,r['policy'],target=target)
            same(producer.original.payload(reference,optimizer,update,gradients,noise),values['reference']);replayed+=1
            if step==0:model,opt=producer.make(bundle,target,architecture,'candidate')
            else:
                previous=producer.original.checked(a.source,f'{architecture}-candidate-{step}.pt',r['files'][f'{architecture}-candidate-{step}.pt'])
                model,opt=producer.restore(bundle,target,architecture,'candidate',previous,step)
            record,gradients,noise=producer.active.update(model,opt,item,step,r['policy'],target=target)
            same(producer.original.payload(model,opt,record,gradients,noise),values['candidate']);replayed+=1
            records[architecture].append(fingerprint(values['candidate']))
        print(json.dumps(dict(architecture=architecture,paired_disk_states=5,replayed_updates=10,exact=True)),flush=True)
    scores=producer.original.checked(a.source,'scores.pt',r['files']['scores.pt'])
    for i in (0,2):
        same(scores[i]['output'],scores[i+1]['output']);same(scores[i]['gradients'],scores[i+1]['gradients'])
    negatives={}
    for name,call in (
        ('wrong_report_pin',lambda:load_report(a.source,'0'*64)),
        ('corrupted_tensor',lambda:same(torch.tensor([1.]),torch.tensor([2.]))),
        ('signed_zero',lambda:same(torch.tensor([-0.]),torch.tensor([0.]))),
    ):
        try:call()
        except ValueError as error:negatives[name]=str(error)
        else:raise AssertionError('CHECKED_ENERGY_NEGATIVE_ACCEPTED')
    # Reopen every checkpoint and source pin after real update/restart execution.
    load_report(a.source,a.pin)
    need(fingerprint(target.state_dict())==frozen and not torch.cuda.is_initialized(),'CHECKED_ENERGY_FINAL_STATE')
    result=dict(schema='checked-energy-readback-v1',complete=True,source=str(a.source),source_pin=a.pin,
        paired_states=compared,replayed_updates=replayed,records=records,files=checked,all_exact=True,
        code=r['code'],negative_controls=negatives,device='cpu',gpu_qualified=False,promoted=False,
        seconds=time.perf_counter()-started,acceptance='author-checked only')
    write_committed(a.output/'report.json',result)
    print(json.dumps(dict(pin=file_sha(a.output/'report.json'),paired_states=compared,replayed_updates=replayed,seconds=result['seconds'])),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ('root','source','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);a=p.parse_args()
    try:run(a)
    except BaseException as error:
        if a.output.exists():write_committed(a.output/'failure.json',dict(error=type(error).__name__,detail=str(error)))
        raise
