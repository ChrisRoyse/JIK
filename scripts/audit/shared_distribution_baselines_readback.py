"""Recount conditional energy baselines from immutable sources using NumPy."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import shared_distribution_baselines as d


def first_equal(saved, actual):
    d.need(set(saved)==set(actual),'DISTRIBUTION_COLD_FIRST_COVERAGE')
    for doc,b in actual.items():
        a=saved[doc]
        d.need(all(a[k]==b[k] for k in ('uid','start','stop','side')),'DISTRIBUTION_COLD_FIRST_IDENTITY')
        d.need(set(a['frame'])==set(b['frame']) and all(d.torch.equal(a['frame'][n],v) for n,v in b['frame'].items()), 'DISTRIBUTION_COLD_FIRST_VALUES')


def numpy_score(value,current,stats,roster):
    d.check_row(value,current,stats,roster); out={}
    for n in roster:
        x=value['conditional'][0][n].numpy().astype(d.np.float64)
        y=value['target'][n].numpy().astype(d.np.float64)
        variance=y.size*float(value['variances'][n])
        a=d.np.sqrt(d.np.square(x-y).sum((1,2))/variance)
        pair=d.np.array([[d.np.sqrt(d.np.square(u-v).sum()/variance) for v in x] for u in x])
        spread=float(pair.sum()/24)
        fixed={k:float(d.np.sqrt(d.np.square(v.numpy().astype(d.np.float64)-y).sum()/variance)) for k,v in
               (('copy_current',current[n]),('train_mean',stats['centers'][n].float()[None]),('frozen',value['frozen_base'][n]))}
        out[n]=dict(model=float(a.mean())-spread,target_distance=float(a.mean()),half_pair_distance=spread,**fixed)
    return out


def compare(recorded, actual):
    d.need(set(recorded)==set(actual),'DISTRIBUTION_COLD_ROSTER'); error=0.
    for n,values in actual.items():
        d.need(set(recorded[n])==set(values),'DISTRIBUTION_COLD_METRICS')
        for k,v in values.items():
            delta=abs(recorded[n][k]-v)
            d.need(d.math.isfinite(v) and d.math.isfinite(recorded[n][k]) and delta<=1e-10,'DISTRIBUTION_COLD_SCORE')
            error=max(error,delta)
    return error


def run(a):
    began=tick=time.perf_counter(); cpu0=time.process_time(); a.output.mkdir(exist_ok=False)
    first=d.checked_json(a.source/'report.json',a.pin)
    d.need(first['schema']=='shared-distribution-baselines-v1' and first['complete'],'DISTRIBUTION_COLD_SCOPE')
    for name,pin in first['files'].items():d.need(d.sha(a.source/name)==pin,'DISTRIBUTION_COLD_FILE')
    s=d.inputs(a.root); d.need(s.pins==first['code'],'DISTRIBUTION_COLD_CODE')
    saved=d.tensor(a.source/'first-frames.pt',first['files']['first-frames.pt']); first_equal(saved,s.first)
    phases=dict(authentication_and_first_readback=time.perf_counter()-tick,read_decode=0.,numpy_score_and_compare=0.)
    total=d.Totals(s.roster,d.prior.Dyadic); previous={}; bytes_read=0; error=0.; controls={}
    with (a.source/'rows.jsonl').open('rb') as stream:
        for j,name in enumerate(s.names):
            tick=time.perf_counter(); values,size=d.prior.payload(s.base/name,s.files[name],a.memory_bytes)
            bytes_read+=size; phases['read_decode']+=time.perf_counter()-tick; tick=time.perf_counter()
            for ordinal,value in enumerate(values):
                r=value['record']; doc,offset=r['document'],r['offset']
                if offset==0:
                    d.need(doc not in previous and doc in s.first,'DISTRIBUTION_COLD_START'); previous[doc]=(0,s.first[doc]['frame'])
                cursor,current=previous[doc];d.need(cursor==offset,'DISTRIBUTION_COLD_ORDER')
                raw=stream.readline();d.need(bool(raw),'DISTRIBUTION_COLD_MISSING_ROW');row=json.loads(raw)
                d.need(raw==d.prior.canonical(row) and (row['file'],row['ordinal'],row['document'],row['offset'],row['cell'])==
                    (name,ordinal,doc,offset,'|'.join((r['side'],r['source'],r['proposal']))),'DISTRIBUTION_COLD_ROW')
                measured=numpy_score(value,current,s.stats,s.roster); error=max(error,compare(row['metrics'],measured))
                total.add(row);previous[doc]=(offset+1,value['target'])
                if not controls:
                    bad=deepcopy(saved);bad[doc]['start']+=1
                    controls['source_position']=d.prior.reject(lambda:first_equal(bad,s.first))
                    bad_values=deepcopy(saved);bad_values[doc]['frame'][s.roster[0]][0,0]+=.25
                    controls['native_value']=d.prior.reject(lambda:first_equal(bad_values,s.first))
                    variance=deepcopy(value);variance['variances'][s.roster[0]]*=2
                    controls['variance']=d.prior.reject(lambda:numpy_score(variance,current,s.stats,s.roster))
                    baseline=deepcopy(current);baseline[s.roster[0]][0,0]+=.25
                    controls['baseline']=d.prior.reject(lambda:numpy_score(value,baseline,s.stats,s.roster))
                    changed=deepcopy(row['metrics']);changed[s.roster[0]]['model']+=.25
                    controls['saved_score']=d.prior.reject(lambda:compare(changed,measured))
                    controls['source_pin']=d.prior.reject(lambda:d.tensor(a.source/'first-frames.pt','0'*64))
                    controls['duplicate']=d.prior.reject(lambda:total.add(row))
            del values
            phases['numpy_score_and_compare']+=time.perf_counter()-tick
            if j%800==799:print(json.dumps(dict(files=j+1,rows=len(total.seen))),flush=True)
        d.need(not stream.read(1),'DISTRIBUTION_COLD_EXTRA_ROW')
    tick=time.perf_counter(); groups=total.report(s.summary)
    d.need(groups==json.loads((a.source/'groups.json').read_bytes()) and bytes_read==5537787601,'DISTRIBUTION_COLD_AGGREGATION')
    missing=deepcopy(s.summary);missing[next(iter(missing))]['rows']+=1
    controls['coverage']=d.prior.reject(lambda:total.report(missing))
    d.write(a.output/'groups.json',groups);d.write(a.output/'controls.json',controls)
    d.need(d.code(a.root)==s.pins,'DISTRIBUTION_COLD_CHANGED')
    result=dict(schema='shared-distribution-baselines-cold-v1',complete=True,source=str(a.source),source_pin=a.pin,rows=24822,documents=192,
        source_bytes=bytes_read,source_files=len(s.names),code=s.pins,controls=controls,max_score_error=error,
        first_frames_exact=True,full_source_recount=True,exact_group_sums=True,
        files={n:d.sha(a.output/n) for n in ('groups.json','controls.json')})
    phases['summary_and_controls']=time.perf_counter()-tick;d.finish(a,began,cpu0,phases,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','source','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--memory-bytes',type=int,default=4*1024**3);a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():d.write(a.output/'failure.json',dict(error=repr(exc)))
        raise
