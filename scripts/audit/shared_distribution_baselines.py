"""Score retained conditional samples against complete, source-bound baselines."""
import argparse
from collections import Counter
import io
import json
import math
import os
from pathlib import Path
import resource
import sys
import time
from types import SimpleNamespace

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import numpy as np
import torch
import shared_placement_diagnosis as prior
from model.legal_native_resident_stream import ResidentNativeFrames
from text.legal_native_batch import NativeBatchSession
from text.legal_native_catalogue import hydrate
from text.legal_reuse_input import ReuseInputs

need, sha, write = prior.need, prior.sha, prior.write
CATALOGUE = ('native-catalogue-publication-v2-20261025/catalogue.json', '6e218e778cb98a24ffff25060249ee0b10a6ff83a0a6085d3ebd4ca33cbf92d8')
STATS = ('legal-training-statistics-full-v1-20261023', 'b19b2b43607e82f8bca634bd7b42c53b9b0a6ce9d3be8f0fdd6d2fafaac6195f')
STATS_COLD = ('legal-training-statistics-full-cold-v1-20261023', 'c8e6c000b8910e744d454dedfdc7492e45808694082f968a1182cf6ed5ec5741')
SOURCE = ('legal-placement-runtime-source-v2-20261023', 'a5976a125b4a41e42af703a2c12d10d835531250476fb460792aa900b07e2a97')
AUDIT = ('legal-native-full-audit-v1-20261023', '76753f8063eaa4141779e85f892c91dd78cdd41ff8759c65e5262cad6c978b90')
AUTHORITY = ('past-executable-authority-v1-20261025/authority.json', '01f56dc17d47b564ce5fef12c3c6db2d4fafbd7bddb8dbf9c1e9fe9d9fad46e9')
MODULES = (*prior.MODULES, 'shared_distribution_baselines.py', 'shared_distribution_baselines_readback.py')
COLUMNS = ('model', 'copy_current', 'train_mean', 'frozen', 'target_distance', 'half_pair_distance')


def checked_json(path, pin):
    raw = path.read_bytes(); need(prior.hashlib.sha256(raw).hexdigest() == pin, 'DISTRIBUTION_JSON_PIN')
    return json.loads(raw)


def tensor(path, pin):
    need(path.stat().st_size < 32 << 20, 'DISTRIBUTION_TENSOR_MEMORY')
    raw = path.read_bytes(); need(prior.hashlib.sha256(raw).hexdigest() == pin, 'DISTRIBUTION_TENSOR_PIN')
    return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)


def code(root):
    authority = checked_json(root/AUTHORITY[0], AUTHORITY[1]); repo = Path(__file__).resolve().parents[1]
    need(len(authority['code']) == 422, 'DISTRIBUTION_AUTHORITY')
    need(all(sha(repo/n) == h for n,h in authority['code'].items()), 'DISTRIBUTION_LIVE_CODE')
    return dict(authority['code'], **{'audit/'+n:sha(repo/'audit'/n) for n in MODULES})


def first_frames(root, roster, boundary):
    catalogue = checked_json(root/CATALOGUE[0], CATALOGUE[1]); binding = boundary['binding']['source']['source']
    source = ReuseInputs(root/'legal-input-reuse-v1-20261022', binding['source'])
    native = NativeBatchSession(catalogue['binding']['root'], binding['bank'], source)
    receipt = hydrate(native, root/CATALOGUE[0], CATALOGUE[1])
    need(set(native.config['roster']) == set(roster), 'DISTRIBUTION_NATIVE_ROSTER')
    data = SimpleNamespace(source=source, native=native, roster=tuple(native.config['roster']), fresh=native.fresh)
    reader = ResidentNativeFrames(data, root/AUDIT[0], AUDIT[1]); entries = {}
    try:
        for selected in boundary['binding']['source']['plan']['evaluations']:
            doc = selected['document']; start,stop = map(int,source.arrays['documents'][doc])
            need((start,stop) == (selected['start'],selected['stop']) and doc not in entries, 'DISTRIBUTION_SOURCE_POSITION')
            entries[doc] = dict(uid=int(source.arrays['mapping'][start]), start=start, stop=stop, side=selected['side'])
        need(len(entries) == 192, 'DISTRIBUTION_FIRST_COVERAGE')
        uids = sorted({v['uid'] for v in entries.values()}); frames = {}
        for lo in range(0,len(uids),128):
            ids = uids[lo:lo+128]; frames.update(zip(ids,reader.frames(ids)))
        for entry in entries.values(): entry['frame'] = frames[entry['uid']]
        counts = {n:dict(Counter(len(v['frame'][n]) for v in entries.values())) for n in roster}
        census = dict(documents=len(entries),unique_inputs=len(uids),counts=counts,
            native_bytes=sum(x.numel()*x.element_size() for f in frames.values() for x in f.values()),
            source_authentication_bytes=sum(v['bytes'] for v in source.report['files'].values()),
            catalogue=receipt,reader=dict(reader.stats),native_roster=list(data.roster))
        need(all(c == {1:192} for c in counts.values()), 'DISTRIBUTION_BASELINE_LAYOUT_UNSUPPORTED')
        reader.close(); source.fresh()
        return entries,census
    finally:
        reader.close(); source.table.close()
        for value in source.arrays.values(): value._mmap.close()


def inputs(root):
    pins = code(root); base,names,files,summary,roster = prior.manifest(root)
    boundary = checked_json(root/prior.BOUNDARY, prior.PIN)
    report = checked_json(root/STATS[0]/'report.json',STATS[1])
    cold = checked_json(root/STATS_COLD[0]/'report.json',STATS_COLD[1])
    need(report['complete'] and cold['complete'] and cold['previous_pin'] == STATS[1]
         and report['binding']['source'] == boundary['binding']['source']['source'], 'DISTRIBUTION_TRAIN_BINDING')
    stats = tensor(root/STATS[0]/'statistics.pt',report['files']['statistics.pt'])
    second = tensor(root/STATS_COLD[0]/'statistics.pt',cold['files']['statistics.pt'])
    source = checked_json(root/SOURCE[0]/'report.json',SOURCE[1])
    bundle = tensor(root/SOURCE[0]/'bundle.pt',source['bundle_sha256'])
    for n in roster:
        for k in ('centers','variance'):
            # The frozen target registered float32 buffers from the float64 TRAIN
            # statistics. Compare that exact conversion, not unlike arithmetic.
            need(torch.equal(stats[k][n].float(), second[k][n].float())
                 and torch.equal(stats[k][n].float(),bundle['statistics'][k][n]), 'DISTRIBUTION_STATISTICS_CHANGED')
    first,census = first_frames(root,roster,boundary)
    return SimpleNamespace(pins=pins,base=base,names=names,files=files,summary=summary,roster=roster,stats=bundle['statistics'],first=first,census=census)


def check_row(value, current, stats, roster):
    r = value['record']; prior.compact(value, '', 0, roster)
    need(set(current) == set(roster) and len(value['conditional']) == 1, 'DISTRIBUTION_ROSTER')
    for n in roster:
        y=value['target'][n]; x=value['conditional'][0][n]
        need(x.shape == (4,*y.shape) and y.shape == current[n].shape
             and y.ndim == 2 and len(y) == 1 and x.dtype == y.dtype == current[n].dtype == torch.float32,
             'DISTRIBUTION_LAYOUT')
        need(torch.equal(value['variances'][n],stats['variance'][n]) and float(value['variances'][n]) > 0, 'DISTRIBUTION_VARIANCE')
        for arm,v in (('copy_current',current[n]),('train_mean',stats['centers'][n].float()[None])):
            a=y.double()[0]; b=v.double()[0]
            cosine=float(torch.dot(a,b)/(a.norm()*b.norm())); distance=1-max(-1.,min(1.,cosine))
            need(abs(distance-r['native_distance'][n][arm]) <= 1e-12, 'DISTRIBUTION_BASELINE_DISTANCE')


def score(value,current,stats,roster):
    check_row(value,current,stats,roster); result={}
    for n in roster:
        x=value['conditional'][0][n].double(); y=value['target'][n].double()
        scale=math.sqrt(y.numel()*float(value['variances'][n]))
        target=float(torch.linalg.vector_norm(x-y[None],dim=(1,2)).mean()/scale)
        spread=float(torch.stack([torch.linalg.vector_norm(x[i]-x[j]) for i in range(4) for j in range(i+1,4)]).mean()/(2*scale))
        model=target-spread
        fixed={k:float(torch.linalg.vector_norm(v.double()-y)/scale) for k,v in
               (('copy_current',current[n]),('train_mean',stats['centers'][n].float()[None]),('frozen',value['frozen_base'][n]))}
        need(abs(model-value['record']['conditional_energy']['lanes'][n]) <= 1e-10
             and abs(fixed['frozen']-value['record']['conditional_frozen_baseline']['lanes'][n]) <= 1e-10, 'DISTRIBUTION_PRIOR_SCORE')
        result[n]=dict(model=model,target_distance=target,half_pair_distance=spread,**fixed)
    return result


class Totals:
    def __init__(self, roster, accumulator): self.roster=roster; self.accumulator=accumulator; self.docs={}; self.seen=set()
    def add(self,row):
        key=(row['document'],row['offset']); need(key not in self.seen,'DISTRIBUTION_DUPLICATE'); self.seen.add(key)
        doc=row['document']
        if doc not in self.docs:
            self.docs[doc]=dict(cell=row['cell'],rows=0,lanes={n:{k:self.accumulator() for k in COLUMNS} for n in self.roster})
        d=self.docs[doc]; need(d['cell']==row['cell'],'DISTRIBUTION_DOCUMENT_CELL'); d['rows']+=1
        for n in self.roster:
            for k in COLUMNS: d['lanes'][n][k].add(row['metrics'][n][k])
    def report(self,summary):
        result={}
        for cell,scope in summary.items():
            docs={n:v for n,v in self.docs.items() if v['cell']==cell}
            need(len(docs)==scope['documents'] and sum(v['rows'] for v in docs.values())==scope['rows'], 'DISTRIBUTION_COVERAGE')
            lanes={}
            for n in self.roster:
                means={k:float(sum((v['lanes'][n][k].total for v in docs.values()),prior.Fraction(0))/scope['rows']) for k in COLUMNS}
                wins={}
                for arm in ('copy_current','train_mean','frozen'):
                    gaps=[v['lanes'][n][arm].total-v['lanes'][n]['model'].total for v in docs.values()]
                    wins[arm]=dict(up=sum(g>0 for g in gaps),down=sum(g<0 for g in gaps),tie=sum(g==0 for g in gaps))
                lanes[n]=dict(means=means,document_wins=wins)
            result[cell]=dict(rows=scope['rows'],documents=len(docs),lanes=lanes,
                by_document={str(d):dict(rows=v['rows'],lanes={n:{k:a.mean() for k,a in m.items()} for n,m in v['lanes'].items()}) for d,v in docs.items()})
        need(len(self.docs)==192 and len(self.seen)==24822 and set(v['cell'] for v in self.docs.values())==set(summary),'DISTRIBUTION_TOTAL_COVERAGE')
        return result


def finish(a, started, cpu0, phases, result):
    seconds=time.perf_counter()-started
    need(sum(phases.values())/seconds >= .9 and not torch.cuda.is_initialized(),'DISTRIBUTION_RUNTIME')
    result.update(seconds=seconds,cpu_seconds=time.process_time()-cpu0,phases=phases,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
        cuda_initialized=False,new_forwards=0,model_promoted=False,acceptance='author-checked',
        scope='Conditional true-code/count distribution diagnostic; not autonomous/whole-answer skill or sense admission.')
    write(a.output/'report.json',result); print(json.dumps(dict(pin=sha(a.output/'report.json'),seconds=seconds,rows=24822,complete=True)),flush=True)


def run(a):
    began=tick=time.perf_counter(); cpu0=time.process_time(); a.output.mkdir(exist_ok=False)
    s=inputs(a.root); phases=dict(authentication_and_first_frames=time.perf_counter()-tick,read_decode=0.,score_write=0.)
    tick=time.perf_counter(); torch.save(s.first,a.output/'first-frames.pt'); write(a.output/'census.json',s.census)
    total=Totals(s.roster,prior.Rational); previous={}; bytes_read=0; controls={}
    phases['first_publication']=time.perf_counter()-tick
    print(json.dumps(dict(stage='first_frames',unique_inputs=s.census['unique_inputs'],native_bytes=s.census['native_bytes'])),flush=True)
    with (a.output/'rows.jsonl').open('xb') as stream:
        for j,name in enumerate(s.names):
            tick=time.perf_counter(); values,size=prior.payload(s.base/name,s.files[name],a.memory_bytes)
            bytes_read+=size; phases['read_decode']+=time.perf_counter()-tick; tick=time.perf_counter()
            for ordinal,value in enumerate(values):
                r=value['record']; doc,offset=r['document'],r['offset']
                if offset==0:
                    need(doc not in previous and doc in s.first,'DISTRIBUTION_START'); previous[doc]=(0,s.first[doc]['frame'])
                cursor,current=previous[doc]; need(cursor==offset,'DISTRIBUTION_ORDER')
                metrics=score(value,current,s.stats,s.roster)
                row=dict(file=name,ordinal=ordinal,document=doc,offset=offset,cell='|'.join((r['side'],r['source'],r['proposal'])),metrics=metrics)
                total.add(row); stream.write(prior.canonical(row)); previous[doc]=(offset+1,value['target'])
                if not controls:
                    bad=dict(current); bad[s.roster[0]]=bad[s.roster[0]].repeat(2,1)
                    controls['layout']=prior.reject(lambda:score(value,bad,s.stats,s.roster))
                    controls['duplicate']=prior.reject(lambda:total.add(row))
            del values
            phases['score_write']+=time.perf_counter()-tick
            if j%800==799: print(json.dumps(dict(files=j+1,rows=len(total.seen))),flush=True)
        tick=time.perf_counter(); stream.flush(); os.fsync(stream.fileno()); phases['score_write']+=time.perf_counter()-tick
    tick=time.perf_counter(); need(bytes_read==5537787601,'DISTRIBUTION_BYTES')
    groups=total.report(s.summary); write(a.output/'groups.json',groups); write(a.output/'controls.json',controls)
    need(code(a.root)==s.pins,'DISTRIBUTION_CODE_CHANGED')
    for n in MODULES:(a.output/n).write_bytes((Path(__file__).parent/n).read_bytes())
    files={n:sha(a.output/n) for n in ('first-frames.pt','census.json','rows.jsonl','groups.json','controls.json',*MODULES)}
    result=dict(schema='shared-distribution-baselines-v1',complete=True,rows=24822,documents=192,source_bytes=bytes_read,source_files=len(s.names),
        boundary=prior.PIN,code=s.pins,files=files,census=s.census,controls=controls)
    phases['summary_and_readback']=time.perf_counter()-tick; finish(a,began,cpu0,phases,result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--memory-bytes',type=int,default=4*1024**3); a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(exc)))
        raise
