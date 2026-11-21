"""Describe sealed region/placement errors without new forwards or model changes."""
import argparse
from collections import Counter
from fractions import Fraction
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import resource
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OMP_NUM_THREADS', '1')
import torch
torch.set_num_threads(1)

BOUNDARY = 'past-pipeline-retirement-v1-20261025/seal/boundary.json'
PIN = '38b004f39786387a3dfc28aa0bac42880db1858a3f43fdf32fca1efad1c2f402'
READBACK = 'f38de9b9c34e0fe666bb3e6597bc25c37e96fa108ebb39abcfa15fda0d617440'
MODULES = ('shared_placement_diagnosis.py', 'shared_placement_diagnosis_readback.py')
COLUMNS = ('distance_model', 'distance_copy', 'distance_mean', 'energy_model',
           'energy_frozen', 'energy_wrong', 'paired_energy_advantage')


def need(ok, code):
    if not ok: raise ValueError('SHARED_DIAG_'+code)


def sha(path):
    with Path(path).open('rb') as stream: return hashlib.file_digest(stream, 'sha256').hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()+b'\n'


def write(path, value):
    with Path(path).open('xb') as stream:
        stream.write(canonical(value)); stream.flush(); os.fsync(stream.fileno())


def code():
    return {n:sha(Path(__file__).parent/n) for n in MODULES}


def manifest(root):
    path = root/BOUNDARY; need(sha(path) == PIN, 'BOUNDARY_PIN')
    need(sha(root/'past-pipeline-retirement-v1-20261025/seal-readback/report.json') == READBACK,
         'SOURCE_READBACK_PIN')
    boundary = json.loads(path.read_bytes()); branch = boundary['branches']['shared']
    complete = branch['completed']; files = complete['files']; summary = complete['summary']
    need(branch['step'] == 91540 and complete['rows'] == 24822 and len(files) == 3194
         and len(summary) == 6, 'SOURCE_SCOPE')
    roster = tuple(sorted(next(iter(summary.values()))['native_distance']))
    need(len(roster) == 6 and all(set(v['native_distance']) == set(roster) for v in summary.values()), 'ROSTER')
    def order(name):
        match = re.fullmatch(r'shared/final/document-(\d+)-rows-(\d+)-(\d+)-assembled.pt', name)
        need(match is not None, 'SOURCE_PATH'); return tuple(map(int, match.groups()))
    names = sorted(files, key=order)
    need(all((path.parent/n).resolve().is_relative_to(path.parent) for n in names), 'SOURCE_ESCAPE')
    return path.parent, names, files, summary, roster


def payload(path, pin, memory_bytes):
    size = path.stat().st_size
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
    need(size*4+rss < memory_bytes, 'PHYSICAL_MEMORY')
    raw = path.read_bytes(); need(hashlib.sha256(raw).hexdigest() == pin, 'ARTIFACT_PIN')
    value = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    need(isinstance(value, list) and 0 < len(value) <= 8, 'ARTIFACT_ROWS')
    return value, size


def compact(value, name, ordinal, roster):
    r = value['record']; predicted = r['predicted'].tolist(); target = r['target'].tolist()
    need(len(predicted) == len(target) == 3 and r['proposal'] == 'assembled', 'CODES')
    need(set(r['native_distance']) == set(r['target_count']) == set(r['predicted_count'])
         == set(value['target']) == set(value['auto']) == set(roster), 'ROW_ROSTER')
    need(all(len(value['target'][n]) == r['target_count'][n]
             and len(value['auto'][n]) == r['predicted_count'][n] for n in roster), 'ROW_COUNTS')
    prefix = next((i for i,(x,y) in enumerate(zip(predicted,target)) if x != y), 3)
    paired = r['shuffled'] is not None
    metrics = {}
    for n in roster:
        energy = float(r['conditional_energy']['lanes'][n])
        wrong = float(r['shuffled']['energy']['lanes'][n]) if paired else None
        native = r['native_distance'][n]
        metrics[n] = dict(zip(COLUMNS, (float(native['model']), float(native['copy_current']),
            float(native['train_mean']), energy, float(r['conditional_frozen_baseline']['lanes'][n]),
            wrong, wrong-energy if paired else None)))
    need(all(x is None or math.isfinite(x) for v in metrics.values() for x in v.values()), 'NONFINITE')
    return dict(file=name, ordinal=ordinal, document=r['document'], offset=r['offset'],
        cell='|'.join((r['side'],r['source'],r['proposal'])), predicted=predicted, target=target,
        target_count=r['target_count'], predicted_count=r['predicted_count'], prefix=prefix,
        counts_match=all(r['target_count'][n] == r['predicted_count'][n] for n in roster),
        paired=paired, metrics=metrics)


class Rational:
    def __init__(self): self.total = Fraction(0); self.n = 0
    def add(self, value):
        if value is not None: self.total += Fraction(value); self.n += 1
    def mean(self): return float(self.total/self.n) if self.n else None


class Dyadic:
    """Independent exact integer accumulator for already recorded binary floats."""
    def __init__(self): self.units = 0; self.exponent = 0; self.n = 0
    def add(self, value):
        if value is None: return
        numerator, denominator = value.as_integer_ratio(); exponent = denominator.bit_length()-1
        if exponent > self.exponent:
            self.units <<= exponent-self.exponent; self.exponent = exponent
        self.units += numerator << (self.exponent-exponent); self.n += 1
    @property
    def total(self): return Fraction(self.units, 1 << self.exponent)
    def mean(self): return float(self.total/self.n) if self.n else None


class Collector:
    def __init__(self, roster, accumulator):
        self.roster = roster; self.accumulator = accumulator; self.groups = {}
        self.seen = set(); self.coverage = Counter(); self.documents = {}
    def add(self, row):
        identity = (row['document'], row['offset']); need(identity not in self.seen, 'DUPLICATE_ROW')
        self.seen.add(identity); self.coverage[row['cell']] += 1
        self.documents.setdefault(row['cell'], set()).add(row['document'])
        keys = (row['cell']+'|all', row['cell']+f"|prefix={row['prefix']}|counts={int(row['counts_match'])}")
        for key in keys:
            group = self.groups.setdefault(key, {})
            if row['document'] not in group:
                group[row['document']] = dict(rows=0, paired=0,
                    lanes={n:{k:self.accumulator() for k in COLUMNS} for n in self.roster})
            doc = group[row['document']]
            doc['rows'] += 1; doc['paired'] += int(row['paired'])
            for n in self.roster:
                for k in COLUMNS: doc['lanes'][n][k].add(row['metrics'][n][k])
    def check(self, summary):
        need(dict(self.coverage) == {k:v['rows'] for k,v in summary.items()}, 'ROW_COVERAGE')
        need({k:len(v) for k,v in self.documents.items()} == {k:v['documents'] for k,v in summary.items()}, 'DOCUMENT_COVERAGE')
    def report(self, summary):
        result = {}
        for cell in sorted(summary):
            for suffix in ('all', *(f'prefix={p}|counts={c}' for p in range(4) for c in range(2))):
                key = cell+'|'+suffix; docs = self.groups.get(key, {}); lanes = {}; doc_rows = []
                for n in self.roster:
                    means = {}
                    for k in COLUMNS:
                        count = sum(d['lanes'][n][k].n for d in docs.values())
                        total = sum((d['lanes'][n][k].total for d in docs.values()), Fraction(0))
                        means[k] = dict(rows=count, mean=float(total/count) if count else None)
                    wins = {}
                    for label, base in (('copy', 'distance_copy'), ('mean', 'distance_mean')):
                        values = [d['lanes'][n]['distance_model'].total-d['lanes'][n][base].total for d in docs.values()]
                        wins[label] = dict(up=sum(v<0 for v in values),down=sum(v>0 for v in values),tie=sum(v==0 for v in values))
                    lanes[n] = dict(metrics=means, document_wins=wins)
                for document,d in sorted(docs.items()):
                    doc_rows.append(dict(document=document,rows=d['rows'],paired=d['paired'],
                        lanes={n:{k:v.mean() for k,v in d['lanes'][n].items()} for n in self.roster}))
                result[key] = dict(rows=sum(d['rows'] for d in docs.values()), documents=len(docs),
                    paired_rows=sum(d['paired'] for d in docs.values()), lanes=lanes, by_document=doc_rows)
        return result


def reject(call):
    try: call()
    except (ValueError, AssertionError) as exc: return str(exc)
    raise AssertionError('SHARED_DIAG_NEGATIVE_ACCEPTED')


def finish(output, began, cpu0, phases, result):
    elapsed = time.perf_counter()-began
    need(.9 <= sum(phases.values())/elapsed <= 1.000001, 'PHASE_ACCOUNTING')
    need(not torch.cuda.is_initialized(), 'UNEXPECTED_CUDA')
    result.update(seconds=elapsed,cpu_seconds=time.process_time()-cpu0,phases=phases,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,code=code(),
        cuda_initialized=False,new_forwards=0,whole_answer_result=False,architecture_winner=False,
        acceptance='author-checked; recorded numerical scores reused from immutable previously recounted evaluations')
    write(output/'report.json', result)
    print(json.dumps(dict(pin=sha(output/'report.json'),seconds=elapsed,rows=result['rows'],complete=True)),flush=True)


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    pins = code(); base,names,files,summary,roster = manifest(a.root)
    write(a.output/'scope.json', dict(boundary=PIN,readback=READBACK,files=files,summary=summary,roster=roster))
    for n in MODULES: (a.output/n).write_bytes((Path(__file__).parent/n).read_bytes())
    phases = dict(authentication=time.perf_counter()-tick,read_decode=0.,extract=0.,accumulate_write=0.)
    collector = Collector(roster,Rational); total_bytes = 0; max_bytes = 0; count = 0
    with (a.output/'rows.jsonl').open('xb') as stream:
        for number,name in enumerate(names):
            tick = time.perf_counter(); values,size = payload(base/name,files[name],a.memory_bytes)
            phases['read_decode'] += time.perf_counter()-tick; total_bytes += size; max_bytes = max(max_bytes,size)
            tick = time.perf_counter(); rows = [compact(v,name,i,roster) for i,v in enumerate(values)]
            phases['extract'] += time.perf_counter()-tick; tick = time.perf_counter()
            for row in rows: collector.add(row); stream.write(canonical(row)); count += 1
            phases['accumulate_write'] += time.perf_counter()-tick
            del values,rows
            if number%800 == 799: print(json.dumps(dict(files=number+1,rows=count)),flush=True)
        tick = time.perf_counter(); stream.flush(); os.fsync(stream.fileno())
        phases['accumulate_write'] += time.perf_counter()-tick
    tick = time.perf_counter(); collector.check(summary); need(total_bytes == 5537787601, 'SOURCE_BYTES')
    groups = collector.report(summary); write(a.output/'groups.json',groups)
    need(code() == pins, 'CODE_CHANGED')
    result = dict(schema='shared-placement-diagnosis-v1',complete=True,root=str(a.root),boundary=PIN,
        readback=READBACK,source_files=len(names),source_bytes=total_bytes,max_artifact_bytes=max_bytes,
        rows=count,documents=sum(len(v) for v in collector.documents.values()),
        files={n:sha(a.output/n) for n in ('rows.jsonl','groups.json','scope.json',*MODULES)},
        strata='Longest correct code prefix0..3 and all native window counts equal; all totals retained',
        aggregation='Exact rational sums of recorded float values, rounded once per reported mean',
        limitations='Descriptive strata, no causal intervention or untouched test. Conditional energy receives true codes/counts. Single autonomous sample distance is not distributional skill.')
    phases['summary_and_readback'] = time.perf_counter()-tick
    finish(a.output,began,cpu0,phases,result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('root','output'): p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--memory-bytes',type=int,default=4*1024**3); a = p.parse_args()
    try: run(a)
    except BaseException as exc:
        if a.output.exists(): write(a.output/'failure.json',dict(error=repr(exc)))
        raise
