"""Rebuild every diagnostic row from sealed payloads and recount with integer sums."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import shared_placement_diagnosis as d


def verify(value, row, name, ordinal, roster):
    r = value['record']
    d.need(row['file'] == name and row['ordinal'] == ordinal and row['document'] == r['document']
           and row['offset'] == r['offset'] and row['cell'] == '|'.join((r['side'],r['source'],r['proposal'])), 'COLD_ROW_IDENTITY')
    d.need(row['predicted'] == r['predicted'].tolist() and row['target'] == r['target'].tolist(), 'COLD_LABELS')
    prefix = 0
    while prefix < 3 and int(r['predicted'][prefix]) == int(r['target'][prefix]): prefix += 1
    counts_match = True
    d.need(set(row['metrics']) == set(roster), 'COLD_ROSTER')
    for n in roster:
        d.need(row['target_count'][n] == r['target_count'][n] == len(value['target'][n])
               and row['predicted_count'][n] == r['predicted_count'][n] == len(value['auto'][n]), 'COLD_COUNTS')
        counts_match &= row['target_count'][n] == row['predicted_count'][n]
        actual = row['metrics'][n]; native = r['native_distance'][n]
        d.need(set(actual) == set(d.COLUMNS), 'COLD_COLUMNS')
        d.need(actual['distance_model'] == native['model'] and actual['distance_copy'] == native['copy_current']
               and actual['distance_mean'] == native['train_mean'], 'COLD_BASELINES')
        model = r['conditional_energy']['lanes'][n]; base = r['conditional_frozen_baseline']['lanes'][n]
        wrong = r['shuffled']['energy']['lanes'][n] if r['shuffled'] is not None else None
        d.need(actual['energy_model'] == model and actual['energy_frozen'] == base and actual['energy_wrong'] == wrong
               and actual['paired_energy_advantage'] == (wrong-model if wrong is not None else None), 'COLD_ENERGY')
    d.need(row['prefix'] == prefix and row['counts_match'] == counts_match
           and row['paired'] == (r['shuffled'] is not None), 'COLD_STRATUM')


def run(a):
    began = tick = time.perf_counter(); cpu0 = time.process_time(); a.output.mkdir(exist_ok=False)
    d.need(d.sha(a.source/'report.json') == a.pin, 'COLD_REPORT_PIN')
    first = json.loads((a.source/'report.json').read_bytes())
    d.need(first['schema'] == 'shared-placement-diagnosis-v1' and first['complete'] and first['code'] == d.code(), 'COLD_SCOPE')
    for name,pin in first['files'].items(): d.need(d.sha(a.source/name) == pin, 'COLD_OUTPUT_PIN')
    base,names,files,summary,roster = d.manifest(a.root); collector = d.Collector(roster,d.Dyadic)
    phases = dict(authentication=time.perf_counter()-tick,read_decode=0.,source_to_row=0.,integer_recount=0.)
    negative = {}; count = 0; total_bytes = 0
    with (a.source/'rows.jsonl').open('rb') as stream:
        for name in names:
            tick = time.perf_counter(); values,size = d.payload(base/name,files[name],a.memory_bytes)
            total_bytes += size; phases['read_decode'] += time.perf_counter()-tick
            for ordinal,value in enumerate(values):
                tick = time.perf_counter(); raw = stream.readline(); d.need(bool(raw), 'COLD_MISSING_ROW')
                row = json.loads(raw); d.need(raw == d.canonical(row), 'COLD_ROW_ENCODING')
                verify(value,row,name,ordinal,roster); phases['source_to_row'] += time.perf_counter()-tick
                tick = time.perf_counter(); collector.add(row); count += 1
                if not negative:
                    def altered(**change): verify(value,dict(row,**change),name,ordinal,roster)
                    bad = deepcopy(row['metrics']); bad[roster[0]]['distance_copy'] += 1
                    broken = deepcopy(value); broken['record']['predicted_count'][roster[0]] += 1
                    negative = dict(identity=d.reject(lambda:altered(document=row['document']+1)),
                        prefix=d.reject(lambda:altered(prefix=(row['prefix']+1)%4)),
                        baseline=d.reject(lambda:altered(metrics=bad)),
                        counts=d.reject(lambda:d.compact(broken,name,ordinal,roster)),
                        roster=d.reject(lambda:altered(metrics={n:v for n,v in row['metrics'].items() if n != roster[0]})),
                        duplicate=d.reject(lambda:collector.add(row)),
                        artifact=d.reject(lambda:d.payload(base/name,'0'*64,a.memory_bytes)),
                        memory=d.reject(lambda:d.payload(base/name,files[name],1)))
                phases['integer_recount'] += time.perf_counter()-tick
            del values
        d.need(not stream.read(1), 'COLD_EXTRA_ROW')
    tick = time.perf_counter(); collector.check(summary)
    expected=json.loads((a.source/'groups.json').read_bytes()); actual=collector.report(summary)
    d.need(actual == expected and count == first['rows'] and total_bytes == first['source_bytes'], 'COLD_AGGREGATION')
    removed=dict(summary);removed.pop(next(iter(removed)))
    negative['coverage']=d.reject(lambda:collector.check(removed))
    d.write(a.output/'groups.json',actual); d.write(a.output/'controls.json',negative)
    d.need(d.code() == first['code'], 'COLD_CODE_CHANGED')
    result=dict(schema='shared-placement-diagnosis-cold-v1',complete=True,source=str(a.source),source_pin=a.pin,
        boundary=d.PIN,source_files=len(names),source_bytes=total_bytes,rows=count,
        documents=sum(len(v) for v in collector.documents.values()),all_rows_from_source=True,all_groups_exact=True,
        controls=negative,files={n:d.sha(a.output/n) for n in ('groups.json','controls.json')})
    phases['group_comparison_and_controls']=time.perf_counter()-tick
    d.finish(a.output,began,cpu0,phases,result)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('root','source','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True);p.add_argument('--memory-bytes',type=int,default=4*1024**3);a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():d.write(a.output/'failure.json',dict(error=repr(exc)))
        raise
