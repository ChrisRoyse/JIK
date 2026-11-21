"""Cold task-outcome readback with complete query and per-variant denominators."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.free_answer_task_execution import checked_result
from oracle import answer_task_execution as oracle
from model import free_answer_catalog as catalog
from claims.process_conditions import write_committed as write

FIELDS = ('architecture', 'proposal', 'mode', 'decoder')
STATUSES = {'passed', 'failed', 'invalid_patch', 'incomplete_answer', 'not_evaluated', 'no_task_oracle'}


def check_row(row, arm):
    oracle.need(row['arm'] == arm['id'] and row['case'] == arm['case']
        and row['terminal'] == arm['terminal'] and row['source_report'] == arm['source_report']
        and all(row[k] == arm['arm' if k == 'decoder' else k] for k in FIELDS)
        and row['serving'] is False and row['status'] in STATUSES, 'COLD_ROW_BINDING')
    status = row['status']; coding = row['case']['family'] == 'coding'
    if not coding:
        oracle.need(status == 'no_task_oracle' and row['code'] == 'NONCODING_ORACLE_NOT_COMMISSIONED', 'COLD_NO_ORACLE')
    elif not arm['terminal']['answer_ended']:
        oracle.need(status == 'incomplete_answer' and row['code'] == 'ANSWER_NOT_COMPLETE', 'COLD_INCOMPLETE')
    else:
        oracle.need(status in STATUSES - {'no_task_oracle', 'incomplete_answer'}, 'COLD_STATUS')
    if status in ('passed', 'failed'):
        oracle.need(coding and row['execution'] is not None, 'COLD_EXECUTION_REQUIRED')
        outcome = checked_result(row['execution'], row['case'])
        oracle.need(type(outcome) is int and row['outcome'] == outcome == int(status == 'passed'), 'COLD_OUTCOME')
    else:
        oracle.need(row['execution'] is None and row['outcome'] is None and row.get('code'), 'COLD_UNSCORED_OUTCOME')


def run(a):
    began = tick = time.perf_counter(); a.output.mkdir(exist_ok=False)
    r = oracle.read(a.input/'report.json', a.pin)
    oracle.need(r['complete'] is True and r['serving'] is False and r['capability_demonstrated'] is False
        and r['query_status'] == 'previously_exposed_development'
        and r['correctness_scope'] == 'original_required_repository_tests_only', 'COLD_SCOPE')
    for n, h in r['code'].items():oracle.need(oracle.sha(oracle.BASE/n) == h, 'COLD_CODE')
    reg, _ = oracle.registry(r['registry']['path'], r['registry']['pin'])
    root = Path(r['catalog']['path']); plan = oracle.read(root/'report.json', r['catalog']['pin'])
    cold = oracle.read(Path(r['readback']['path'])/'report.json', r['readback']['pin'])
    oracle.need(plan['complete'] and cold['complete'] and cold['input'] == r['catalog']
        and cold['counts'] == plan['counts'] == r['source_counts']
        and all(cold[k] is True for k in ('population_coverage_exact','all_raw_spans_exact','all_native_joins_exact')),
        'COLD_CATALOG')
    for name in ('cases.jsonl','arms.jsonl'):
        oracle.need(oracle.sha(root/name) == plan['files'][name]['sha256']
            and (root/name).stat().st_size == plan['files'][name]['bytes'], 'COLD_CATALOG_FILE')
    oracle.need(oracle.sha(a.input/'results.jsonl') == r['results'], 'COLD_RESULT_FILE')
    source = catalog.Sources(plan['source']['path'], plan['source']['pin'], plan['readback']['path'], plan['readback']['pin'])
    oracle.need(r['cases'] == source.cases == list(catalog.lines(root/'cases.jsonl'))
        and r['source_scope'] == source.scope and r['full_query'] == source.full_query
        and r['full_training'] == source.full_training, 'COLD_CASES')
    cases = {c['case']['ordinal']: c for c in source.cases}
    oracle.need(len(cases) == len(source.cases) and all(reg['cases'][i] == c['case'] for i,c in cases.items()), 'COLD_QUERY')
    frozen = oracle.code(); phases = dict(authenticate=time.perf_counter()-tick); tick = time.perf_counter()
    groups = {}; counts = Counter(); per_case = Counter(); seen = set()
    rows = iter(catalog.lines(a.input/'results.jsonl')); arms = iter(catalog.lines(root/'arms.jsonl'))
    try:
        for expected in source.arms:
            row = next(rows, None); arm = next(arms, None)
            oracle.need(row is not None and arm is not None and {k:arm[k] for k in expected} == expected, 'COLD_ARM_COVERAGE')
            check_row(row, arm)
            oracle.need(row['arm'] not in seen, 'COLD_DUPLICATE_ARM'); seen.add(row['arm'])
            key = (row['case']['family'], *(row[k] for k in FIELDS))
            group = groups.setdefault(key, dict(status=Counter(), complete_answers=0, queries=set(), task_groups=set()))
            group['status'][row['status']] += 1; group['complete_answers'] += int(row['terminal']['answer_ended'])
            group['queries'].add(row['case']['ordinal']); group['task_groups'].add(row['case']['group'])
            counts[row['status']] += 1; per_case[row['case']['ordinal']] += 1
        oracle.need(next(rows, None) is None and next(arms, None) is None, 'COLD_EXTRA_ARM')
    finally:
        rows.close(); arms.close()
    oracle.need(dict(counts) == r['counts'] and len(seen) == plan['counts']['arms']
        and {str(k):v for k,v in per_case.items()} == r['per_case_arms']
        and counts['passed'] + counts['failed'] == r['candidate_executions'], 'COLD_DENOMINATOR')
    variants = []
    for key, g in sorted(groups.items()):
        n = sum(g['status'].values())
        variants.append(dict(zip(('family', *FIELDS), key)) | dict(arms=n, statuses=dict(g['status']),
            complete_answers=g['complete_answers'], query_ordinals=sorted(g['queries']), task_groups=sorted(g['task_groups']),
            passed_over_all_arms=[g['status']['passed'],n], independent_task_groups=len(g['task_groups'])))
    queries = [dict(case=v['case'], arms=per_case[i], unavailable=v['unavailable'],
                    unavailable_scope=v['unavailable_scope']) for i,v in sorted(cases.items())]
    phases['physical_outcomes_and_denominators'] = time.perf_counter()-tick; tick = time.perf_counter()
    source.fresh(); oracle.need(oracle.sha(a.input/'results.jsonl') == r['results'], 'COLD_RESULT_CHANGED')
    oracle.need(all(oracle.sha(oracle.BASE/n) == h for n,h in frozen.items()), 'COLD_CODE_CHANGED')
    phases['seal'] = time.perf_counter()-tick; seconds = time.perf_counter()-began
    oracle.need(.9 <= sum(phases.values())/seconds <= 1.001, 'COLD_PHASES')
    out = dict(complete=True, input=dict(path=str(a.input),pin=a.pin), catalog=r['catalog'], readback=r['readback'],
        registry=r['registry'], code=frozen, source_scope=source.scope, full_query=source.full_query,
        full_training=source.full_training, counts=dict(counts), query_cases=len(queries), queries=queries, variants=variants,
        all_rows_bound=True, all_execution_outputs_recounted=True, all_query_denominators_retained=True,
        all_arm_denominators_retained=True, best_of_proposals=False, independent_task_groups=len({c['case']['group'] for c in queries}),
        query_status='previously_exposed_development', architecture_winner=False, capability_demonstrated=False,
        native_guard_pending=True, noncoding_oracles_pending=True, serving=False, phases=phases, seconds=seconds,
        acceptance='author-checked')
    pin=write(a.output/'report.json',out); print(json.dumps(dict(complete=True,pin=pin,counts=dict(counts))),flush=True)
    return out, pin


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('input','output'):p.add_argument('--'+n,type=Path,required=True)
    p.add_argument('--pin',required=True); a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(exc)))
        raise
