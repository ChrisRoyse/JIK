"""Score cold-replayed complete coding answers with original task test oracles."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from model import free_answer_catalog as catalog
from oracle import answer_task_execution as execution
from claims.process_conditions import write_committed as write
from senses.contract import SenseError
from text.constellation_corpus import file_sha, need


def answer_bytes(arm):
    root=Path(arm['path']); own=catalog.read(root/'report.json',arm['source_report'])
    need(all(own[k] == v for k,v in arm['summary'].items()), 'ANSWER_EXECUTION_TERMINAL_BINDING')
    t=arm['terminal']
    need(all(t[k] == v for k,v in arm['summary'].items()), 'ANSWER_EXECUTION_COLD_TERMINAL')
    need(t['answer_ended'] and t['native_ended'] and not t['surface_refusal'] and not t['native_refusal']
         and t['completed_atoms'] == t['native_atoms'] and t['unattempted_atoms'] == 0,
         'ANSWER_EXECUTION_INCOMPLETE')
    path=root/'surface.bin'
    need(path.stat().st_size == t['generated_bytes'], 'ANSWER_EXECUTION_SOURCE_SIZE')
    need(path.stat().st_size <= execution.PATCH_BYTES, 'ANSWER_EXECUTION_PHYSICAL_PATCH_MEMORY')
    raw=path.read_bytes()
    need(execution.hashlib.sha256(raw).hexdigest() == own['files']['surface.bin'], 'ANSWER_EXECUTION_BYTES')
    return raw


def checked_result(ref, case):
    """Reopen the prepared patch, actual execution output and independent JUnit."""
    root=Path(ref['path']);r=execution.read(root/'report.json',ref['pin'])
    prep=execution.read(root/'prepared.json',r['preparation'])
    need(r['complete'] and r['task'] == case['group'].split(':',1)[1] and prep['binding'] == case
         and prep['task'] == r['task'] and not r['serving'] and not r['admitted'],
         'ANSWER_EXECUTION_RESULT_TASK')
    need(file_sha(root/'candidate.patch') == prep['patch'] and (root/'candidate.patch').stat().st_size == prep['bytes']
         and execution.inventory(root/'candidate') == prep['tree'] == r['tree'], 'ANSWER_EXECUTION_RESULT_BYTES')
    original=execution.read(Path(prep['witness']['item']['path']),prep['witness']['item']['sha256'])
    spec=execution.read(Path(original['prepared'])/'prepared.json',prep['prepared'])
    actual=r['execution'];stored=execution.read(Path(actual['path'])/'execution.json',actual['pin'])
    need(spec['task'] == r['task'] and spec['image'] == prep['image'] == stored['image'], 'ANSWER_EXECUTION_RESULT_RUNTIME')
    rerun=execution.recount(stored,spec['required_tests'],allow_uncollectable=True)
    independent=execution.independent(Path(actual['path']),spec['required_tests'],rerun)
    need(rerun == r['result'] and independent == r['independent'] and ref['outcome'] == rerun['outcome'],
         'ANSWER_EXECUTION_RESULT_RECOUNT')
    return rerun['outcome']


def run(a):
    began=tick=time.perf_counter(); a.output.mkdir(exist_ok=False)
    reg,refs=execution.registry(a.registry,a.registry_pin)
    plan=catalog.read(a.input/'report.json',a.pin)
    cold=catalog.read(a.readback/'report.json',a.readback_pin)
    need(plan['schema'] == catalog.SCHEMA and plan['complete'] and cold['complete']
         and cold['input'] == dict(path=str(a.input),pin=a.pin)
         and cold['population_coverage_exact'] and cold['all_raw_spans_exact']
         and cold['all_native_joins_exact'] and cold['counts'] == plan['counts']
         and cold['source_scope'] == plan['scope'] and cold['full_query'] == plan['full_query'],
         'ANSWER_EXECUTION_CATALOG')
    for name in ('cases.jsonl','arms.jsonl'):
        f=a.input/name
        need(f.stat().st_size == plan['files'][name]['bytes'] and file_sha(f) == plan['files'][name]['sha256'],
             'ANSWER_EXECUTION_CATALOG_FILE')
    source=catalog.Sources(plan['source']['path'],plan['source']['pin'],plan['readback']['path'],plan['readback']['pin'])
    need(list(catalog.lines(a.input/'cases.jsonl')) == source.cases and plan['full_query'] == source.full_query
         and plan['evaluated_cases'] == len(source.cases), 'ANSWER_EXECUTION_CASES')
    selected={c['case']['ordinal']:c['case'] for c in source.cases}
    need(all(reg['cases'][i] == c for i,c in selected.items()), 'ANSWER_EXECUTION_QUERY_BINDING')
    frozen=execution.code(); frozen['audit/free_answer_task_execution.py']=file_sha(__file__)
    phases=dict(authenticate=time.perf_counter()-tick); tick=time.perf_counter()
    oracles={}; counts=Counter(); cases=Counter(); arms=iter(catalog.lines(a.input/'arms.jsonl'))
    receipts=catalog.Lines(a.output/'results.jsonl')
    try:
        for ordinal,expected in enumerate(source.arms):
            arm=next(arms,None)
            need(arm is not None and {k:arm[k] for k in expected} == expected, 'ANSWER_EXECUTION_ARM_BINDING')
            case=arm['case']; need(selected[case['ordinal']] == case,'ANSWER_EXECUTION_ARM_CASE')
            result=dict(arm=arm['id'],case=case,architecture=arm['architecture'],proposal=arm['proposal'],
                mode=arm['mode'],decoder=arm['arm'],source_report=arm['source_report'],terminal=arm['terminal'],
                outcome=None,execution=None,serving=False)
            if case['family'] != 'coding':
                result.update(status='no_task_oracle',code='NONCODING_ORACLE_NOT_COMMISSIONED')
            elif not arm['terminal']['answer_ended']:
                # No guessed patch, last-atom shortcut, or dropped denominator.
                result.update(status='incomplete_answer',code='ANSWER_NOT_COMPLETE')
            else:
                task=case['group'].split(':',1)[1]
                try:
                    raw=answer_bytes(arm)
                    if task not in oracles:
                        oracles[task]=execution.Oracle(task,refs[task])
                        qualified=execution.read(Path(reg['oracles'][task]['path'])/'report.json',reg['oracles'][task]['pin'])
                        execution.need(oracles[task].pin == qualified['prepared'], 'QUALIFIED_PREPARATION')
                    ref=oracles[task].candidate(raw,a.output/f'answer-{ordinal:06d}',case)
                    result.update(status='passed' if ref['outcome'] else 'failed',outcome=ref['outcome'],execution=ref)
                except (SenseError,ValueError,UnicodeError) as exc:
                    code=getattr(exc,'code',str(exc).split(':',1)[0])
                    rejected=code in ('MNLM_EXECUTION_PATCH_REJECTED','MNLM_EXECUTION_PREPARATION',
                                      'MNLM_ANSWER_ORACLE_TEST_EDIT') or isinstance(exc,UnicodeError)
                    result.update(status='invalid_patch' if rejected else 'not_evaluated',code=code)
            counts[result['status']]+=1; cases[case['ordinal']]+=1; receipts.add(result)
        need(next(arms,None) is None and sum(counts.values()) == plan['counts']['arms'], 'ANSWER_EXECUTION_ARM_COVERAGE')
    finally:
        arms.close(); receipts.close()
    phases['task_execution_and_denominators']=time.perf_counter()-tick; tick=time.perf_counter()
    for oracle in oracles.values():oracle.fresh()
    source.fresh()
    need(all(file_sha(execution.BASE/n) == h for n,h in frozen.items()), 'ANSWER_EXECUTION_CODE_CHANGED')
    # Recount the persisted status denominator through a separate file read.
    saved_counts=Counter(); saved_arms=set()
    for row in catalog.lines(a.output/'results.jsonl'):
        need(row['arm'] not in saved_arms and not row['serving'], 'ANSWER_EXECUTION_DUPLICATE_RESULT')
        saved_arms.add(row['arm']);saved_counts[row['status']]+=1
        if row['execution'] is not None:
            need(checked_result(row['execution'],row['case']) == row['outcome'], 'ANSWER_EXECUTION_SAVED_OUTCOME')
    need(saved_counts == counts and saved_arms == {r['id'] for r in source.arms}, 'ANSWER_EXECUTION_SAVED_DENOMINATOR')
    phases['independent_result_readback']=time.perf_counter()-tick;seconds=time.perf_counter()-began
    need(.9 <= sum(phases.values())/seconds <= 1.001,'ANSWER_EXECUTION_PHASES')
    r=dict(complete=True,registry=dict(path=str(a.registry),pin=a.registry_pin),
        catalog=dict(path=str(a.input),pin=a.pin),readback=dict(path=str(a.readback),pin=a.readback_pin),
        results=file_sha(a.output/'results.jsonl'),code=frozen,counts=dict(counts),source_counts=plan['counts'],
        cases=source.cases,per_case_arms=dict(cases),source_scope=source.scope,full_query=source.full_query,
        full_training=source.full_training,coding_cases=sum(c['family']=='coding' for c in selected.values()),
        candidate_executions=counts['passed']+counts['failed'],capability_demonstrated=False,
        query_status='previously_exposed_development',
        noncoding_outcomes_pending=True,native_guard_acceptance_pending=True,serving=False,
        correctness_scope='original_required_repository_tests_only',phases=phases,seconds=seconds,acceptance='author-checked')
    pin=write(a.output/'report.json',r);print(json.dumps(dict(complete=True,pin=pin,counts=counts)),flush=True)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('registry','input','readback','output'):p.add_argument('--'+name,type=Path,required=True)
    for name in ('registry-pin','pin','readback-pin'):p.add_argument('--'+name,required=True)
    a=p.parse_args()
    try:run(a)
    except BaseException as exc:
        if a.output.exists():write(a.output/'failure.json',dict(error=repr(exc)))
        raise
