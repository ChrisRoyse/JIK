"""Evaluator-only original-task oracles for autonomous complete coding answers."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from claims.process_conditions import write_committed as write
from oracle.container_run import execute
from oracle.prepare_swe import apply_patch, inventory, patch_paths
from oracle.replay_swe import recount, verify_prepared
from oracle.repository_cohort_actions import independent, open_witness
from oracle.test_contract import selectors
from senses.contract import SenseError, require
from senses.trajectory_population import read_pinned

BASE = Path(__file__).resolve().parents[1]
P = Path('/zfs/archive/mnlm/evidence/fsv/29')
REQUEST = dict(path=str(P/'task-answer-transfer-authority-v4-20261025/request.json'),
               pin='fd19663d36a3e7f8a22bb3392671846c58d2b2d6488a640c88ba8f3edc541de3')
SOURCES = dict(path=str(P/'capability-repository-context-census-v1-20261022/sources.json'),
               pin='dd0810e9b3001e0be03f8ff0325d2812d3f65de1cae8c79bdb962a8fa6803695')
SCHEMA = 'answer-original-task-oracles-v1'
PATCH_BYTES = 32 << 20  # physical parser allocation, never a truncated patch


def need(ok, code):
    require(ok, 'MNLM_ANSWER_ORACLE_' + code, 'Original task execution contract failed.')


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path, pin):
    return read_pinned(Path(path), pin)


def code():
    # Include transitive imported project modules; no importing a training worker.
    result = {'oracle/answer_task_execution.py': sha(__file__)}
    for module in tuple(sys.modules.values()):
        value = getattr(module, '__file__', None)
        if value:
            path = Path(value).resolve()
            if path.is_relative_to(BASE) and path.suffix == '.py':
                result[path.relative_to(BASE).as_posix()] = sha(path)
    return result


def sources():
    request = read(**REQUEST); source = read(**SOURCES)
    cases = request['plan']['rows']
    need(len(cases) == 170 and [c['ordinal'] for c in cases] == list(range(170)), 'QUERY_POPULATION')
    coding = [c for c in cases if c['family'] == 'coding']
    need(len(coding) == 16 and all(c['group'].startswith('repository-task:') for c in coding), 'CODING_POPULATION')
    tasks = {c['group'].split(':', 1)[1] for c in coding}; found = {}
    for path, pin in source.items():
        if 'witness' not in path:
            continue
        scope = read(path, pin)
        for item in scope.get('results', []):
            if item['task'] not in tasks:
                continue
            need(item['task'] not in found and item['status'] == 'observed', 'WITNESS_COVERAGE')
            found[item['task']] = dict(summary=dict(path=path, pin=pin), root=scope['root'], item=item)
    need(set(found) == tasks, 'MISSING_ORACLE')
    return cases, found


class Oracle:
    def __init__(self, task, ref):
        self.task = task; self.ref = ref
        scope = read(**ref['summary']); item = ref['item']
        need(scope['root'] == ref['root'] and item in scope['results'] and item['task'] == task, 'TASK_BINDING')
        witness = read(item['path'], item['sha256'])
        need(witness['task'] == task and witness['status'] == 'observed', 'WITNESS_TASK')
        existing = {p.name: sha(p) for p in (BASE/'oracle').glob('*.py')}
        self.plan, self.prepared, self.pin, self.spec, self.before, _, _, self.shared = open_witness(
            Path(ref['root']), item, witness, existing)
        need(self.plan['task'] == self.spec['task'] == task, 'PREPARED_TASK')
        self.test_paths = set(self.plan['allowed_paths']['test'])
        self.bytes = {name: sum((self.prepared/name/n).stat().st_size for n in entries)
                      for name, entries in self.before.items()}
        self.fresh()

    def fresh(self):
        need(verify_prepared(self.prepared, self.pin)[1] == self.before, 'PREPARED_CHANGED')

    def run_tree(self, tree, output):
        before = inventory(tree)
        execute(self.spec['image'], tree, self.prepared/'runtime', output,
                modules=selectors(self.spec['required_tests']))
        stored = json.loads((output/'execution.json').read_bytes())
        result = recount(stored, self.spec['required_tests'], allow_uncollectable=True)
        checked = independent(output, self.spec['required_tests'], result)
        need(inventory(tree) == before, 'EXECUTION_MUTATED_TREE')
        return dict(result=result, independent=checked, execution=dict(path=str(output),
            pin=sha(output/'execution.json')), tree=before)

    def candidate(self, raw, output, binding):
        """No extraction/repair/teacher patch; the entire generated answer is applied."""
        need(binding['group'] == 'repository-task:' + self.task and binding['family'] == 'coding', 'CANDIDATE_TASK')
        need(isinstance(raw, bytes) and len(raw) <= PATCH_BYTES, 'PATCH_PHYSICAL_MEMORY')
        text = raw.decode('utf-8', errors='strict'); paths = patch_paths(text)
        need(not paths & self.test_paths, 'TEST_EDIT')
        output = Path(output); need(output.resolve().is_relative_to(P), 'OUTPUT_ROOT')
        output.mkdir(exist_ok=False)
        tree = output/'candidate'
        shutil.copytree(self.prepared/'base', tree)
        need(inventory(tree) == self.before['base'], 'BASE_COPY')
        method = apply_patch(tree, output/'candidate.patch', text, paths, fallback=False)
        need((output/'candidate.patch').read_bytes() == raw, 'PATCH_BYTES')
        after = inventory(tree)
        need(all(after.get(p) == self.before['base'].get(p) for p in self.test_paths), 'TEST_BYTES')
        preparation = dict(task=self.task, binding=binding, patch=sha(output/'candidate.patch'),
            bytes=len(raw), method=method, frozen_test_paths=sorted(self.test_paths),
            witness=self.ref, prepared=self.pin, image=self.spec['image'], tree=after)
        prep_pin = write(output/'prepared.json', preparation)
        measured = self.run_tree(tree, output/'execution'); self.fresh()
        result = dict(complete=True, task=self.task, preparation=prep_pin, **measured,
            correctness_scope='original_required_tests_in_pinned_runtime',
            semantic_guard_acceptance=False, admitted=False, serving=False, acceptance='author-checked')
        pin = write(output/'report.json', result)
        return dict(path=str(output), pin=pin, outcome=result['result']['outcome'])


def qualify(output):
    began = tick = time.perf_counter(); output = Path(output)
    need(output.resolve().is_relative_to(P), 'OUTPUT_ROOT'); output.mkdir(exist_ok=False)
    cases, refs = sources(); frozen = code()
    phases = dict(source_binding=time.perf_counter()-tick); tick = time.perf_counter(); results = {}
    for ordinal, (task, ref) in enumerate(sorted(refs.items())):
        oracle = Oracle(task, ref); dest = output/f'task-{ordinal:02d}'; dest.mkdir()
        write(dest/'before.json', dict(task=task, inventory=oracle.before, bytes=oracle.bytes,
                                      tests=oracle.spec['required_tests'], source=ref, prepared=oracle.pin))
        rows = {n: oracle.run_tree(oracle.prepared/n, dest/n) for n in ('base', 'reference', 'agent')}
        roles = oracle.spec['required_tests']
        need(rows['reference']['result']['outcome'] == 1 and
             all(rows['base']['result']['states'][n] == ('failed' if r == 'FAIL_TO_PASS' else 'passed')
                 for n, r in roles.items()), 'DISCRIMINATION')
        old = read(Path(read(ref['item']['path'], ref['item']['sha256'])['execution'])/'report.json',
                   oracle.shared['execution_sha256'])
        need(all(rows[n]['result'] == old['conditions'][n] for n in rows), 'RERUN_CHANGED')
        oracle.fresh()
        item = dict(task=task, source=ref, prepared=oracle.pin, tests=roles, bytes=oracle.bytes,
                    rows=rows, before=oracle.before, after=oracle.before, original_conditions_reproduced=True)
        pin = write(dest/'report.json', item); results[task] = dict(path=str(dest), pin=pin)
        print(json.dumps(dict(task=task, tests=len(roles), outcomes={n:v['result']['outcome'] for n,v in rows.items()})), flush=True)
    phases['original_runtime_execution_readback'] = time.perf_counter()-tick; tick = time.perf_counter()
    need(sources() == (cases, refs) and all(sha(BASE/n) == h for n,h in frozen.items()), 'SOURCE_CHANGED')
    phases['seal'] = time.perf_counter()-tick; seconds = time.perf_counter()-began
    need(.9 <= sum(phases.values())/seconds <= 1.001, 'PHASES')
    report = dict(schema=SCHEMA, complete=True, request=REQUEST, source=SOURCES, cases=cases, oracles=results,
        code=frozen, code_semantics='evaluator_only', coding_cases=sum(c['family']=='coding' for c in cases),
        original_tasks=len(refs), required_tests=sum(len(read(Path(v['path'])/'report.json',v['pin'])['tests']) for v in results.values()),
        containers=3*len(refs), model_generated_actions=0, model_inputs_written=False,
        capability_demonstrated=False, serving=False, admitted=False, phases=phases, seconds=seconds,
        acceptance='author-checked')
    pin = write(output/'report.json',report); print(json.dumps(dict(complete=True,pin=pin,seconds=seconds)),flush=True)
    return report, pin


def registry(root, pin):
    r = read(Path(root)/'report.json', pin)
    cases, refs = sources()
    need(r['schema'] == SCHEMA and r['complete'] and r['request'] == REQUEST and r['source'] == SOURCES
         and r['cases'] == cases and set(r['oracles']) == set(refs), 'REGISTRY')
    need(all(sha(BASE/n) == h for n,h in r['code'].items()), 'REGISTRY_CODE')
    for task, item in r['oracles'].items():
        own = read(Path(item['path'])/'report.json', item['pin'])
        need(own['source'] == refs[task] and own['original_conditions_reproduced'] and
             own['before'] == own['after'], 'REGISTRY_TASK')
        for value in own['rows'].values():
            stored = read(Path(value['execution']['path'])/'execution.json', value['execution']['pin'])
            need(recount(stored, own['tests'], allow_uncollectable=True) == value['result'], 'REGISTRY_RESULT')
            need(independent(Path(value['execution']['path']), own['tests'], value['result']) == value['independent'], 'REGISTRY_READBACK')
    return r, refs


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    try:
        qualify(a.output)
    except BaseException as exc:
        if a.output.exists() and not (a.output/'failure.json').exists():
            write(a.output/'failure.json',dict(error=repr(exc)))
        raise
