"""Execute the six follow-on programs against explicit, sealed predecessor outputs.

Numerical workers, native-window rules and their lease checks are unchanged.
Only coordinator addresses change; old process identities are never impersonated.
"""
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import time

from audit import task_transfer_contract as task
from audit import task_transfer_proof as task_worker
from audit import paired_surface_contract as paired
from audit import paired_surface_queue as paired_worker
from audit import free_guard_native_contract as guard
from audit import free_guard_native_queue as guard_worker
from audit import free_answer_queue as free
from audit import free_native_stream_queue as native
from audit import free_answer_outcome_queue as outcome
from audit.surface_device_queue import need, sha, write

GROUPS = ('task', 'paired', 'native_guard', 'free_answer', 'native_stream', 'outcome')
STAGES = dict(task=task.STAGES, paired=paired.STAGES, native_guard=guard.STAGES,
              free_answer=free.STAGES, native_stream=native.STAGES, outcome=outcome.STAGES)
LOCKS = dict(task=task_worker.LOCK, paired=paired.LOCK, native_guard=guard.LOCK,
             free_answer=free.LOCK, native_stream=native.LOCK, outcome=outcome.LOCK)


def read(ref, *, directory=False):
    path = Path(ref['path']) / 'report.json' if directory else Path(ref['path'])
    return task.read(path, ref['pin'])


def pair(ref):
    return {k: ref[k] for k in ('path', 'pin')}


def directory(ref):
    need(Path(ref['path']).name == 'report.json', 'CHECKED_FOLLOWON_REPORT_PATH')
    return dict(path=str(Path(ref['path']).parent), pin=ref['pin'])


def export_request(answer_root, answer_outputs):
    """Read the real full CUDA export, never a source fixture or a label shortcut."""
    ref = answer_outputs['evaluation']
    need(Path(ref['path']) == answer_root/'evaluation', 'CHECKED_EXPORT_EVALUATION_PATH')
    evaluation = read(ref, directory=True)
    need(evaluation['complete'] and evaluation['mode'] == 'cuda'
         and evaluation['full_population_trained'] and evaluation['full_population_evaluated']
         and evaluation['qualification']['all_events_exact'] and evaluation['qualification']['gpu_used'],
         'CHECKED_EXPORT_EVALUATION')
    rows = [r for r in evaluation['outputs'] if r['label'] == 'full']
    need(len(rows) == 1, 'CHECKED_EXPORT_SINGLE_FULL')
    worker_ref = rows[0]
    need(Path(worker_ref['path']) == answer_root/'evaluation/full/worker/report.json',
         'CHECKED_EXPORT_WORKER_PATH')
    worker = read(worker_ref)
    need(worker['complete'] and worker['mode'] == 'cuda' and worker['device'] == 'cuda:0'
         and worker['gpu_used'] and worker['memory_policy']['intervention'] == dict(kind='trained_runtime_policy'),
         'CHECKED_EXPORT_WORKER_SCOPE')
    source = dict(path=str(answer_root/'evaluation/full/request.json'), pin=worker['request'])
    return read(source), dict(evaluation=pair(ref), worker=pair(worker_ref), exported=source)


def task_request(code, authority_pin, source, exported, handoff, *, full):
    """The sole request builder, exercised with persisted CPU data by the proof."""
    need((handoff is not None) == full, 'CHECKED_TASK_HANDOFF_REQUIRED')
    if not full:
        need(exported == source, 'CHECKED_TASK_PROOF_SOURCE')
    value = {k: deepcopy(exported[k]) for k in ('runtime', 'checkpoints', 'intervention')}
    value.update(schema='task-answer-device-request-v1', code=deepcopy(code),
        pack=source['pack'], plan=source['plan'], plan_pin=source['plan_pin'],
        ordinals=None if full else source['ordinals'], device='cuda:0' if full else 'cpu', full_training=full,
        authority=dict(source['authority'], successor=authority_pin, handoff=handoff,
            scope='original_tasks_development_transfer' if full else 'CPU_device_handoff_mechanics',
            code=task.sha_json(code)))
    task.request_scope(value, value['device'])
    return value


def corpus_inputs(answer_root, decoder_outputs):
    source = read(paired.SOURCE)
    corpus = {k: source['corpus'][k] for k in ('plan', 'plan_pin')}
    for name, label in (('run', 'full'), ('readback', 'full-readback')):
        ref = decoder_outputs[label]
        need(Path(ref['path']) == answer_root/('decoder-'+label), 'CHECKED_CORPUS_PATH')
        value = read(ref, directory=True)
        need(value['complete'] and value['full_training'] and value['device'] == 'cuda:0'
             and value['plan'] == corpus['plan_pin'], 'CHECKED_CORPUS_SCOPE')
        corpus[name] = ref['path']; corpus[name+'_pin'] = ref['pin']
    return corpus


class Group:
    def __init__(self, root, name, code, authority_pin, fresh, upstream):
        need(name in GROUPS, 'CHECKED_FOLLOWON_GROUP')
        self.root = root/name; self.name = name; self.code = code
        self.authority_pin = authority_pin; self.fresh = fresh; self.upstream = upstream
        self.outputs = []; self.phases = {}; self.fd = None

    def event(self, stage, **value):
        with (self.root/'events.jsonl').open('a') as f:
            f.write(json.dumps(dict(stage=stage, time=time.time(), **value), sort_keys=True)+'\n')
            f.flush(); os.fsync(f.fileno())

    @contextmanager
    def own(self):
        self.fresh()
        with LOCKS[self.name].open('a+b') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.root.mkdir(exist_ok=False); self.fd = lock.fileno(); self.began = time.perf_counter()
            write(self.root/'inputs.json', self.upstream)
            try:
                yield self
            except BaseException as error:
                write(self.root/'failure.json', dict(error=repr(error), completed=self.outputs))
                raise
            finally:
                self.fd = None

    def call(self, label, script, args):
        need(len(self.outputs) < len(STAGES[self.name])
             and label == STAGES[self.name][len(self.outputs)], 'CHECKED_FOLLOWON_STAGE_ORDER')
        self.fresh(); tick = time.perf_counter(); self.event('launching', label=label)
        out = self.root/label
        if self.name == 'task':
            need(script == 'audit/task_transfer_device.py', 'CHECKED_FOLLOWON_TASK_SCRIPT')
            ref = task_worker.execute(label, args, out, owner_fd=self.fd)
        elif self.name == 'paired':
            ref = paired_worker.execute(label, Path(script).name, args, out, self.fd)
        elif self.name == 'native_guard':
            ref = guard_worker.execute(label, script, args, out, self.fd, worker_owner=label != 'guard')
        elif self.name == 'free_answer':
            ref = free.execute(label, Path(script).name, args, out, self.fd)
        else:
            worker = native if self.name == 'native_stream' else outcome
            ref, value = worker.execute(label, script, args, out, self.fd, self.fresh)
            ref = dict(ref, path=str(Path(ref['path'])/'report.json'))
        need(Path(ref['path']) == out/'report.json' and ref['label'] == label,
             'CHECKED_FOLLOWON_CHILD_ADDRESS')
        value = read(ref); need(value['complete'], 'CHECKED_FOLLOWON_CHILD_INCOMPLETE')
        self.outputs.append(ref); self.fresh(); self.phases[label] = time.perf_counter()-tick
        self.event('completed', **ref)
        return ref, value

    def finish(self, **values):
        need([r['label'] for r in self.outputs] == list(STAGES[self.name]), 'CHECKED_FOLLOWON_INCOMPLETE')
        self.fresh(); seconds = time.perf_counter()-self.began
        # Includes request authentication and result gates, not an unmeasured omission.
        self.phases['coordinator'] = seconds-sum(self.phases.values())
        need(self.phases['coordinator'] >= 0, 'CHECKED_FOLLOWON_PHASES')
        report = dict(complete=True, schema='checked-pipeline-followon-v1', group=self.name,
            authority=self.authority_pin, code=self.code, inputs=sha(self.root/'inputs.json'),
            outputs=self.outputs, phases=self.phases, seconds=seconds,
            capability_demonstrated=False, architecture_winner=False, serving=False,
            acceptance='author-checked', number_status='measured', **values)
        write(self.root/'report.json', report)
        return dict(path=str(self.root/'report.json'), pin=sha(self.root/'report.json'))


def tasks(group, code, authority_pin, source, exported, handoff):
    with group.own() as g:
        request = task_request(code, authority_pin, source, exported, handoff, full=True)
        paths = {}
        for scope in ('full', 'qualification'):
            value = deepcopy(request)
            if scope == 'qualification': value['ordinals'] = source['ordinals']
            path = g.root/('request-'+scope+'.json'); write(path, value)
            paths[scope] = dict(path=str(path), pin=sha(path))
        def args(scope): return ['--request', paths[scope]['path'], '--pin', paths[scope]['pin']]
        g.call('inspect', 'audit/task_transfer_device.py', ['--inspect', *args('full')])
        first, _ = g.call('qualification', 'audit/task_transfer_device.py', ['--cuda', *args('qualification')])
        second, _ = g.call('qualification-cold', 'audit/task_transfer_device.py', ['--cuda', *args('qualification')])
        cold = task_worker.compare(first, second)
        need(cold['all_events_exact'] and cold['cases'] == len(source['ordinals']), 'CHECKED_TASK_COLD')
        write(g.root/'qualification-readback.json', cold)
        full, generated = g.call('full', 'audit/task_transfer_device.py', ['--cuda', *args('full')])
        need(generated['full_query'] and generated['full_training'] and generated['gpu_used']
             and generated['intervention'] == dict(kind='trained_runtime_policy'), 'CHECKED_TASK_FULL')
        _, scored = g.call('score', 'audit/task_transfer_device.py',
            ['--score', *args('full'), '--generated', full['path'], '--generated-pin', full['pin']])
        need(scored['evaluated'] == scored['query_denominator'] == 170 and scored['full_query']
             and scored['full_training'] and scored['generation'] == full['pin'], 'CHECKED_TASK_SCORE')
        pairs = {scope: dict(request=paths[scope], generated=pair(ref))
                 for scope, ref in (('qualification', first), ('full', full))}
        receipt = g.finish(requests=paths, qualification=cold, query_cases=170, full_population_transfer_measured=True)
        return receipt, pairs


def decoders(group, inputs, *, free_generation):
    with group.own() as g:
        refs = {}
        for scope in ('qualification', 'full'):
            flags = ['--cuda'] + (['--qualification'] if scope == 'qualification' else [])
            script = 'free_task_surface' if free_generation else 'paired_surface_scoring'
            reader = 'free_task_surface_readback' if free_generation else 'paired_surface_readback'
            first, r = g.call(scope, 'audit/'+script+'.py', flags+paired.arguments(inputs['pairs'][scope], inputs['corpus']))
            cold, c = g.call(scope+'-readback', 'audit/'+reader+'.py',
                flags+['--input', str(Path(first['path']).parent), '--pin', first['pin']])
            need(c['input_pin'] == first['pin'], 'CHECKED_DECODER_COLD_BINDING')
            check = free.check_results if free_generation else paired.check_scores
            check(r, c, cuda=True, qualification=scope == 'qualification')
            refs[scope] = directory(first); refs[scope+'-readback'] = directory(cold)
        receipt = g.finish(query_cases=170, full_training=True, free_generation_tested=free_generation,
                           teacher_forced=not free_generation)
        return receipt, refs


def native_guard(group, cfg):
    with group.own() as g:
        args = ['--plan', cfg['plan']['path'], '--pin', cfg['plan']['pin']]
        checked = []
        for label in guard.STAGES:
            if label in ('measure', 'cold'):
                extra = [] if label == 'measure' else ['--reference', str(g.root/'measure'), '--reference-pin', checked[0]['pin']]
                script = 'text/free_guard_native_measure.py'
            else:
                extra = ['--input', str(g.root/'measure'), '--input-pin', checked[0]['pin'],
                         '--cold', str(g.root/'cold'), '--cold-pin', checked[1]['pin']]
                script = 'audit/free_guard_native_readback.py'
            ref, value = g.call(label, script, args+extra)
            guard.result_check(label, value, cfg, checked); checked.append(ref)
        return g.finish(semantic_validity_established=False)


def native_stream(group, cfg, source, readback):
    with group.own() as g:
        def call(label, script, args):
            ref, value = g.call(label, script, args)
            return dict(label=label, **directory(ref)), value
        native.native_triplet('qualification', cfg['work'], cfg['work_readback'], call)
        cat, r = call('catalog', 'audit/free_answer_catalog.py',
            ['--source', source['path'], '--source-pin', source['pin'],
             '--readback', readback['path'], '--readback-pin', readback['pin']])
        cold, cr = call('catalog-readback', 'audit/free_answer_catalog_readback.py', ['--input', cat['path'], '--pin', cat['pin']])
        outcome.catalog_pair(pair(cat), pair(cold), dict(source=source, readback=readback))
        # Publish the cold catalog first. The outcome stage may use it even if native measurement fails.
        catalog = dict(catalog=pair(cat), readback=pair(cold))
        write(g.root/'cold-catalog.json', catalog)
        need(r['counts']['unique_measurement_inputs'] > 0, 'NATIVE_QUEUE_NO_COMPLETE_ATOMS_FOR_MEASUREMENT')
        work, wr = call('work', 'text/free_catalog_native_work.py',
            ['--catalog', cat['path'], '--catalog-pin', cat['pin'], '--readback', cold['path'], '--readback-pin', cold['pin']])
        wc, wcr = call('work-readback', 'audit/free_catalog_native_work_readback.py', ['--input', work['path'], '--pin', work['pin']])
        need(wr['full_query'] and wr['source_counts'] == wcr['source_counts'] == r['counts']
             and wcr['input'] == pair(work) and wcr['all_batch_members_and_windows_exact'], 'CHECKED_NATIVE_WORK')
        _, measured = native.native_triplet('', pair(work), pair(wc), call)
        need(measured['source_counts'] == r['counts'], 'CHECKED_NATIVE_DENOMINATORS')
        return g.finish(full_query=True, native_measurement_and_cold_readback_complete=True,
                        native_guard_scores_pending=True), catalog


def outcomes(group, catalog, native_status):
    with group.own() as g:
        cat, cold = catalog['catalog'], catalog['readback']
        score, r = g.call('score', 'audit/free_answer_task_execution.py',
            ['--registry', outcome.REGISTRY['path'], '--registry-pin', outcome.REGISTRY['pin'],
             '--input', cat['path'], '--pin', cat['pin'], '--readback', cold['path'], '--readback-pin', cold['pin']])
        _, c = g.call('readback', 'audit/free_answer_task_readback.py', ['--input', str(Path(score['path']).parent), '--pin', score['pin']])
        need(r['full_query'] and r['full_training'] and r['coding_cases'] == 16 and r['catalog'] == cat and r['readback'] == cold
             and c['input'] == directory(score) and c['full_query'] and c['query_cases'] == 170 and c['counts'] == r['counts']
             and c['all_execution_outputs_recounted'] and c['all_query_denominators_retained']
             and c['all_arm_denominators_retained'], 'CHECKED_OUTCOME_FULL_RESULT')
        return g.finish(query_cases=170, coding_cases=16, counts=r['counts'], native_status=native_status,
                        native_guard_pending=True, noncoding_oracles_pending=True)


def run(root, cfg, authority_pin, answer_root, answer_outputs, decoder_outputs, fresh):
    root.mkdir(exist_ok=False); refs = {}
    def group(name, upstream): return Group(root, name, cfg['code'], authority_pin, fresh, upstream)
    source = read(task.SOURCE)
    exported, handoff = export_request(answer_root, answer_outputs)
    refs['task'], pairs = tasks(group('task', handoff), cfg['code'], authority_pin, source, exported, handoff)
    inputs = dict(pairs=pairs, corpus=corpus_inputs(answer_root, decoder_outputs))
    refs['paired'], _ = decoders(group('paired', dict(task=refs['task'], **inputs)), inputs, free_generation=False)
    guard_cfg = read(cfg['followon_authorities']['native_guard'])
    refs['native_guard'] = native_guard(group('native_guard', dict(paired=refs['paired'], plan=guard_cfg['plan'])), guard_cfg)
    refs['free_answer'], free_refs = decoders(group('free_answer', dict(guard=refs['native_guard'], **inputs)), inputs, free_generation=True)
    native_cfg = read(cfg['followon_authorities']['native_stream'])
    upstream = dict(parent=refs['free_answer'], source=free_refs['full'], readback=free_refs['full-readback'])
    try:
        refs['native_stream'], catalog = native_stream(group('native_stream', upstream), native_cfg, upstream['source'], upstream['readback'])
        native_status = 'complete'
    except Exception:
        # Preserve the original failure. This path never reports native success or skips its checks.
        path = root/'native_stream/cold-catalog.json'
        if not path.is_file(): raise
        catalog = task.read(path, sha(path)); outcome.catalog_pair(catalog['catalog'], catalog['readback'], upstream)
        failure = root/'native_stream/failure.json'
        need(failure.is_file(), 'CHECKED_NATIVE_FAILURE_MISSING')
        refs['native_stream'] = dict(path=str(failure), pin=sha(failure)); native_status = 'failed_after_cold_catalog'
    refs['outcome'] = outcomes(group('outcome', dict(**catalog, native=refs['native_stream'], native_status=native_status)), catalog, native_status)
    fresh(); write(root/'report.json', dict(complete=native_status == 'complete', outputs=refs,
        native_status=native_status, outcome_complete=True, capability_demonstrated=False, architecture_winner=False,
        acceptance='author-checked'))
    return dict(path=str(root/'report.json'), pin=sha(root/'report.json'))
