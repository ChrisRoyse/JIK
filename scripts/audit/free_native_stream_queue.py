"""After sealed free answers, qualify and run the bounded native measurement path."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import select
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import free_answer_queue as prior
from audit.surface_device_queue import check_owner, identity, need, sha, stamp, write

P = prior.P; REPO = prior.REPO; read = prior.read
SELF = 'audit/free_native_stream_queue.py'
LOCK = REPO / '.lease/free-native-stream-successor'
WAIT = P / 'free-answer-successor-queue-v1-20261025'
PARENT = dict(path=str(P / 'free-answer-successor-authority-v1-20261025/authority.json'),
              pin='6c6844097706be0ceacf2ea7650b6d9e326c9d8bb4d6cd0e85e93173d8c9b5b8')
STORAGE = dict(path=str(P / 'free-native-stream-storage-proof-v3-20261025/report.json'),
               pin='abb103cf2d32c3428531374ae4c3c9db078c760fe2d69e3d4986b3a10bba87a2')
NEW = ('model/free_answer_catalog.py', 'audit/free_answer_catalog.py', 'audit/free_answer_catalog_readback.py',
       'text/free_catalog_native_work.py', 'audit/free_catalog_native_work_readback.py',
       'model/free_native_stream.py', 'text/free_native_stream_measure.py', 'audit/free_native_stream_readback.py', SELF)
STAGES = ('qualification-measure', 'qualification-cold', 'qualification-readback',
          'catalog', 'catalog-readback', 'work', 'work-readback', 'measure', 'cold', 'readback')
POLICY = dict(query_cases=170, qualification_inputs=15, qualification_windows=127, instruments=6,
    device='canonical_cuda', source='full_original_task_population', all_decoder_arms=True, all_proposals=True,
    complete_window_coverage=True, reference_visible=False, total_work_cap=None, automatic_retry=False,
    wait='actual_free_answer_coordinator_exit_and_complete_cold_reports',
    serving=False, semantic_acceptance=False, retention_owner='ChrisRoyse/MNLM#29')


def owner_fd(fd):
    need(type(fd) is int and fd >= 0, 'NATIVE_QUEUE_OWNER_FD')
    actual = os.fstat(fd); expected = LOCK.stat()
    need((actual.st_dev, actual.st_ino) == (expected.st_dev, expected.st_ino), 'NATIVE_QUEUE_OWNER_IDENTITY')
    with LOCK.open('a+b') as other:
        try:
            fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise ValueError('NATIVE_QUEUE_OWNER_UNLOCKED')


def base():
    parent, _, _, fresh = prior.authenticate(**PARENT); fresh()
    proof = read(**STORAGE)
    need(proof['complete'] is True and proof['scope'] == 'real_canonical_storage_and_work_preflight_only'
         and proof['all_storage_vector_bytes_exact'] and proof['all_storage_traces_exact']
         and proof['generated_measurement_pending'] and not proof['gpu_measurement_executed']
         and len(proof['controls']) == 10 and all(c['refused'] for c in proof['controls']), 'NATIVE_QUEUE_STORAGE_PROOF')
    work, cold = proof['work'], proof['work_readback']
    first = read(Path(work['path']) / 'report.json', work['pin'])
    second = read(Path(cold['path']) / 'report.json', cold['pin'])
    need(first['complete'] and second['complete'] and second['input'] == work
         and first['inputs'] == second['inputs'] == POLICY['qualification_inputs']
         and sum(v['windows'] for v in first['instruments'].values()) == POLICY['qualification_windows']
         and len(first['instruments']) == POLICY['instruments']
         and second['all_batch_members_and_windows_exact'] and second['all_source_denominators_retained']
         and first['source_counts'] == second['source_counts'], 'NATIVE_QUEUE_QUALIFICATION_WORK')
    codes = dict(parent['code'])
    for source in (proof, first, second):
        for n, h in source['code'].items():
            need(n not in codes or codes[n] == h, 'NATIVE_QUEUE_CODE_CONFLICT'); codes[n] = h
    for n in NEW:
        h = sha(REPO / 'scripts' / n)
        need(n not in codes or codes[n] == h, 'NATIVE_QUEUE_NEW_CODE_CONFLICT'); codes[n] = h
    need(all(sha(REPO / 'scripts' / n) == h for n, h in codes.items()), 'NATIVE_QUEUE_CODE')
    files = {Path(PARENT['path']): PARENT['pin'], Path(STORAGE['path']): STORAGE['pin'],
             Path(work['path']) / 'report.json': work['pin'], Path(cold['path']) / 'report.json': cold['pin']}
    for n, ref in first['files'].items():
        path = Path(work['path']) / n
        need(path.resolve().is_relative_to(Path(work['path']).resolve()), 'NATIVE_QUEUE_WORK_PATH')
        need(path.stat().st_size == ref['bytes'], 'NATIVE_QUEUE_WORK_BYTES'); files[path] = ref['sha256']
    need(all(sha(p) == h for p, h in files.items()), 'NATIVE_QUEUE_SOURCE_FILES')
    return codes, files, work, cold


def prepare(output):
    codes, _, work, cold = base(); p = WAIT / 'launch.json'; launch = read(p, sha(p))
    need(launch['authority'] == PARENT['pin'] and launch['driver_pin'] == codes['audit/free_answer_queue.py'],
         'NATIVE_QUEUE_PREDECESSOR_LAUNCH')
    wait = dict(path=str(WAIT), pid=launch['pid'], starttime=str(launch['starttime']), launch_pin=sha(p))
    check_owner(wait); need(identity(wait['pid']) == wait['starttime'], 'NATIVE_QUEUE_PREPARE_LIVE')
    output.mkdir(exist_ok=False)
    write(output / 'authority.json', dict(schema='free-native-stream-successor-v1', parent=PARENT, storage=STORAGE,
        work=work, work_readback=cold, wait=wait, code=codes, stages=list(STAGES), policy=POLICY))
    return sha(output / 'authority.json')


def authenticate(path, pin):
    cfg = read(path, pin); codes, files, work, cold = base()
    need(set(cfg) == {'schema', 'parent', 'storage', 'work', 'work_readback', 'wait', 'code', 'stages', 'policy'}
         and cfg['schema'] == 'free-native-stream-successor-v1' and cfg['parent'] == PARENT
         and cfg['storage'] == STORAGE and cfg['work'] == work and cfg['work_readback'] == cold
         and cfg['code'] == codes and cfg['stages'] == list(STAGES) and cfg['policy'] == POLICY, 'NATIVE_QUEUE_AUTHORITY')
    wait = cfg['wait']; need(wait['path'] == str(WAIT), 'NATIVE_QUEUE_WAIT_PATH'); check_owner(wait)
    launch = read(WAIT / 'launch.json', wait['launch_pin'])
    need(launch['authority'] == PARENT['pin'] and launch['driver_pin'] == codes['audit/free_answer_queue.py'],
         'NATIVE_QUEUE_PREDECESSOR_LAUNCH')
    files[Path(path)] = pin; files[WAIT / 'launch.json'] = wait['launch_pin']
    stamps = {p: stamp(p) for p in files}
    def fresh():
        need(all(stamp(p) == s for p, s in stamps.items()), 'NATIVE_QUEUE_SOURCE_CHANGED')
        need(all(sha(REPO / 'scripts' / n) == h for n, h in codes.items()), 'NATIVE_QUEUE_CODE_CHANGED')
        check_owner(wait)
    fresh(); return cfg, fresh


def predecessor(cfg):
    check_owner(cfg['wait']); need(identity(cfg['wait']['pid']) is None, 'NATIVE_QUEUE_PREDECESSOR_LIVE')
    need(not (WAIT / 'failure.json').exists() and (WAIT / 'report.json').is_file(), 'NATIVE_QUEUE_PREDECESSOR_FAILED')
    p = WAIT / 'report.json'; parent = read(p, sha(p))
    need(parent['complete'] is True and parent['authority'] == PARENT['pin']
         and parent['driver_pin'] == cfg['code']['audit/free_answer_queue.py'] and parent['policy'] == prior.POLICY
         and parent['query_cases'] == 170 and parent['full_training'] is True and parent['free_generation_tested'] is True
         and parent['teacher_forced'] is False and parent['capability_demonstrated'] is False
         and [v['label'] for v in parent['outputs']] == list(prior.STAGES), 'NATIVE_QUEUE_PARENT_SCOPE')
    previous, _, _, fresh = prior.authenticate(**PARENT); fresh()
    need(read(WAIT / 'handoff.json', parent['handoff']) == prior.terminal(previous), 'NATIVE_QUEUE_PARENT_ANCESTRY')
    refs = {}; reports = {}
    for ref in parent['outputs']:
        need(Path(ref['path']) == WAIT / ref['label'] / 'report.json', 'NATIVE_QUEUE_PARENT_OUTPUT_PATH')
        refs[ref['label']] = dict(path=str(Path(ref['path']).parent), pin=ref['pin'])
        reports[ref['label']] = read(ref['path'], ref['pin'])
    for scope in ('qualification', 'full'):
        first, cold = reports[scope], reports[scope + '-readback']
        need(cold['input_pin'] == refs[scope]['pin'], 'NATIVE_QUEUE_PARENT_COLD_BINDING')
        prior.check_results(first, cold, cuda=True, qualification=scope == 'qualification')
    return dict(parent_pin=sha(p), source=refs['full'], readback=refs['full-readback'])


def execute(label, script, args, output, fd, fresh):
    owner_fd(fd); fresh()
    command = [sys.executable, '-I', str(REPO / 'scripts' / script), *args, '--output', str(output)]
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    need(env.get('CUDA_VISIBLE_DEVICES') != '', 'NATIVE_QUEUE_GPU_HIDDEN')
    with output.with_suffix('.log').open('xb') as log:
        child = subprocess.Popen(command, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log,
            stderr=subprocess.STDOUT, env=env, pass_fds=(fd,))
        write(output.with_suffix('.launch.json'), dict(pid=child.pid, starttime=identity(child.pid), command=command))
        status = child.wait(); log.flush(); os.fsync(log.fileno())
    need(status == 0, 'NATIVE_QUEUE_CHILD_FAILED:' + label); fresh()
    path = output / 'report.json'; pin = sha(path); report = read(path, pin)
    need(report['complete'] is True and report['capability_demonstrated'] is False, 'NATIVE_QUEUE_CHILD_SCOPE')
    return dict(label=label, path=str(output), pin=pin), report


def native_triplet(scope, work, cold, call):
    args = ['--work', work['path'], '--pin', work['pin'], '--work-readback', cold['path'], '--work-readback-pin', cold['pin']]
    prefix = scope + '-' if scope else ''
    first, r = call(prefix + 'measure', 'text/free_native_stream_measure.py', args)
    second, c = call(prefix + 'cold', 'text/free_native_stream_measure.py',
        args + ['--reference', first['path'], '--reference-pin', first['pin']])
    last, checked = call(prefix + 'readback', 'audit/free_native_stream_readback.py',
        ['--input', first['path'], '--pin', first['pin'], '--cold', second['path'], '--cold-pin', second['pin']])
    need(r['work'] == c['work'] == checked['work'] == work and r['work_readback'] == c['work_readback'] == cold
         and r['gpu_used'] is True and c['gpu_used'] is True and r['cold_reference'] is None
         and c['cold_reference'] == dict(path=first['path'], pin=first['pin'])
         and checked['input'] == dict(path=first['path'], pin=first['pin'])
         and checked['cold'] == dict(path=second['path'], pin=second['pin'])
         and all(checked[k] is True for k in ('all_native_windows_exact', 'all_cold_vector_bytes_exact',
              'all_traces_exact', 'all_input_membership_exact', 'all_source_denominators_retained')),
         'NATIVE_QUEUE_READBACK_BINDING')
    return last, checked


def run(a):
    cfg, fresh = authenticate(a.authority, a.pin); proof = read(a.proof / 'report.json', a.proof_pin)
    need(proof['complete'] is True and proof['authority'] == a.pin and proof['code'] == cfg['code']
         and proof['real_work_exercised'] is True and proof['ownership_controls_passed'] is True
         and proof['gpu_executed'] is False, 'NATIVE_QUEUE_PROOF')
    need('torch' not in sys.modules, 'NATIVE_QUEUE_EARLY_TORCH')
    with LOCK.open('a+b') as owner:
        fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB); a.output.mkdir(exist_ok=False)
        write(a.output / 'launch.json', dict(pid=os.getpid(), starttime=identity(os.getpid()), authority=a.pin,
            driver_pin=sha(__file__), proof=a.proof_pin, wait=cfg['wait']))
        def event(stage, **values):
            with (a.output / 'events.jsonl').open('a') as f:
                f.write(json.dumps(dict(stage=stage, time=time.time(), **values), sort_keys=True) + '\n')
                f.flush(); os.fsync(f.fileno())
        wait = cfg['wait']; fresh()
        if identity(wait['pid']) == wait['starttime']:
            try:
                fd = os.pidfd_open(wait['pid'])
            except ProcessLookupError:
                pass
            else:
                try:
                    check_owner(wait); need('torch' not in sys.modules, 'NATIVE_QUEUE_EARLY_TORCH')
                    event('waiting', owner=wait, method='kernel_pidfd', torch_loaded=False)
                    select.select([fd], [], [])
                finally:
                    os.close(fd)
        began = tick = time.perf_counter(); fresh(); handoff = predecessor(cfg)
        write(a.output / 'handoff.json', handoff); phases = dict(handoff=time.perf_counter() - tick); outputs = []
        def call(label, script, args):
            tick = time.perf_counter(); event('launching', label=label)
            ref, value = execute(label, script, args, a.output / label, owner.fileno(), fresh)
            outputs.append(ref); phases[label] = time.perf_counter() - tick; event('completed', **ref)
            return ref, value
        native_triplet('qualification', cfg['work'], cfg['work_readback'], call)
        src, rb = handoff['source'], handoff['readback']
        cat, r = call('catalog', 'audit/free_answer_catalog.py',
            ['--source', src['path'], '--source-pin', src['pin'], '--readback', rb['path'], '--readback-pin', rb['pin']])
        cold, cr = call('catalog-readback', 'audit/free_answer_catalog_readback.py', ['--input', cat['path'], '--pin', cat['pin']])
        need(r['full_query'] is True and r['full_training'] is True and r['scope'] == POLICY['source']
             and r['evaluated_cases'] == r['declared_cases'] == 170 and r['source'] == src and r['readback'] == rb
             and cr['input'] == dict(path=cat['path'], pin=cat['pin']) and cr['counts'] == r['counts']
             and cr['population_coverage_exact'] is True, 'NATIVE_QUEUE_FULL_CATALOG')
        need(r['counts']['unique_measurement_inputs'] > 0, 'NATIVE_QUEUE_NO_COMPLETE_ATOMS_FOR_MEASUREMENT')
        work, wr = call('work', 'text/free_catalog_native_work.py',
            ['--catalog', cat['path'], '--catalog-pin', cat['pin'], '--readback', cold['path'], '--readback-pin', cold['pin']])
        wc, wcr = call('work-readback', 'audit/free_catalog_native_work_readback.py', ['--input', work['path'], '--pin', work['pin']])
        need(wr['full_query'] is True and wr['source_counts'] == wcr['source_counts'] == r['counts']
             and wcr['input'] == dict(path=work['path'], pin=work['pin'])
             and wcr['all_batch_members_and_windows_exact'] is True, 'NATIVE_QUEUE_FULL_WORK')
        last, measured = native_triplet('', dict(path=work['path'], pin=work['pin']), dict(path=wc['path'], pin=wc['pin']), call)
        need(measured['source_counts'] == r['counts'], 'NATIVE_QUEUE_FINAL_DENOMINATORS')
        fresh(); seconds = time.perf_counter() - began
        need([v['label'] for v in outputs] == list(STAGES)
             and .9 <= sum(phases.values()) / seconds <= 1.001, 'NATIVE_QUEUE_PHASE_COVERAGE')
        write(a.output / 'report.json', dict(complete=True, authority=a.pin, proof=a.proof_pin, driver_pin=sha(__file__),
            handoff=sha(a.output / 'handoff.json'), outputs=outputs, policy=POLICY, source_counts=r['counts'],
            full_query=True, native_measurement_and_cold_readback_complete=True, native_guard_scores_pending=True,
            outcome_checks_pending=True, semantic_validity_established=False, capability_demonstrated=False,
            serving=False, architecture_winner=False, phases=phases, seconds_after_wait=seconds, acceptance='author-checked'))
        event('terminal', pin=sha(a.output / 'report.json'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--prepare', action='store_true')
    for n in ('authority', 'proof', 'output'):
        p.add_argument('--' + n, type=Path)
    p.add_argument('--pin'); p.add_argument('--proof-pin'); a = p.parse_args()
    try:
        if a.prepare:
            print(json.dumps(dict(pin=prepare(a.output))), flush=True)
        else:
            run(a)
    except BaseException as exc:
        if a.output is not None and a.output.exists():
            write(a.output / 'failure.json', dict(error=repr(exc)))
        raise
