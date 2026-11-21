"""Read back a prepared owner binding against native process and evidence bytes."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import checked_pipeline_authority as contract
from audit.surface_device_queue import need, sha, write
from claims import process_handoff as process


def native(cfg):
    """Separate /proc parser, including every thread's child list and PID handle."""
    observed = {}
    for role in cfg['stop_order']:
        expected = cfg['owners'][role]; root = Path('/proc')/str(expected['pid'])
        stat = (root/'stat').read_text().rsplit(')', 1)[1].split()
        children = set()
        for task in (root/'task').iterdir():
            try:children.update(map(int, (task/'children').read_text().split()))
            except FileNotFoundError:pass
        raw = (root/'cmdline').read_bytes()
        row = dict(pid=expected['pid'], starttime=stat[19], parent=int(stat[1]),
                   children=sorted(children), command=hashlib.sha256(raw).hexdigest())
        need(row == expected and stat[0] in ('R', 'S', 'D'), 'CHECKED_PIPELINE_BACK_NATIVE_OWNER')
        args = [x.decode() for x in raw.split(b'\0') if x]
        need(args[:2] == [str(contract.REPO/'.venv/bin/python'), '-I'], 'CHECKED_PIPELINE_BACK_RUNTIME')
        driver = Path(args[2]).relative_to(contract.REPO/'scripts').as_posix()
        need(sha(args[2]) == cfg['code'][driver], 'CHECKED_PIPELINE_BACK_NATIVE_DRIVER')
        waits = []
        for fd in (root/'fd').iterdir():
            if fd.readlink().as_posix() != 'anon_inode:[pidfd]':continue
            fields = dict(line.split(':', 1) for line in (root/'fdinfo'/fd.name).read_text().splitlines())
            waits.append(int(fields['Pid'].strip()))
        if role in cfg['wait_dependencies']:
            parent = cfg['wait_dependencies'][role]
            need(waits == [cfg['owners'][parent]['pid']], 'CHECKED_PIPELINE_BACK_NATIVE_WAIT')
        observed[role] = dict(identity=row, state=stat[0], pidfd=sorted(waits))
    return observed


def independent_links(cfg):
    values = {}
    for role, ref in cfg['authorities'].items():
        need(sha(ref['path']) == ref['pin'], 'CHECKED_PIPELINE_BACK_AUTHORITY_BYTES')
        value = json.loads(Path(ref['path']).read_bytes()); values[role] = value
        expected = {k:value[k] for k in ('stages', 'answer_stages', 'decoder_stages', 'policy',
            'counts', 'evaluation', 'decoder_train', 'decoder_updates', 'execution') if k in value}
        need(cfg['original_scopes'][role] == expected, 'CHECKED_PIPELINE_BACK_SCIENTIFIC_SCOPE')
        launch_ref = cfg['launches'][role]
        need(sha(launch_ref['path']) == launch_ref['pin'], 'CHECKED_PIPELINE_BACK_LAUNCH_BYTES')
        launch = json.loads(Path(launch_ref['path']).read_bytes())
        need(launch['pid'] == cfg['owners'][role]['pid']
             and str(launch['starttime']) == cfg['owners'][role]['starttime']
             and launch['authority'] == ref['pin'], 'CHECKED_PIPELINE_BACK_LAUNCH')
        if role in cfg['wait_dependencies']:
            parent = cfg['wait_dependencies'][role]
            wait = value['wait']; up = cfg['owners'][parent]
            need(wait == launch['wait'] and wait['pid'] == up['pid'] and wait['starttime'] == up['starttime']
                 and Path(wait['path'])/'launch.json' == Path(cfg['launches'][parent]['path'])
                 and wait['launch_pin'] == cfg['launches'][parent]['pin'], 'CHECKED_PIPELINE_BACK_WAIT_LINK')
    counts = values['coordinator']['counts']
    need(set(counts) == {'shared', 'own_slot', 'whole_proposals'} and
         all(v['documents'] == 91540 and v['atoms'] == 6547176 and len(v['windows']) == 6
             for v in counts.values()), 'CHECKED_PIPELINE_BACK_COUNTS')
    need(values['coordinator']['evaluation']['cases'] == 23513
         and values['coordinator']['evaluation']['trajectories'] == 564312
         and values['coordinator']['decoder_train']['atoms'] == 6547176
         and all(values[role]['policy']['query_cases'] == 170 for role in
                 ('task', 'paired', 'free_answer', 'native_stream', 'outcome')),
         'CHECKED_PIPELINE_BACK_DENOMINATORS')
    return dict(architecture_populations=counts, legal_query_cases=23513, legal_trajectories=564312,
        original_task_queries=170, stages={role:len(cfg['original_scopes'][role].get('stages', []))
        for role in contract.WAIT}, answer_stages=len(values['coordinator']['answer_stages']),
        decoder_stages=len(values['coordinator']['decoder_stages']))


def run(a):
    began = tick = time.perf_counter()
    need(sha(a.input/'report.json') == a.pin, 'CHECKED_PIPELINE_BACK_REPORT_PIN')
    report = json.loads((a.input/'report.json').read_bytes())
    need(report['complete'] and report['process_signals'] == report['jobs_started'] == 0
         and report['retirement_ready'] is False and report['successor_ready'] is False,
         'CHECKED_PIPELINE_BACK_PREPARED')
    for name, pin in report['files'].items():
        need(sha(a.input/name) == pin, 'CHECKED_PIPELINE_BACK_FILE_PIN')
    need(sha(a.input/'authority.json') == report['authority'], 'CHECKED_PIPELINE_BACK_AUTHORITY_PIN')
    cfg = json.loads((a.input/'authority.json').read_bytes())
    expected, inputs, inherited_fresh = contract.derive(); contract.scope(cfg, expected)
    need(cfg['code'] == report['code'], 'CHECKED_PIPELINE_BACK_CODE')
    saved_inputs = json.loads((a.input/'inputs.json').read_bytes())
    # Stat identities detect mutation during one invocation. Across restarts,
    # publication may replace a file with the same immutable content-addressed bytes.
    durable = lambda rows:{p:{k:v[k] for k in ('pin', 'bytes')} for p,v in rows.items()}
    need(durable(inputs.files) == durable(saved_inputs), 'CHECKED_PIPELINE_BACK_INPUT_INVENTORY')
    phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
    before = native(cfg); scope = independent_links(cfg)
    phases['native_before'] = time.perf_counter()-tick; tick = time.perf_counter()
    a.output.mkdir(exist_ok=False); controls = {}

    def reject(name, fn, message):
        try:fn()
        except ValueError as exc:
            need(message in str(exc), 'CHECKED_PIPELINE_BACK_WRONG_REFUSAL:'+name)
            controls[name] = str(exc)
        else:raise ValueError('CHECKED_PIPELINE_BACK_ACCEPTED:'+name)

    mutations = (
        ('missing_waiter', lambda c:c['owners'].pop('outcome'), 'owners'),
        ('missing_placement_parent', lambda c:c['owners'].pop('placement'), 'owners'),
        ('changed_start', lambda c:c['owners']['worker'].update(starttime='0'), 'owners'),
        ('changed_command', lambda c:c['owners']['worker'].update(command='0'*64), 'owners'),
        ('unregistered_child', lambda c:c['owners']['worker']['children'].append(1), 'owners'),
        ('wrong_wait_dependency', lambda c:c['wait_dependencies'].update(outcome='paired'), 'wait_dependencies'),
        ('dropped_stage', lambda c:c['original_scopes']['outcome']['stages'].pop(), 'original_scopes'),
        ('fewer_training_atoms', lambda c:c['original_scopes']['coordinator']['counts']['shared'].update(atoms=1), 'original_scopes'),
        ('fewer_query_cases', lambda c:c['original_scopes']['free_answer']['policy'].update(query_cases=1), 'original_scopes'),
        ('missing_cpu_qualification', lambda c:c['candidate_qualifications'].pop('match'), 'candidate_qualifications'),
        ('changed_source', lambda c:c['code'].update({contract.NEW[0]:'0'*64}), 'code'),
        ('protected_process_retired', lambda c:c['owners'].update(protected=next(iter(c['protected'].values()))), 'owners'),
        ('lost_completed_stage', lambda c:c['completed_stages'].clear(), 'completed_stages'),
        ('pretend_retirement_ready', lambda c:c.update(retirement_ready=True), 'retirement_ready'),
    )
    for name, change, field in mutations:
        bad = deepcopy(cfg); change(bad); dest = a.output/(name+'.json'); write(dest, bad)
        reject(name, lambda dest=dest:contract.scope(json.loads(dest.read_bytes()), expected), field)
    bad = deepcopy(cfg); bad['wait_dependencies']['outcome'] = 'paired'
    reject('actual_kernel_wait', lambda:contract.live(bad), 'ACTUAL_WAIT')
    rows = list(cfg['owners'].values()); rows = [r for r in rows if r['pid'] != cfg['owners']['placement']['pid']]
    reject('actual_missing_descendant', lambda:process.capture(rows, [r['pid'] for r in rows]), 'UNDECLARED_CHILD')
    rows = list(cfg['owners'].values())
    reject('actual_child_before_parent', lambda:process.capture(rows, list(reversed([r['pid'] for r in rows]))), 'PARENT_ORDER')
    reject('not_an_execution_authority', lambda:contract.require_executable(cfg), 'NOT_EXECUTABLE')
    source = a.output/'corrupt-source.json'; source.write_bytes((a.input/'authority.json').read_bytes()+b' ')
    reject('actual_corrupt_bytes', lambda:contract.Inputs().add(source, report['authority']), 'INPUT_PIN')
    stable = a.output/'within-process-source.json'; stable.write_bytes((a.input/'authority.json').read_bytes())
    cache = contract.Inputs(); cache.add(stable, report['authority'])
    stat = stable.stat(); os.utime(stable, ns=(stat.st_atime_ns, stat.st_mtime_ns+1000000))
    reject('within_process_changed_stamp', cache.fresh, 'INPUT_CHANGED')
    phases['negative_controls'] = time.perf_counter()-tick; tick = time.perf_counter()
    after = native(cfg); live = contract.live(cfg); inputs.fresh(); inherited_fresh()
    need(all(before[r]['identity'] == after[r]['identity'] for r in cfg['owners']), 'CHECKED_PIPELINE_BACK_OWNER_CHANGED')
    need('torch' not in sys.modules, 'CHECKED_PIPELINE_BACK_MODEL_IMPORT')
    phases['native_after'] = time.perf_counter()-tick; seconds = time.perf_counter()-began
    need(.9 <= sum(phases.values())/seconds <= 1.001, 'CHECKED_PIPELINE_BACK_PHASES')
    result = dict(complete=True, source=dict(path=str(a.input), pin=a.pin), authority=report['authority'],
        code=cfg['code'], all_bytes_exact=True, native_owner_closure_exact=True, native_wait_chain_exact=True,
        scientific_populations_preserved=True, original_scopes=scope, controls=controls, before=before, after=after,
        protected=live['protected'], explicit_input_files=len(inputs.files),
        explicit_input_bytes=sum(v['bytes'] for v in inputs.files.values()),
        process_signals=0, jobs_started=0, retirement_ready=False, successor_ready=False,
        files={str(p.relative_to(a.output)):sha(p) for p in a.output.iterdir() if p.is_file()},
        phases=phases, seconds=seconds, acceptance='author-checked', number_status='measured')
    write(a.output/'report.json', result); pin = sha(a.output/'report.json')
    print(json.dumps(dict(pin=pin, controls=len(controls), seconds=seconds)), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, required=True); p.add_argument('--pin', required=True)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    try:run(a)
    except BaseException as error:
        if a.output.exists():write(a.output/'failure.json', dict(error=repr(error)))
        raise
