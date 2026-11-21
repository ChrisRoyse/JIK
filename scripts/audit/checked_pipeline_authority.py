"""Bind the current full owner closure without signalling or starting a job.

This is a prepared handoff input, not an executable retirement authorization.
The observation is immutable; a changed process tree needs a new observation.
"""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import free_answer_outcome_queue as prior
from audit.surface_device_queue import need, sha, stamp, write
from claims import process_handoff as process

P = prior.P
REPO = prior.REPO
OBSERVATION = dict(path=str(P/'phase214-observation.json'),
    pin='89908603a4a49865d6f1b636d718fdfdf76db3e4e95625d5f2c9687d47b3be4e')
ORDER = ('outcome', 'native_stream', 'free_answer', 'native_guard', 'paired', 'task',
         'coordinator', 'placement', 'worker')
WAIT = dict(task='coordinator', paired='task', native_guard='paired',
            free_answer='native_guard', native_stream='free_answer', outcome='native_stream')
NEW = ('audit/checked_pipeline_authority.py', 'audit/checked_pipeline_authority_readback.py')
CPU = {
    'device': ('checked-energy-device-cpu-v1-20261025', 'cd43687a354e8d7072cd00053c7937b22eb8347e16e531a44394363197857a19'),
    'device_cold': ('checked-energy-device-cold-v1-20261025', 'cadf71b6cd185563465fc1211d5f5584a29a90afc51ac8e9dc7387566fd37845'),
    'continuation': ('checked-energy-continuation-cpu-v1-20261025', '8f4527f95140d9f180992b5806e8163cc5e22d2a011216c170f69c3b0dbccc43'),
    'continuation_cold': ('checked-energy-continuation-cold-v1-20261025', '6c0cb908ee9cc7a2f7d6d5b9453f5c7ab4252adc556d5e571243834722e1cae4'),
    'match': ('checked-energy-continuation-match-v2-20261025', '5c091b6ed379e1671223538b10606e41400e2f19095c94a3c1a1d039f5731298'),
}


class Inputs:
    """Hash each distinct, explicitly named immutable file once per invocation."""
    def __init__(self):
        self.files = {}
        self.values = {}

    def add(self, path, pin, *, json_value=False):
        path = Path(path).resolve()
        need(path.is_relative_to(P) or path.is_relative_to(REPO/'scripts'), 'CHECKED_PIPELINE_PATH')
        key = str(path)
        if key in self.files:
            need(self.files[key]['pin'] == pin and stamp(path) == self.files[key]['stamp'],
                 'CHECKED_PIPELINE_INPUT_CONFLICT')
        else:
            before = stamp(path)
            raw = path.read_bytes() if json_value else None
            actual = hashlib.sha256(raw).hexdigest() if raw is not None else sha(path)
            need(actual == pin, 'CHECKED_PIPELINE_INPUT_PIN')
            need(stamp(path) == before, 'CHECKED_PIPELINE_INPUT_CHANGED')
            self.files[key] = dict(pin=pin, stamp=before, bytes=path.stat().st_size)
            if json_value:self.values[key] = json.loads(raw)
        if json_value and key not in self.values:
            raw = path.read_bytes()
            need(hashlib.sha256(raw).hexdigest() == pin, 'CHECKED_PIPELINE_JSON_PIN')
            self.values[key] = json.loads(raw)
        return deepcopy(self.values[key]) if json_value else None

    def read(self, ref):
        return self.add(ref['path'], ref['pin'], json_value=True)

    def physical(self, root, files):
        root = Path(root).resolve()
        for name, value in files.items():
            path = (root/name).resolve()
            need(path.is_relative_to(root), 'CHECKED_PIPELINE_RELATIVE_PATH')
            pin = value['sha256'] if isinstance(value, dict) else value
            self.add(path, pin)

    def fresh(self):
        for path, value in self.files.items():
            need(stamp(Path(path)) == value['stamp'], 'CHECKED_PIPELINE_INPUT_CHANGED')


def cpu_scope(reports):
    device, cold, first, second, match = (reports[k] for k in CPU)
    need(all(v['complete'] is True for v in reports.values()), 'CHECKED_PIPELINE_CPU_INCOMPLETE')
    need(device['device'] == cold['device'] == match['device'] == 'cpu'
         and device['all_exact'] and cold['all_exact']
         and device['executed_updates'] == 30 and cold['replayed_updates'] == 120
         and cold['restart_count'] == 6 and cold['source_pin'] == CPU['device'][1]
         and cold['code'] == device['code'], 'CHECKED_PIPELINE_CPU_DEVICE')
    need(match['same_complete_comparison'] and match['candidate_class_at_all_boundaries']
         and match['implementation'] == 'checked_energy'
         and match['mixed_branch_roles'] == ['completed', 'partial', 'fresh']
         and match['candidate_pin'] == second['previous_pin'] == CPU['continuation'][1]
         and CPU['continuation_cold'][1] == match['cold_pin'], 'CHECKED_PIPELINE_CPU_CONTINUATION')
    need(first['binding'] == second['binding'] and first['binding']['device'] == 'cpu'
         and first['results_pin'] == second['results_pin'] == match['results_pin']
         and first['execution']['code'] == second['execution']['code'] == match['execution']
         and first['execution']['completed_branches_reused'] == ['shared']
         and second['execution']['completed_branches_reused'] == ['shared'], 'CHECKED_PIPELINE_CPU_REUSE')


def derive():
    inputs = Inputs()
    obs = inputs.read(OBSERVATION)
    need(set(obs['nodes']) == set(ORDER) and len(obs['protected']) == 3, 'CHECKED_PIPELINE_OBSERVATION')
    nodes = obs['nodes']
    leaf, inherited_fresh = prior.authenticate(**{k:nodes['outcome']['authority'][k] for k in ('path', 'pin')})
    codes = dict(leaf['code'])
    authorities = {}; stages = {}; launches = {}; proofs = {}
    for role in ORDER:
        entry = nodes[role]
        driver = Path(entry['driver']).relative_to(REPO/'scripts').as_posix()
        need(driver in codes, 'CHECKED_PIPELINE_DRIVER_SOURCE')
        if 'authority' not in entry:
            need(role == 'worker', 'CHECKED_PIPELINE_MISSING_AUTHORITY')
            continue
        ref = {k:entry['authority'][k] for k in ('path', 'pin')}
        cfg = inputs.read(ref); authorities[role] = ref
        need(all(codes.get(n) == h for n, h in cfg['code'].items()), 'CHECKED_PIPELINE_PARENT_CODE')
        stages[role] = {k:cfg[k] for k in ('stages', 'answer_stages', 'decoder_stages', 'policy',
            'counts', 'evaluation', 'decoder_train', 'decoder_updates', 'execution') if k in cfg}
        launch_ref = {k:entry['launch'][k] for k in ('path', 'pin')}
        launched = inputs.read(launch_ref); launches[role] = launch_ref
        need(launched['pid'] == entry['process']['pid']
             and str(launched['starttime']) == entry['process']['starttime']
             and launched['driver_pin'] == codes[driver] and launched['authority'] == ref['pin'],
             'CHECKED_PIPELINE_LAUNCH_BINDING')
        if 'proof' in entry:
            proof_ref = {k:entry['proof'][k] for k in ('path', 'pin')}
            proof = inputs.read(proof_ref); proofs[role] = proof_ref
            need(proof['complete'] is True and proof['authority'] == ref['pin']
                 and proof['code'] == cfg['code'] and launched['proof'] == proof_ref['pin'],
                 'CHECKED_PIPELINE_EXISTING_PROOF')
        if role in WAIT:
            upstream = nodes[WAIT[role]]
            expected_wait = dict(path=upstream['arguments']['--output'], pid=upstream['process']['pid'],
                starttime=upstream['process']['starttime'], launch_pin=upstream['launch']['pin'])
            need(cfg['wait'] == launched['wait'] == expected_wait, 'CHECKED_PIPELINE_WAIT_BINDING')
    reports = {}; qualifications = {}
    for name, (folder, pin) in CPU.items():
        ref = dict(path=str(P/folder/'report.json'), pin=pin)
        report = inputs.read(ref); reports[name] = report; qualifications[name] = ref
        inputs.physical(P/folder, report['files'])
        source = report.get('code', report.get('execution', {}))
        source = source.get('code', source)
        for n, h in source.items():
            need(n not in codes or codes[n] == h, 'CHECKED_PIPELINE_CANDIDATE_CODE_CONFLICT')
            codes[n] = h
    cpu_scope(reports)
    for name in NEW:
        need(name not in codes, 'CHECKED_PIPELINE_NEW_CODE_CONFLICT')
        codes[name] = sha(REPO/'scripts'/name)
    for n, h in codes.items():inputs.add(REPO/'scripts'/n, h)
    completed_path = Path(nodes['coordinator']['arguments']['--output'])/'completed-prior-readback.json'
    completed_ref = dict(path=str(completed_path), pin=sha(completed_path))
    completed = inputs.read(completed_ref)
    completed_report = inputs.read(dict(path=str(Path(completed['path'])/'report.json'), pin=completed['pin']))
    need(completed_report['complete'] is True, 'CHECKED_PIPELINE_COMPLETED_STAGE')
    owners = {role:process.binding(nodes[role]['process']) for role in ORDER}
    protected = {key:process.binding(value) for key, value in obs['protected'].items()}
    cfg = dict(schema='checked-pipeline-owner-authority-v1', observation=OBSERVATION,
        boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), code=codes,
        inherited_source_files=len(leaf['code']), owners=owners, protected=protected, stop_order=list(ORDER),
        wait_dependencies=WAIT, current_job=nodes['worker']['arguments']['--output'],
        authorities=authorities, launches=launches, proofs=proofs, original_scopes=stages,
        completed_stages={'prior-readback':dict(receipt=completed_ref, result=completed)},
        candidate_qualifications=qualifications, candidate='checked_energy',
        readiness='owner_binding_only', retirement_ready=False, successor_ready=False,
        seal=None, seal_readback=None, successor=None, cuda_qualification=None,
        retention_owner='ChrisRoyse/MNLM#29')
    inherited_fresh(); inputs.fresh()
    return cfg, inputs, inherited_fresh


def scope(cfg, expected):
    for key in ('schema', 'observation', 'boot', 'readiness', 'retirement_ready', 'successor_ready',
                'seal', 'seal_readback', 'successor', 'cuda_qualification', 'retention_owner'):
        need(cfg.get(key) == expected[key], 'CHECKED_PIPELINE_SCOPE:'+key)
    for key in ('owners', 'protected', 'stop_order', 'wait_dependencies', 'current_job', 'authorities',
                'launches', 'proofs', 'original_scopes', 'candidate_qualifications', 'candidate',
                'completed_stages', 'code', 'inherited_source_files'):
        need(cfg.get(key) == expected[key], 'CHECKED_PIPELINE_BINDING:'+key)
    need(set(cfg) == set(expected), 'CHECKED_PIPELINE_FIELDS')


def pidfd_targets(pid):
    found = []
    for path in sorted((Path('/proc')/str(pid)/'fdinfo').iterdir()):
        for line in path.read_text().splitlines():
            if line.startswith('Pid:'):found.append(int(line.split()[1]))
    return sorted(found)


def live(cfg):
    need(Path('/proc/sys/kernel/random/boot_id').read_text().strip() == cfg['boot'], 'CHECKED_PIPELINE_BOOT')
    rows = process.capture(list(cfg['owners'].values()), [cfg['owners'][r]['pid'] for r in cfg['stop_order']])
    need([process.binding(r) for r in rows] == [cfg['owners'][r] for r in cfg['stop_order']]
         and all(r['state'] in ('R', 'S', 'D') for r in rows), 'CHECKED_PIPELINE_LIVE_CLOSURE')
    waits = {}
    for role, parent in cfg['wait_dependencies'].items():
        targets = pidfd_targets(cfg['owners'][role]['pid'])
        need(targets == [cfg['owners'][parent]['pid']], 'CHECKED_PIPELINE_ACTUAL_WAIT')
        waits[role] = targets
    protected = {}
    for key, old in cfg['protected'].items():
        row = process.process(old['pid'])
        need(row is None or process.binding(row) == old, 'CHECKED_PIPELINE_PROTECTED_IDENTITY')
        protected[key] = row
    for role, ref in cfg['launches'].items():
        root = Path(ref['path']).parent
        need(not any((root/name).exists() for name in ('report.json', 'failure.json')),
             'CHECKED_PIPELINE_OWNER_TERMINAL')
    need(not any((Path(cfg['current_job'])/n).exists() for n in ('report.json', 'failure.json')),
         'CHECKED_PIPELINE_WORKER_TERMINAL')
    return dict(owners=rows, pidfd_waits=waits, protected=protected)


def require_executable(cfg):
    need(cfg['readiness'] != 'owner_binding_only' and cfg['retirement_ready'] is True
         and cfg['successor_ready'] is True and cfg['seal'] and cfg['seal_readback'] and cfg['successor'],
         'CHECKED_PIPELINE_NOT_EXECUTABLE')
    raise ValueError('CHECKED_PIPELINE_EXECUTOR_NOT_IMPLEMENTED')


def prepare(output):
    began = tick = time.perf_counter(); cfg, inputs, inherited_fresh = derive()
    phases = dict(authentication=time.perf_counter()-tick); tick = time.perf_counter()
    before = live(cfg); gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
        '--format=csv,noheader'], text=True)
    phases['live_before'] = time.perf_counter()-tick; tick = time.perf_counter()
    output.mkdir(exist_ok=False)
    write(output/'authority.json', cfg); pin = sha(output/'authority.json')
    persisted = json.loads((output/'authority.json').read_bytes()); scope(persisted, cfg)
    write(output/'inputs.json', inputs.files)
    phases['publication'] = time.perf_counter()-tick; tick = time.perf_counter()
    after = live(persisted); inputs.fresh(); inherited_fresh()
    need('torch' not in sys.modules, 'CHECKED_PIPELINE_MODEL_IMPORT')
    phases['live_after'] = time.perf_counter()-tick
    seconds = time.perf_counter()-began
    need(.9 <= sum(phases.values())/seconds <= 1.001, 'CHECKED_PIPELINE_PHASES')
    report = dict(complete=True, authority=pin, code=cfg['code'], before=before, after=after, gpu=gpu,
        files={'authority.json':pin, 'inputs.json':sha(output/'inputs.json')},
        explicit_input_files=len(inputs.files), explicit_input_bytes=sum(v['bytes'] for v in inputs.files.values()),
        inherited_authentication_inventory_included=False, phases=phases, seconds=seconds,
        process_signals=0, jobs_started=0, retirement_ready=False, successor_ready=False,
        acceptance='author-checked', number_status='measured')
    write(output/'report.json', report)
    return dict(authority=pin, report=sha(output/'report.json'), seconds=seconds)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    try:print(json.dumps(prepare(a.output)), flush=True)
    except BaseException as error:
        if a.output.exists():write(a.output/'failure.json', dict(error=repr(error)))
        raise
