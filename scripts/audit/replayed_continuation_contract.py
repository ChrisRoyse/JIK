"""Explicit replay proof gates and reversible bindings to the original driver."""
from contextlib import contextmanager
from pathlib import Path

from audit import checked_energy_training as driver
from audit import replayed_energy_device_support as proof
from model.replayed_energy_continuation import ReplayedEnergyContinuation
from text.constellation_corpus import file_sha, need

CPU = ('replayed-energy-device-cpu-v1-20261025',
       'bdfe2b3e137187c4fbf791d2bc5072176d8e906b2ac5d547d926e01376afc950')
COLD = ('replayed-energy-device-cold-v1-20261025',
        '5a635cf9ff2a6be80f67dec9837f9fcec866e031c23e97444b468e2c45d71738')
NEW = ('model/replayed_energy_continuation.py', 'audit/replayed_continuation_contract.py',
       'audit/replayed_continuation_training.py', 'audit/replayed_continuation_readback.py')
ORIGINAL = {n:getattr(driver,n) for n in ('code','energy_gate','gpu_gate','CheckedEnergyContinuation')}


def code():
    result = ORIGINAL['code']()
    names = (*NEW, *proof.NEW, 'model/replayed_energy_score.py', 'model/energy_score_program.py',
             'model/transient_energy_score.py')
    result.update({n:file_sha(proof.REPO/n) for n in names})
    return result


def load(root, pin, schema):
    row = driver.original.pinned(root, pin)
    need(row['schema'] == schema and row['complete'] and row['code'] == code()
         and not row['promoted'], 'REPLAY_CONTINUATION_PROOF')
    driver.original.physical(root, row)
    return row


def experiment(row):
    ref = row['experiment']
    root = Path(ref['path']); value = driver.original.pinned(root, ref['pin'])
    driver.original.physical(root, value)
    need(value['complete'] and value['execution']['code'] == row['code']
         and value['execution']['implementation'] == 'checked_energy', 'REPLAY_CONTINUATION_EXPERIMENT')
    return root, value


def device_gate(a, device):
    first = proof.load(a.root/CPU[0], CPU[1], 'replayed-energy-device-v1')
    cold = proof.load(a.root/COLD[0], COLD[1], 'replayed-energy-device-cold-v1')
    proof.program_gate(dict(path=str(a.root/COLD[0]), pin=COLD[1]), first['code'])
    current = proof.helper.runtime('cpu')
    need(first['runtime'] == cold['runtime'] == current, 'REPLAY_CONTINUATION_CPU_RUNTIME')
    refs = dict(cpu=dict(path=str(a.root/CPU[0]),pin=CPU[1]),
                cpu_cold=dict(path=str(a.root/COLD[0]),pin=COLD[1]))
    if device == 'cpu': return refs
    need(device == 'cuda' and a.runtime and a.runtime_cold, 'REPLAY_CONTINUATION_CUDA_REQUIRED')
    q = proof.load(a.runtime,a.runtime_pin,'replayed-energy-device-v1')
    c = proof.load(a.runtime_cold,a.runtime_cold_pin,'replayed-energy-device-cold-v1')
    need(q['device'] == c['device'] == 'cuda' and q['cuda_producer_exact'] and c['gpu_qualified']
         and q['code'] == c['code'] == first['code'] and c['source_pin'] == a.runtime_pin
         and q['program_proof'] == refs['cpu_cold']
         and q['documents'] == 5 and q['targets'] == 66 and q['executed_updates'] == 30
         and q['candidate_restarts'] == 15 and c['replayed_updates'] == 120 and c['restart_count'] == 6
         and q['source_state'] == c['source_state'] == first['source_state']
         and q['runtime'] == c['runtime'] and all(q['runtime'][k] == v for k,v in current.items()),
         'REPLAY_CONTINUATION_CUDA_RUNTIME')
    refs.update(cuda=dict(path=str(a.runtime),pin=a.runtime_pin),
        cuda_cold=dict(path=str(a.runtime_cold),pin=a.runtime_cold_pin),runtime=q['runtime'])
    return refs


def gpu_gate(a, execution, manifest):
    need(a.cpu_qualification and a.cpu_qualification_pin, 'REPLAY_DRIVER_CPU_CONTINUATION_REQUIRED')
    cpu = load(a.cpu_qualification,a.cpu_qualification_pin,'replayed-continuation-readback-v1')
    need(cpu['device'] == 'cpu' and cpu['same_complete_comparison']
         and cpu['mixed_branch_roles'] == ['completed','partial','fresh'] and cpu['code'] == execution,
         'REPLAY_CONTINUATION_CPU_SCOPE')
    if a.scope != 'full': return
    need(manifest is not None and a.qualification and a.qualification_cold and a.match,
         'REPLAY_CONTINUATION_FULL_REQUIRED')
    first = load(a.qualification,a.qualification_pin,'replayed-continuation-v1')
    cold = load(a.qualification_cold,a.qualification_cold_pin,'replayed-continuation-v1')
    match = load(a.match,a.match_pin,'replayed-continuation-readback-v1')
    _, q = experiment(first); _, c = experiment(cold)
    need(first['device'] == cold['device'] == match['device'] == 'cuda'
         and q['binding'] == c['binding'] and q['binding']['scope'] == 'small'
         and cold['previous_pin'] == match['candidate_pin'] == a.qualification_pin
         and match['cold_pin'] == a.qualification_cold_pin and q['results_pin'] == c['results_pin'] == match['results_pin']
         and q['execution']['resume'] == c['execution']['resume'] == match['boundary_pin']
         and match['same_complete_comparison'] and match['mixed_branch_roles'] == ['completed','partial','fresh']
         and first['constructions'] == cold['constructions'] == match['constructions'],
         'REPLAY_CONTINUATION_FULL_PROOF')
    driver.mixed.terminal_owners(manifest['owners'])


@contextmanager
def installed(owner, events):
    """A process-local adapter; predecessor files and every original check remain."""
    need(all(getattr(driver,n) is v for n,v in ORIGINAL.items()), 'REPLAY_DRIVER_ALREADY_INSTALLED')
    need(proof.replay.ACTIVE and proof.replay.forecaster.energy_loss is owner, 'REPLAY_DRIVER_OWNER')
    def make(*args):
        return ReplayedEnergyContinuation(*args,owner=owner,events=events)
    replacement = dict(code=code,energy_gate=device_gate,gpu_gate=gpu_gate,CheckedEnergyContinuation=make)
    for n,v in replacement.items(): setattr(driver,n,v)
    try: yield make
    finally:
        intact = all(getattr(driver,n) is v for n,v in replacement.items())
        for n,v in ORIGINAL.items(): setattr(driver,n,v)
        need(intact, 'REPLAY_DRIVER_BINDING_CHANGED')


def restored():
    need(all(getattr(driver,n) is v for n,v in ORIGINAL.items())
         and not proof.replay.ACTIVE and proof.replay.forecaster.energy_loss is proof.replay.ORIGINAL,
         'REPLAY_DRIVER_NOT_RESTORED')
