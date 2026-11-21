"""Explicit proof gates for past-mask continuation; no live implementation changes."""
from pathlib import Path

from audit import checked_energy_training as previous
from audit import native_past_device_support as proof
from audit import legal_grouped_placement_training as original
from text.constellation_corpus import file_sha, need

CPU = ('native-past-device-cpu-v1-20261025', '0b0007c9f687a79a6e1fe4db5dd875927330075f6afce54fbfc37904249361f5')
COLD = ('native-past-device-cold-v1-20261025', '352e3d690cfcd6dbc45dd37bcc8fff24846a280084ffc3a306164202734d4b53')
NEW = ('model/native_past_continuation.py', 'audit/native_past_continuation_gate.py',
       'audit/native_past_continuation_training.py', 'audit/native_past_continuation_readback.py',
       'model/native_past_stream.py', 'model/native_past_training.py')
runtime = proof.device.runtime


def code():
    root = Path(__file__).resolve().parents[1]
    result = previous.code()
    result.update({name:file_sha(root/name) for name in (*NEW, *proof.NEW)})
    return result


def device_gate(a, device):
    first = proof.load(a.root/CPU[0], CPU[1], 'native-past-device-v1')
    cold = proof.load(a.root/COLD[0], COLD[1], 'native-past-device-cold-v1')
    current = runtime('cpu')
    need(first['device'] == cold['device'] == 'cpu' and first['code'] == cold['code']
         and cold['source_pin'] == CPU[1] and first['executed_updates'] == cold['replayed_updates'] == 12
         and first['candidate_restarts'] == 6 and cold['restart_count'] == 3
         and first['documents'] == cold['documents'] == 2 and first['targets'] == cold['targets'] == 32
         and first['source_state'] == cold['source_state'] and first['prior_cpu_pin'] == proof.CPU[1]
         and first['prior_cold_pin'] == proof.COLD[1] and first['runtime'] == cold['runtime'] == current,
         'PAST_DRIVER_CPU_DEVICE_PROOF')
    refs = dict(cpu=dict(path=str(a.root/CPU[0]), pin=CPU[1]), cpu_cold=dict(path=str(a.root/COLD[0]), pin=COLD[1]))
    if device == 'cpu': return refs
    need(device == 'cuda' and a.runtime and a.runtime_cold, 'PAST_DRIVER_CUDA_RUNTIME_REQUIRED')
    q = proof.load(a.runtime, a.runtime_pin, 'native-past-device-v1')
    c = proof.load(a.runtime_cold, a.runtime_cold_pin, 'native-past-device-cold-v1')
    need(q['device'] == c['device'] == 'cuda' and q['cuda_producer_exact'] and c['gpu_qualified']
         and c['source_pin'] == a.runtime_pin and q['code'] == c['code'] == first['code']
         and q['program_proof'] == dict(path=str(a.root/COLD[0]), pin=COLD[1])
         and q['executed_updates'] == 30 and q['candidate_restarts'] == 15
         and c['replayed_updates'] == 120 and c['restart_count'] == 6
         and q['documents'] == c['documents'] == 5 and q['targets'] == c['targets'] == 66
         and q['source_state'] == c['source_state'] == first['source_state']
         and q['runtime'] == c['runtime'] and all(q['runtime'][k] == v for k,v in current.items()),
         'PAST_DRIVER_CUDA_RUNTIME')
    refs.update(cuda=dict(path=str(a.runtime), pin=a.runtime_pin),
                cuda_cold=dict(path=str(a.runtime_cold), pin=a.runtime_cold_pin), runtime=q['runtime'])
    return refs


def gpu_gate(a, execution, manifest):
    need(a.cpu_qualification and a.cpu_qualification_pin, 'PAST_DRIVER_CPU_CONTINUATION_REQUIRED')
    cpu = original.pinned(a.cpu_qualification, a.cpu_qualification_pin)
    original.physical(a.cpu_qualification, cpu)
    need(cpu['complete'] and cpu['same_complete_comparison'] and cpu['device'] == 'cpu'
         and cpu['mixed_branch_roles'] == ['completed', 'partial', 'fresh'] and cpu['execution'] == execution
         and cpu['implementation'] == 'past_mask' and cpu['candidate_class_at_all_boundaries']
         and all(v['continuation'] == 'NativePastContinuation' for v in cpu['constructions']),
         'PAST_DRIVER_CPU_CONTINUATION')
    if a.scope == 'full':
        need(manifest is not None and a.qualification and a.qualification_cold and a.match,
             'PAST_DRIVER_CUDA_CONTINUATION_REQUIRED')
        first = original.pinned(a.qualification, a.qualification_pin)
        cold = original.pinned(a.qualification_cold, a.qualification_cold_pin)
        match = original.pinned(a.match, a.match_pin)
        for root, report in ((a.qualification, first), (a.qualification_cold, cold), (a.match, match)):
            original.physical(root, report)
        need(first['complete'] and cold['complete'] and first['binding'] == cold['binding']
             and first['binding']['device'] == 'cuda' and first['binding']['scope'] == 'small'
             and first['execution']['code'] == cold['execution']['code'] == match['execution'] == execution
             and first['execution']['resume'] and cold['execution']['resume']
             and first['results_pin'] == cold['results_pin'] == match['results_pin']
             and cold['previous_pin'] == match['candidate_pin'] == a.qualification_pin
             and match['cold_pin'] == a.qualification_cold_pin and match['device'] == 'cuda'
             and match['same_complete_comparison'] and match['candidate_class_at_all_boundaries']
             and match['mixed_branch_roles'] == ['completed', 'partial', 'fresh']
             and first['execution']['implementation'] == cold['execution']['implementation'] == match['implementation'] == 'past_mask'
             and first['constructions'] == cold['constructions'] == match['constructions']
             and all(v['continuation'] == 'NativePastContinuation' for v in match['constructions']),
             'PAST_DRIVER_CUDA_CONTINUATION')
        previous.mixed.terminal_owners(manifest['owners'])
