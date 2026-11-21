"""Queue the full-anchor measurement behind the running training pipeline (MNLM #12).

Blocks on the interleaved training manager's flock (~/mnlm/.lease/interleaved),
so nothing starts until the whole three-architecture pipeline has exited, and
keeps holding it so no training launch can race the measurement. Each GPU step
still takes the ordinary GPU lease itself and refuses if it is held or if any
compute process is resident. Steps run strictly in order; the first nonzero
exit stops the queue (fail closed, no retry). Every step's argv, start, end and
exit code are appended to events.jsonl (CPU steps: profiles, assay v2, assay v3); stdout/stderr go to one log per step.
"""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HOME = Path('/home/croyse/mnlm'); PY = str(HOME/'.venv/bin/python'); S = HOME/'scripts'
POP = Path('/zfs/hot/mnlm/anchors/a2-full-population-v1')
READ = Path('/zfs/hot/mnlm/readings/full-anchor-v1')
EV = Path('/zfs/archive/mnlm/evidence/fsv/12/full-anchor-v1-20261031')
MODELS = Path('/zfs/hot/mnlm/models/commissioned')
PUBLIC = 'e5-base-v2,all-mpnet-base-v2,pubmedbert-embeddings,finbert-mean,specter2-base,codebert-mean'
COMMISSIONED = ('natural-history', 'patent', 'regulatory', 'science', 'legal', 'biomedical', 'finance', 'software')


def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def main(population_pin, choice_pin):
    if sha(POP/'report.json') != population_pin: raise SystemExit('MNLM_FULL_QUEUE_POPULATION_PIN')
    choice = EV/'estimator-benchmark-v1/choice.json'
    if sha(choice) != choice_pin: raise SystemExit('MNLM_FULL_QUEUE_CHOICE_PIN')
    events = (EV/'queue-events.jsonl').open('a')
    def event(**v):
        events.write(json.dumps(dict(time=time.time(), **v))+'\n'); events.flush(); os.fsync(events.fileno())
    event(state='waiting', pid=os.getpid(), lock='interleaved')
    with open(HOME/'.lease/interleaved', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # blocks until the training manager exits
        event(state='lock-acquired', gpu=subprocess.run(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                                          '--format=csv'], capture_output=True, text=True).stdout)
        steps = [('public', [PY, '-I', str(S/'text/window_readings.py'), '--calibration', str(POP),
                             '--calibration-report-sha256', population_pin, '--lenses', PUBLIC, '--output', str(READ/'public')])]
        for m in COMMISSIONED:
            name = f'cs-{m}-v1'; plan = READ/f'plan-{name}'
            steps.append((name, [PY, '-I', str(S/'senses/commissioned_windows.py'), 'measure', '--calibration', str(POP),
                                 '--instrument', str(MODELS/name), '--plan', str(plan),
                                 '--plan-report-sha256', sha(plan/'report.json'), '--output', str(READ/name)]))
        steps.append(('profiles', [PY, '-I', str(S/'audit/full_anchor_profiles.py'), '--population', str(POP),
                                   '--population-pin', population_pin, '--public', str(READ/'public'), '--commissioned', str(READ),
                                   '--calibration500', '/zfs/hot/mnlm/anchors/a2-calibration500-v1',
                                   '--win32', str(EV/'win32-calibration500-windows-v1'), '--output', str(EV/'profiles-v1')]))
        steps.append(('assay', None)); steps.append(('assay-v3', None))
        for label, cmd in steps:
            if label == 'assay':
                cmd = [PY, '-I', str(S/'audit/conditional_admission_assay_v2.py'), '--profiles', str(EV/'profiles-v1'),
                       '--profiles-pin', sha(EV/'profiles-v1/report.json'), '--output', str(EV/'assay-v2')]
            if label == 'assay-v3':
                cmd = [PY, '-I', str(S/'audit/conditional_admission_assay_v3.py'), '--profiles', str(EV/'profiles-v1'),
                       '--profiles-pin', sha(EV/'profiles-v1/report.json'), '--choice', str(choice),
                       '--choice-pin', choice_pin, '--output', str(EV/'assay-v3')]
            event(state='start', step=label, argv=cmd)
            with (EV/f'{label}.log').open('x') as log:
                code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=HOME).returncode
            event(state='end', step=label, code=code)
            if code: event(state='stopped', step=label); raise SystemExit(f'MNLM_FULL_QUEUE_STEP_FAILED: {label} {code}')
        event(state='complete')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
