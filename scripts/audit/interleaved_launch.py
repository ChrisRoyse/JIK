"""Write the interleaved-order authority, then run source proof -> full pipeline.

  python -I interleaved_launch.py --authority   # pin code + GPU probes
  python -I interleaved_launch.py --launch      # detached manager
"""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, '/home/croyse/mnlm/scripts')
from audit.surface_device_queue import identity, need, sha, write
from audit import interleaved_runtime as runtime

P = runtime.ROOT; S = Path('/home/croyse/mnlm/scripts')
E = P/'chunked-history'; OUT = P/'interleaved-execution-v4-20261031'
PY = '/home/croyse/mnlm/.venv/bin/python'; SCRIPT = str(S/'audit/interleaved_runtime.py')
OLD = P/'source-queue-recovery-pipeline-v1-20261029'
RETIRED = (540239, 786040, 787682,  # shared-saved manager, pipeline, trainer (stopped 2026-10-31)
           916917, 916920, 916933,  # v1 chunked manager, queue, proof (refused by comparator)
           921861, 926360, 928872,  # v2 chunked manager, pipeline, trainer (superseded by batched losses)
           961518, 962797, 968821)  # v3 batched manager, pipeline, trainer (superseded by interleaved order)
PROBES = ('batched-gpu-a-v1-20261031', 'batched-gpu-e-v1-20261031')
CODE = ('model/batched_answer_losses.py', 'model/chunked_full_history.py', 'model/reused_credit_backward.py',
        'audit/chunked_equivalence.py', 'audit/interleaved_runtime.py', 'model/interleaved_answer_epoch.py',
        'model/shared_saved_gradient_storage.py', 'audit/source_queue_live_fixture.py',
        'audit/source_queue_resume_pipeline.py')


def make_authority():
    probes = {}
    for name in PROBES:
        root = E/name; r = json.loads((root/'report.json').read_bytes())
        need(r['complete'] and r['device'] == 'cuda:0' and r['code']['chunked'] == sha(S/'model/chunked_full_history.py')
             and r['code']['batched'] == sha(S/'model/batched_answer_losses.py')
             and r['code']['reused'] == sha(S/'model/reused_credit_backward.py')
             and r['code']['equivalence'] == sha(S/'audit/chunked_equivalence.py'), 'CHUNKED_LAUNCH_PROBE')
        need(r['all_within'] and r['reused_credit'], 'CHUNKED_LAUNCH_PROBE_EQUIVALENCE')
        probes[name] = dict(path=str(root), pin=sha(root/'report.json'))
    need('reference' in json.loads((E/PROBES[0]/'report.json').read_bytes())['arms'], 'CHUNKED_LAUNCH_REFERENCE')
    longest = json.loads((E/PROBES[1]/'report.json').read_bytes())
    need(all(rows and rows[0]['atoms'] == 3210 for rows in longest['results'].values())
         and set(longest['results']) == {'shared', 'own_slot', 'whole_proposals'}, 'CHUNKED_LAUNCH_LONGEST')
    code = {str(S/n):sha(S/n) for n in CODE}
    value = dict(schema='interleaved-runtime-v1', code=code, probe=probes[PROBES[0]], probes=probes,
        resume_proof=dict(path=str(P/'source-live-fixture-proof-v1-20261029.json'),
                          pin='e21bc8de1fcbf2c97f1e1aaf8b17a84656398ceb1ba91a3f46bf2bc24f1742ee'),
        acceptance='author-checked')
    write(runtime.AUTHORITY, value)
    print(json.dumps(dict(path=str(runtime.AUTHORITY), pin=sha(runtime.AUTHORITY))))


def manage(pin):
    with open('/home/croyse/mnlm/.lease/interleaved', 'a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); OUT.mkdir(exist_ok=False)
        try:
            need(sha(runtime.AUTHORITY) == pin, 'CHUNKED_LAUNCH_AUTHORITY')
            cfg = json.loads(runtime.AUTHORITY.read_bytes())
            for name, h in cfg['code'].items(): need(sha(name) == h, 'CHUNKED_LAUNCH_CODE')
            for pid in RETIRED: need(identity(pid) is None, 'CHUNKED_LAUNCH_OLD_LIVE')
            env = dict(os.environ, MNLM_CHUNKED_AUTHORITY=str(runtime.AUTHORITY), MNLM_CHUNKED_AUTHORITY_PIN=pin,
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       CUBLAS_WORKSPACE_CONFIG=':4096:8')
            write(OUT/'launch.json', dict(pid=os.getpid(), starttime=identity(os.getpid()), authority=pin,
                                         code=cfg['code'], launcher=sha(__file__)))
            jobs = [('source', [PY, '-I', SCRIPT, '--entry', 'queue', '--mode', 'run', '--root', str(P),
                     '--authority', str(OLD/'source-authority/authority.json'),
                     '--pin', '125e8383a8fd91b81db558d523cc5642c1eb0fee4d9d8560c2f4c479394f8b00',
                     '--proof', str(OLD/'source-probe'),
                     '--proof-pin', '0660ac16133f52595227b1bbe5c80892e01ad24ddb6accb36ca57a3d58d07012',
                     '--output', str(runtime.SOURCE)]),
                    ('pipeline', [PY, '-I', SCRIPT, '--entry', 'pipeline', '--output', str(runtime.OUTPUT)])]
            with (OUT/'events.jsonl').open('x') as events:
                def event(**v):
                    events.write(json.dumps(dict(time=time.time(), **v))+'\n'); events.flush(); os.fsync(events.fileno())
                for label, cmd in jobs:
                    if label == 'source' and COMPLETED.exists():
                        event(stage='reused', label=label); continue
                    gpu = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name,used_memory',
                                                   '--format=csv'], text=True)
                    need(len(gpu.strip().splitlines()) == 1, 'CHUNKED_GPU_RESIDENT')
                    write(OUT/(label+'-gpu-before.json'), dict(time=time.time(), output=gpu))
                    with (OUT/(label+'.log')).open('xb') as log:
                        child = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, cwd='/home/croyse/mnlm', pass_fds=(lock.fileno(),))
                        event(stage='running', label=label, pid=child.pid, starttime=identity(child.pid), command=cmd)
                        result = child.wait(); event(stage='terminal', label=label, exit_code=result)
                        need(result == 0, 'CHUNKED_CHILD_FAILED:'+label)
                    if label == 'source':
                        r = json.loads((runtime.SOURCE/'report.json').read_bytes())
                        need(r['complete'] and r['capacity_qualified'], 'CHUNKED_SOURCE_INCOMPLETE')
                        write(runtime.COMPLETION, dict(authority_pin=pin, result=dict(label='source',
                              path=str(runtime.SOURCE), pin=sha(runtime.SOURCE/'report.json'), report='report.json')))
            write(OUT/'report.json', dict(complete=True, acceptance='author-checked'))
        except BaseException as e:
            write(OUT/'failure.json', dict(error=repr(e))); raise


COMPLETED = runtime.COMPLETION

if __name__ == '__main__':
    if '--authority' in sys.argv: make_authority()
    elif '--manage' in sys.argv: manage(sys.argv[sys.argv.index('--manage')+1])
    elif '--launch' in sys.argv:
        need(not OUT.exists(), 'CHUNKED_ALREADY_LAUNCHED'); pin = sha(runtime.AUTHORITY)
        with (P/'interleaved-manager-v4-20261031.log').open('xb') as log:
            child = subprocess.Popen([PY, '-I', str(Path(__file__).resolve()), '--manage', pin],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                cwd='/home/croyse/mnlm')
        print(json.dumps(dict(pid=child.pid, starttime=identity(child.pid), authority=pin)))
    else: raise SystemExit(__doc__)
