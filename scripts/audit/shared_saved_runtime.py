"""Explicit, pinned saved-wrapper policy for the original serial training queue."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.surface_device_queue import need, sha, write

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
OUTPUT = ROOT/'shared-saved-pipeline-v1-20261029'


def authority():
    path = Path(os.environ['MNLM_SAVED_AUTHORITY']).resolve()
    pin = os.environ['MNLM_SAVED_AUTHORITY_PIN']
    need(path == ROOT/'shared-saved-authority-v1-20261029.json' and sha(path) == pin,
         'SHARED_SAVED_AUTHORITY')
    value = json.loads(path.read_bytes())
    for name, expected in value['code'].items(): need(sha(name) == expected, 'SHARED_SAVED_CODE')
    ref = value['actual_proof']; report_path = Path(ref['path'])/'report.json'
    need(sha(report_path) == ref['pin'], 'SHARED_SAVED_PROOF_PIN')
    report = json.loads(report_path.read_bytes())
    need(report['complete'] and report['all_exact'] and report['optimizer_updates'] == 15
         and report['candidate_pin'] == value['storage_pin'], 'SHARED_SAVED_ACTUAL_PROOF')
    return value, dict(authority=str(path), authority_pin=pin, code=value['code'])


def worker(args):
    config, binding = authority()
    # Import only in the numerical worker: coordinators must not import torch.
    from audit import legal_answer_source_training as original
    from model import answer_full_history as learner
    from model.shared_saved_gradient_storage import SharedSavedStorage
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('proof', 'full'), required=True)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, required=True)
    for n in ('inspection', 'qualification', 'previous', 'proof', 'cold'):
        p.add_argument('--'+n, type=Path); p.add_argument('--'+n+'-pin')
    a = p.parse_args(args)
    def runtime(path): return path.parent/(path.name+'-saved-runtime.json')
    for prior in ([a.previous] if a.previous else []) + ([a.proof, a.cold] if a.mode == 'full' else []):
        need(json.loads(runtime(prior).read_bytes()) == binding, 'SHARED_SAVED_PREDECESSOR_POLICY')
    write(runtime(a.output), binding)
    old = learner.SavedStorage
    try:
        learner.SavedStorage = SharedSavedStorage
        original.run(a)
        authority()
    except BaseException as e:
        if a.output.exists(): write(a.output/'saved-runtime-failure.json', dict(error=repr(e)))
        raise
    finally:
        intact = learner.SavedStorage is SharedSavedStorage
        learner.SavedStorage = old
        need(intact, 'SHARED_SAVED_POLICY_CHANGED')


def queue(args):
    authority()
    from audit import source_queue_live_fixture as fixture
    original = fixture.original
    actual = original.subprocess
    class Dispatch:
        def __getattr__(self, key): return getattr(actual, key)
        def Popen(self, command, *positional, **kwargs):
            if len(command) > 2 and Path(command[2]) == original.WORKER:
                authority()
                command = [*command[:2], __file__, '--entry', 'worker', *command[3:]]
            return actual.Popen(command, *positional, **kwargs)
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('probe', 'run'), required=True)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, required=True)
    for n in ('authority', 'proof'): p.add_argument('--'+n, type=Path)
    for n in ('pin', 'proof-pin'): p.add_argument('--'+n)
    a = p.parse_args(args); proxy = Dispatch(); original.subprocess = proxy
    try: fixture.run(a)
    finally:
        intact = original.subprocess is proxy; original.subprocess = actual
        need(intact, 'SHARED_SAVED_CHILD_DISPATCH_CHANGED')


def pipeline(args):
    config, binding = authority()
    from audit import source_queue_resume_pipeline as previous
    from audit import replayed_pipeline as original
    old_children, old_output, old_queue = original.Children, previous.OUTPUT, original.queue_steps
    completion = json.loads((ROOT/'shared-saved-source-completion-v1-20261029.json').read_bytes())
    need(completion['authority_pin'] == binding['authority_pin'], 'SHARED_SAVED_SOURCE_BINDING')
    source_ref = completion['result']; source_root = Path(source_ref['path'])
    need(source_root == ROOT/'shared-saved-source-v1-20261029'
         and sha(source_root/'report.json') == source_ref['pin'], 'SHARED_SAVED_SOURCE_PIN')
    source = json.loads((source_root/'report.json').read_bytes())
    need(source['complete'] and source['capacity_qualified'], 'SHARED_SAVED_SOURCE_INCOMPLETE')
    class Children(old_children):
        def run(self, label, script, arguments, dest, report='report.json'):
            authority()
            if script == 'source_queue_live_fixture.py':
                script = 'shared_saved_runtime.py'; arguments = ['--entry', 'queue', *arguments]
            elif script == 'legal_answer_source_training.py':
                script = 'shared_saved_runtime.py'; arguments = ['--entry', 'worker', *arguments]
            return super().run(label, script, arguments, dest, report)
    def reuse_source(children, cfg, label, predecessor, root):
        if label != 'source': return old_queue(children, cfg, label, predecessor, root)
        authority()
        need(sha(source_root/'report.json') == source_ref['pin'], 'SHARED_SAVED_SOURCE_CHANGED')
        need(source['wait'] == predecessor if 'wait' in source else
             json.loads((source_root/'launch.json').read_bytes())['wait'] == predecessor,
             'SHARED_SAVED_SOURCE_PREDECESSOR')
        (root/'source').symlink_to(source_root, target_is_directory=True)
        children.event('reused-completed', label='source', result=source_ref, runtime=binding)
        children.outputs.append(source_ref)
        return source_ref
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(args); need(a.output == OUTPUT, 'SHARED_SAVED_OUTPUT')
    # Existing retained-stage reader and every downstream stage/gate stay in use.
    a.proof = Path(config['resume_proof']['path']); a.proof_pin = config['resume_proof']['pin']
    original.Children = Children; previous.OUTPUT = OUTPUT; original.queue_steps = reuse_source
    try: previous.run(a)
    finally:
        original.Children = old_children; previous.OUTPUT = old_output; original.queue_steps = old_queue


if __name__ == '__main__':
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--entry', choices=('pipeline', 'queue', 'worker'), required=True)
    a, rest = p.parse_known_args()
    {'pipeline': pipeline, 'queue': queue, 'worker': worker}[a.entry](rest)
