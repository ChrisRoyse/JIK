"""Pinned batched-loss runtime with source-interleaved full-population order.

As audit/batched_loss_runtime.py, plus model/interleaved_answer_epoch.py for the
full run (explicit proof document lists are unchanged).

Adds the qualified atom-chunked forward with row-tiled per-position losses
(model/batched_answer_losses.py over model/chunked_full_history.py) and the
reused total-credit backward (model/reused_credit_backward.py) on top of the
shared saved-wrapper policy. Chunking and row tiles change float rounding only, so the
short proof compares against the pinned one-atom CUDA updates under the fixed
tolerances in audit/chunked_equivalence.py instead of bit equality; the cold
proof must still reproduce the batched proof exactly.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.surface_device_queue import need, sha, write

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
OUTPUT = ROOT/'interleaved-pipeline-v4-20261031'
SOURCE = ROOT/'interleaved-source-v4-20261031'
COMPLETION = ROOT/'interleaved-source-completion-v4-20261031.json'
AUTHORITY = ROOT/'interleaved-authority-v4-20261031.json'


def authority():
    path = Path(os.environ['MNLM_CHUNKED_AUTHORITY']).resolve()
    pin = os.environ['MNLM_CHUNKED_AUTHORITY_PIN']
    need(path == AUTHORITY and sha(path) == pin, 'CHUNKED_AUTHORITY')
    value = json.loads(path.read_bytes())
    need(value['schema'] == 'interleaved-runtime-v1', 'CHUNKED_AUTHORITY_SCHEMA')
    for name, expected in value['code'].items(): need(sha(name) == expected, 'CHUNKED_CODE')
    ref = value['probe']; report_path = Path(ref['path'])/'report.json'
    need(sha(report_path) == ref['pin'], 'CHUNKED_PROBE_PIN')
    report = json.loads(report_path.read_bytes())
    need(report['complete'] and report['all_within'] and report['device'] == 'cuda:0' and report['reused_credit']
         and report['code']['reused'] == value['code'][str(Path(__file__).parents[1]/'model/reused_credit_backward.py')]
         and report['code']['chunked'] == value['code'][str(Path(__file__).parents[1]/'model/chunked_full_history.py')]
         and report['code']['batched'] == value['code'][str(Path(__file__).parents[1]/'model/batched_answer_losses.py')],
         'CHUNKED_PROBE_SCOPE')
    return value, dict(authority=str(path), authority_pin=pin, code=value['code'])


def tolerant_execute(original, equivalence, torch):
    real = original.execute
    def execute(output, make, *, documents, mode, expected=None):
        if expected is None:
            return real(output, make, documents=documents, mode=mode)
        result = real(output, make, documents=documents, mode=mode, expected=None)
        rows = []
        for row in result['updates']:
            name = f"update-{row['cursor']+6}.pt"
            mine = torch.load(output/name, map_location='cpu', weights_only=True)
            old = torch.load(expected/name, map_location='cpu', weights_only=True)
            value = equivalence.compare(original.reference.numerical(old), original.reference.numerical(mine))
            rows.append(dict(update=name, **value)); del mine, old
        write(output/'chunked-equivalence.json', dict(reference=str(expected), updates=rows,
              all_within=all(r['within'] for r in rows)))
        need(rows and all(r['within'] for r in rows), 'CHUNKED_REFERENCE_EQUIVALENCE')
        return result
    return real, execute


def worker(args):
    config, binding = authority()
    # Import only in the numerical worker: coordinators must not import torch.
    from audit import legal_answer_source_training as original
    from audit import chunked_equivalence as equivalence
    from model import answer_full_history as learner
    from model.batched_answer_losses import batched_losses
    from model.interleaved_answer_epoch import interleaved_order
    from model.reused_credit_backward import reused_credit
    from model.shared_saved_gradient_storage import SharedSavedStorage
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('proof', 'full'), required=True)
    p.add_argument('--root', type=Path, default=ROOT)
    p.add_argument('--output', type=Path, required=True)
    for n in ('inspection', 'qualification', 'previous', 'proof', 'cold'):
        p.add_argument('--'+n, type=Path); p.add_argument('--'+n+'-pin')
    a = p.parse_args(args)
    def runtime(path): return path.parent/(path.name+'-interleaved-runtime.json')
    for prior in ([a.previous] if a.previous else []) + ([a.proof, a.cold] if a.mode == 'full' else []):
        need(json.loads(runtime(prior).read_bytes()) == binding, 'CHUNKED_PREDECESSOR_POLICY')
    write(runtime(a.output), binding)
    old_storage = learner.SavedStorage
    real, execute = tolerant_execute(original, equivalence, original.torch)
    try:
        learner.SavedStorage = SharedSavedStorage; original.execute = execute
        with batched_losses(), reused_credit(), interleaved_order(original):
            original.run(a)
        authority()
    except BaseException as e:
        if a.output.exists(): write(a.output/'chunked-runtime-failure.json', dict(error=repr(e)))
        raise
    finally:
        intact = learner.SavedStorage is SharedSavedStorage and original.execute is execute
        learner.SavedStorage = old_storage; original.execute = real
        need(intact, 'CHUNKED_POLICY_CHANGED')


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
    a = p.parse_args(args); need(a.output == SOURCE, 'CHUNKED_SOURCE_OUTPUT')
    proxy = Dispatch(); original.subprocess = proxy
    try: fixture.run(a)
    finally:
        intact = original.subprocess is proxy; original.subprocess = actual
        need(intact, 'CHUNKED_CHILD_DISPATCH_CHANGED')


def pipeline(args):
    config, binding = authority()
    from audit import source_queue_resume_pipeline as previous
    from audit import replayed_pipeline as original
    old_children, old_output, old_queue = original.Children, previous.OUTPUT, original.queue_steps
    completion = json.loads(COMPLETION.read_bytes())
    need(completion['authority_pin'] == binding['authority_pin'], 'CHUNKED_SOURCE_BINDING')
    source_ref = completion['result']; source_root = Path(source_ref['path'])
    need(source_root == SOURCE and sha(source_root/'report.json') == source_ref['pin'], 'CHUNKED_SOURCE_PIN')
    source = json.loads((source_root/'report.json').read_bytes())
    need(source['complete'] and source['capacity_qualified'], 'CHUNKED_SOURCE_INCOMPLETE')
    for label in ('proof', 'proof-cold'):
        need(json.loads((source_root/(label+'-interleaved-runtime.json')).read_bytes()) == binding,
             'CHUNKED_SOURCE_RUNTIME')
        for arch in ('shared', 'own_slot', 'whole_proposals'):
            check = json.loads((source_root/label/arch/'short'/'chunked-equivalence.json').read_bytes())
            need(check['all_within'], 'CHUNKED_SOURCE_EQUIVALENCE')
    class Children(old_children):
        def run(self, label, script, arguments, dest, report='report.json'):
            authority()
            if script == 'source_queue_live_fixture.py':
                script = 'interleaved_runtime.py'; arguments = ['--entry', 'queue', *arguments]
            elif script == 'legal_answer_source_training.py':
                script = 'interleaved_runtime.py'; arguments = ['--entry', 'worker', *arguments]
            return super().run(label, script, arguments, dest, report)
    def reuse_source(children, cfg, label, predecessor, root):
        if label != 'source': return old_queue(children, cfg, label, predecessor, root)
        authority()
        need(sha(source_root/'report.json') == source_ref['pin'], 'CHUNKED_SOURCE_CHANGED')
        need(json.loads((source_root/'launch.json').read_bytes())['wait'] == predecessor,
             'CHUNKED_SOURCE_PREDECESSOR')
        (root/'source').symlink_to(source_root, target_is_directory=True)
        children.event('reused-completed', label='source', result=source_ref, runtime=binding)
        children.outputs.append(source_ref)
        return source_ref
    p = argparse.ArgumentParser(); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(args); need(a.output == OUTPUT, 'CHUNKED_OUTPUT')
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
