"""Reuse completed archive stages and continue with the repaired live fixture."""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import replayed_pipeline as original
from audit import terminal_recovery_contract as recovery
from audit import source_queue_live_fixture as fixture
from audit.surface_device_queue import identity, need, sha, stamp, write

PREVIOUS = recovery.ROOT/'completed-recovery-pipeline-v1-20261028'
OUTPUT = recovery.ROOT/'source-queue-recovery-pipeline-v1-20261029'
PINS = dict(placement='e02a7d7c228d46e07cbece22ee3c1ffdeda09bd19cdd2d45b96f911180ef1a64',
    tile='763712f48d39597b7f925abab28cd17f259dfaa6d91a2e7e34b7033c618988fa',
    epoch='1802ca438781824bd315b85cee230ae2a3f6aa9106926ddff2efbb27909a945b')


def retained():
    inputs = recovery.pipeline.Inputs(); refs = {}
    failed = inputs.read(dict(path=str(PREVIOUS/'source-probe/failure.json'),
        pin='dd8844175bebec79f5abfe911333e8276ad1798df3368f1df39fcf7d6b932332'))
    need(failed['detail'] == 'SOURCE_QUEUE_NEGATIVE_ACCEPTED:live_owner', 'SOURCE_RESUME_FAILURE')
    # Every recorded child and coordinator must be terminal before their output is reused.
    launch = json.loads((PREVIOUS/'launch.json').read_bytes())
    owners = [launch] + [json.loads(line) for line in (PREVIOUS/'events.jsonl').read_text().splitlines()
                        if json.loads(line).get('stage') == 'running']
    for owner in owners:
        need(identity(owner['pid']) is None, 'SOURCE_RESUME_LIVE_OWNER')
    for label, pin in PINS.items():
        ref = json.loads((PREVIOUS/f'completed-{label}.json').read_bytes())
        need(ref['path'] == str(PREVIOUS/label) and ref['pin'] == pin, 'SOURCE_RESUME_RECEIPT')
        value = inputs.read(dict(path=str(PREVIOUS/label/'report.json'), pin=pin))
        need(value['complete'], 'SOURCE_RESUME_INCOMPLETE')
        refs[label] = ref
    # Authenticate original reports and all explicitly named physical proof files.
    def physical(ref):
        root = Path(ref['path']); path = root/ref.get('report', 'report.json')
        value = inputs.read(dict(path=str(path), pin=ref['pin']))
        need(value['complete'], 'SOURCE_RESUME_INCOMPLETE')
        inputs.physical(root, value.get('files', {}))
        children = value.get('outputs', {})
        for child in (children.values() if isinstance(children, dict) else children): physical(child)
    for ref in refs.values(): physical(ref)
    inputs.fresh()
    return refs, inputs.fresh


def run(a):
    need(a.output == OUTPUT, 'SOURCE_RESUME_OUTPUT')
    refs, retained_fresh = retained()
    pins = {str(Path(p)): sha(p) for p in (__file__, fixture.__file__)}
    proof = recovery.read(a.proof)
    need(sha(a.proof) == a.proof_pin and proof['complete'] and proof['code'] == pins
         and all(proof['checks'].values()), 'SOURCE_RESUME_FIXTURE_PROOF')
    def fresh():
        retained_fresh()
        for path, pin in pins.items(): need(sha(path) == pin, 'SOURCE_RESUME_CODE_CHANGED')
    old_children, old_queue = original.Children, original.queue_steps
    def reuse(children, label, root):
        fresh(); ref = refs[label]
        # Archive-to-archive aliases retain original bytes and process identities.
        (root/label).symlink_to(Path(ref['path']), target_is_directory=True)
        need((root/label).resolve() == Path(ref['path']), 'SOURCE_RESUME_ALIAS')
        children.event('reused-completed', label=label, result=ref, adapter_code=pins)
        children.outputs.append(ref)
        return ref
    class ResumeChildren(old_children):
        def run(self, label, script, args, dest, report='report.json'):
            fresh()
            if label == 'placement':
                need(script == 'replayed_placement_program.py', 'SOURCE_RESUME_PLACEMENT')
                return reuse(self, label, self.root)
            if label in ('source-probe', 'source'):
                need(script == 'legal_answer_source_queue.py', 'SOURCE_RESUME_DISPATCH')
                script = 'source_queue_live_fixture.py'
            result = super().run(label, script, args, dest, report)
            fresh(); return result
    def queue(children, cfg, label, predecessor, root):
        if label in ('tile', 'epoch'): return reuse(children, label, root)
        return old_queue(children, cfg, label, predecessor, root)
    retired = recovery.read(recovery.MANAGER/'retired.json')
    seal = recovery.read(recovery.WORK/'seal/boundary.json')
    params = argparse.Namespace(authority=recovery.AUTHORITY, pin=recovery.PIN,
        handoff=Path(retired['handoff']['path']), handoff_pin=retired['handoff']['pin'],
        proof=recovery.ROOT/'replayed-executable-cold-v1-20261025',
        proof_pin=seal['recovery']['launch']['proof'], output=a.output, placement_mode='qualify')
    original.Children, original.queue_steps = ResumeChildren, queue
    try: original.run(params)
    finally:
        intact = original.Children is ResumeChildren and original.queue_steps is queue
        original.Children, original.queue_steps = old_children, old_queue
        need(intact, 'SOURCE_RESUME_DISPATCH_CHANGED')
    fresh()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--proof', type=Path, required=True)
    p.add_argument('--proof-pin', required=True); a = p.parse_args()
    try: run(a)
    except BaseException as e:
        if a.output.exists(): write(a.output/'resume-failure.json', dict(error=repr(e)))
        raise
