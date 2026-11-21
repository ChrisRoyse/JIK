"""Resume the unchanged queue using published, completed placement output."""
import argparse
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import completed_recovery_publication as publication
from audit import terminal_recovery_pipeline as previous
from audit import terminal_recovery_contract as recovery
from audit import replayed_pipeline as original
from audit import replayed_placement_program as placement
from audit.legal_answer_successor import Children, paired_args
from audit.surface_device_queue import identity, need, sha, write


def completed_ref():
    receipt = recovery.read(publication.DEST/'publication-receipt.json')
    need(receipt['complete'] and receipt['source_pin'] == publication.PIN
         and receipt['changed_fields'] == ['experiment.path'], 'COMPLETED_PUBLICATION_RECEIPT')
    need(receipt['result']['path'] == str(publication.DEST), 'COMPLETED_PUBLICATION_PATH')
    return receipt['result']


def placement_run(a):
    began = time.perf_counter(); m, _, cfg, fresh = previous.authenticated(a)
    need(a.owner_fd is not None, 'COMPLETED_OWNER_FD'); os.fstat(a.owner_fd)
    a.output.mkdir(exist_ok=False)
    write(a.output/'launch.json', dict(pid=os.getpid(), starttime=identity(os.getpid()),
        driver_pin=sha(__file__), authority=recovery.PIN, retraining=False))
    selection = m['recovery']['selection']
    need(selection['implementation'] == 'replayed_energy' and selection['cuda_equivalence'],
         'COMPLETED_IMPLEMENTATION')
    refs = dict(selection['qualification_outputs'])
    for ref in refs.values():
        need(recovery.pipeline.read(ref, 'report.json')['complete'], 'COMPLETED_QUALIFICATION')
    full = completed_ref()
    code = recovery.pipeline.read(recovery.pipeline.cpu_ref(cfg, 'match'), 'report.json')['code']
    refs['full-replay'] = full
    refs['full'] = placement.experiment_ref(full, code)
    children = Children(a.output, fresh, a.owner_fd)
    refs['full-readback'] = children.run('full-readback', 'legal_grouped_placement_readback.py',
        paired_args('input', refs['full']), a.output/'full-readback')
    fresh()
    write(a.output/'selection.json', selection)
    write(a.output/'report.json', dict(complete=True, driver_pin=sha(__file__), authority=recovery.PIN,
        outputs=refs, selection=selection, mode='qualify', full_placement_compared=True,
        full_population_trained=False, scientific_admission=False, architecture_winner=False,
        recovery_boundary=a.boundary_pin, recovery_readback=a.readback_pin,
        publication_receipt=sha(publication.DEST/'publication-receipt.json'),
        seconds=time.perf_counter()-began, acceptance='author-checked'))


def pipeline_run(a):
    m, _, _, fresh = previous.authenticated(a)
    completed_ref()
    retired = recovery.read(recovery.MANAGER/'retired.json')
    old = original.Children
    extra = [*paired_args('boundary', dict(path=str(a.boundary), pin=a.boundary_pin)),
             *paired_args('readback', dict(path=str(a.readback), pin=a.readback_pin))]
    class CompletedChildren(old):
        def run(self, label, script, args, dest, report='report.json'):
            if label == 'placement':
                need(script == 'replayed_placement_program.py' and report == 'report.json'
                     and self.fd is not None, 'COMPLETED_DISPATCH')
                self.event('completed-placement-reuse', publication=completed_ref(), retraining=False)
                script = 'completed_recovery_pipeline.py'
                args = ['--mode', 'placement', '--owner-fd', str(self.fd), *extra]
            return super().run(label, script, args, dest, report)
    original.Children = CompletedChildren
    params = argparse.Namespace(authority=recovery.AUTHORITY, pin=recovery.PIN,
        handoff=Path(retired['handoff']['path']), handoff_pin=retired['handoff']['pin'],
        proof=recovery.ROOT/'replayed-executable-cold-v1-20261025',
        proof_pin=m['recovery']['launch']['proof'], output=a.output, placement_mode='qualify')
    try: original.run(params)
    finally:
        intact = original.Children is CompletedChildren; original.Children = old
        need(intact, 'COMPLETED_DISPATCH_CHANGED')
    fresh()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode', choices=('pipeline', 'placement'), required=True)
    for n in ('boundary', 'readback', 'output'): p.add_argument('--'+n, type=Path, required=True)
    for n in ('boundary-pin', 'readback-pin'): p.add_argument('--'+n, required=True)
    p.add_argument('--owner-fd', type=int); a = p.parse_args()
    try: (pipeline_run if a.mode == 'pipeline' else placement_run)(a)
    except BaseException as e:
        if a.output.exists(): write(a.output/'failure.json', dict(error=repr(e)))
        raise
