"""Matched native-document proof for reusing training gradients as credit evidence."""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
                str(Path(__file__).resolve().parents[1]/'lens')]
from audit import legal_answer_source_training as source
from audit.surface_device_queue import sha, write
from model import answer_full_history as learner
from model import reused_credit_backward as candidate
from model.shared_saved_gradient_storage import SharedSavedStorage


def equal(a, b):
    torch = source.torch
    if isinstance(a, torch.Tensor):
        source.need(isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape
                    and torch.equal(a, b), 'REUSED_PROOF_TENSOR')
        return 1
    if isinstance(a, dict):
        source.need(isinstance(b, dict) and a.keys() == b.keys(), 'REUSED_PROOF_KEYS')
        return sum(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        source.need(type(a) is type(b) and len(a) == len(b), 'REUSED_PROOF_SEQUENCE')
        return sum(equal(x, y) for x, y in zip(a, b))
    source.need(a == b, 'REUSED_PROOF_SCALAR')
    return 0


def numerical(value):
    return dict(value, record={k:v for k,v in value['record'].items()
                               if k not in ('storage', 'phases')})


def run(a):
    torch = source.torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    a.output.mkdir(exist_ok=False)
    _, code, fresh = source.authenticate(source.ROOT)
    corpus, labels, continuation, bundle, inherited = source.reference.prepare(source.ROOT)
    target, target_pin = source.extension(bundle)
    leased = False
    old = learner.SavedStorage
    try:
        if a.device == 'cuda:0':
            source.need(not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                        '--format=csv,noheader'], text=True).strip(), 'REUSED_PROOF_GPU_BUSY')
            source.take_lease('29', 'reused-credit-proof'); leased = True
        target.to(a.device)
        policy = dict(bundle['policy'], device=a.device)
        learner.SavedStorage = SharedSavedStorage
        results = {}
        for arch in source.ARCHITECTURES:
            initial = torch.load(source.ROOT/source.reference.PROOFS['initial'][0]/arch/'update-5.pt',
                                 map_location='cpu', weights_only=True)
            # Warm every document shape before timing either implementation.
            warm = source.AnswerEpoch(corpus, bundle, target, target_pin, arch, initial, 5,
                                      policy, code, documents=source.reference.DOCUMENTS)
            for doc in warm.documents:
                warmed, _ = warm.update(doc)
                del warmed
            del warm
            gc.collect()
            rows = {}
            for mode in ('reference', 'candidate'):
                epoch = source.AnswerEpoch(corpus, bundle, target, target_pin, arch, initial, 5,
                                          policy, code, documents=source.reference.DOCUMENTS)
                rows[mode] = []
                with candidate.reused_credit() if mode == 'candidate' else nullcontext():
                    for doc in epoch.documents:
                        start = time.perf_counter()
                        value, row = epoch.update(doc)
                        seconds = time.perf_counter()-start
                        path = a.output/f'{arch}-{mode}-{epoch.cursor}.pt'
                        source.persist(path, value)
                        source.need(value['record']['storage']['remaining_saved_storage_bytes'] == 0
                                    and value['record']['storage']['remaining_wrappers'] == 0,
                                    'REUSED_PROOF_LEAK')
                        tensors = 0
                        if mode == 'candidate':
                            prior = torch.load(a.output/f'{arch}-reference-{epoch.cursor}.pt',
                                               map_location='cpu', weights_only=True)
                            saved = torch.load(path, map_location='cpu', weights_only=True)
                            tensors = equal(numerical(prior), numerical(saved))
                        rows[mode].append(dict(document=doc, seconds=seconds,
                            phases=value['record']['phases'], tensors=tensors, pin=sha(path)))
                        write(a.output/f'{arch}-{mode}-{epoch.cursor}.json', dict(architecture=arch, mode=mode,
                              cursor=epoch.cursor, seconds=seconds, exact_tensors=tensors))
                        del value, row
                del epoch
                gc.collect(); fresh()
            results[arch] = rows
        # Negative control: the independent byte-level reader must reject a changed gradient.
        probe = torch.zeros(1); rejected = False
        try: equal(probe, probe+1)
        except Exception: rejected = True
        source.need(rejected, 'REUSED_PROOF_NEGATIVE')
        conflict = False
        with candidate.reused_credit():
            try:
                with candidate.reused_credit(): pass
            except Exception: conflict = True
        source.need(conflict and learner.backward is candidate.ORIGINAL, 'REUSED_PROOF_RESTORE')
        write(a.output/'report.json', dict(complete=True, all_exact=True, device=a.device,
            timing_scope='both modes after same-architecture five-document warmup',
            results=results, candidate_pin=sha(candidate.__file__), driver_pin=sha(__file__),
            controls=dict(changed_gradient_rejected=rejected, nested_policy_rejected=conflict,
                          original_restored=True, no_retained_storage=True),
            acceptance='author-checked', promoted=False))
    finally:
        learner.SavedStorage = old
        corpus.close(); corpus.cache.close(); corpus.reader.close()
        if leased: source.release_lease()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    a = p.parse_args()
    try: run(a)
    except BaseException as e:
        if a.output.exists(): write(a.output/'failure.json', dict(error=repr(e)))
        raise
