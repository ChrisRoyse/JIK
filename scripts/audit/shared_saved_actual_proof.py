"""Compare all 15 native short-document updates against pinned CUDA states."""
import argparse
import gc
import json
import os
from pathlib import Path
import subprocess
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit import legal_answer_source_training as original
from model import answer_full_history as learner
from model import shared_saved_gradient_storage as candidate
from audit.surface_device_queue import sha, write


def run(a):
    torch = original.torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    a.output.mkdir(exist_ok=False)
    reports, code, fresh = original.authenticate(original.ROOT)
    corpus, labels, continuation, bundle, inherited = original.reference.prepare(original.ROOT)
    target, target_pin = original.extension(bundle)
    qualified, _ = original.qualification(a.qualification, a.qualification_pin, code)
    original.need(not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
        '--format=csv,noheader'], text=True).strip(), 'SHARED_SAVED_GPU_RESIDENT')
    original.take_lease('29', 'shared-saved-actual-proof')
    old = learner.SavedStorage
    try:
        target.to('cuda:0'); policy = dict(bundle['policy'], device='cuda:0')
        learner.SavedStorage = candidate.SharedSavedStorage
        results = {}
        for arch in original.ARCHITECTURES:
            initial = torch.load(original.ROOT/original.reference.PROOFS['initial'][0]/arch/'update-5.pt',
                map_location='cpu', weights_only=True)
            def make(docs):
                return original.AnswerEpoch(corpus, bundle, target, target_pin, arch, initial, 5,
                                           policy, code, documents=docs)
            results[arch] = original.execute(a.output/arch, make,
                documents=original.reference.DOCUMENTS, mode='short',
                expected=Path(qualified['gpu']['path'])/arch)
            gc.collect(); fresh()
        write(a.output/'report.json', dict(complete=True, optimizer_updates=15,
            all_exact=True, architectures=list(results), results=results,
            candidate_pin=sha(candidate.__file__), driver_pin=sha(__file__),
            acceptance='author-checked'))
        print(json.dumps(dict(path=str(a.output), pin=sha(a.output/'report.json'), all_exact=True)), flush=True)
    finally:
        learner.SavedStorage = old
        corpus.close(); corpus.cache.close(); corpus.reader.close()
        original.release_lease()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('output', 'qualification'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--qualification-pin', required=True); a = p.parse_args()
    try: run(a)
    except BaseException as e:
        if a.output.exists(): write(a.output/'failure.json', dict(error=repr(e)))
        raise
