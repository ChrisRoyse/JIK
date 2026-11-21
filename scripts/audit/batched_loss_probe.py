"""Batched-loss full-history update vs the one-atom reference or the qualified chunked arm.

Same initial state, same documents, no optimizer step. Tolerances are the fixed
ones in audit/chunked_equivalence.py, set before any measurement. The batched
arm is compared with 'reference' when that arm ran (short documents), and with
'chunked' otherwise (the chunked arm is itself qualified against reference).
"""
import argparse
from contextlib import nullcontext
import gc
import json
from pathlib import Path
import resource
import subprocess
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit import legal_answer_source_training as original
from model import answer_full_history as learner
from model import batched_answer_losses as batched
from model import chunked_full_history as chunked
from model import reused_credit_backward as reused
from model.guarded_transient_answer import guarded_transient_attention
from model.shared_saved_gradient_storage import SharedSavedStorage
from audit import chunked_equivalence as equivalence
from audit.surface_device_queue import need, sha, write

POLICY = dict(reference=nullcontext, chunked=chunked.chunked_history, batched=batched.batched_losses)


def one(model, opt, item, request, target, policy, device, label):
    torch = original.torch
    opt.zero_grad(set_to_none=True); gc.collect()
    if device.type == 'cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    storage = SharedSavedStorage(policy['working_bytes'], device); tick = time.perf_counter()
    with POLICY[label](), guarded_transient_attention(model, heads=True), storage.hooks(), \
            (reused.reused_credit() if label != 'reference' else nullcontext()):
        row, gradients, credit, phases = learner.backward(model, opt, item, 5, policy, request, target, True)
    if device.type == 'cuda': torch.cuda.synchronize()
    seconds = time.perf_counter()-tick
    need(storage.current == 0, 'BATCHED_PROBE_RETAINED_GRAPH')
    opt.zero_grad(set_to_none=True)
    return dict(row=row, gradients=gradients, credit=credit, phases=phases, seconds=seconds,
                storage=storage.report(),
                cuda_peak_allocated=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def payload(v): return dict(records=v['row']['records'], gradients=v['gradients'], early=v['credit'])


def run(a):
    torch = original.torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    need('batched' in a.arms and ('reference' in a.arms or 'chunked' in a.arms), 'BATCHED_PROBE_ARMS')
    a.output.mkdir(exist_ok=False)
    reports, code, fresh = original.authenticate(original.ROOT)
    corpus, labels, continuation, bundle, inherited = original.reference.prepare(original.ROOT)
    target, target_pin = original.extension(bundle)
    device = torch.device(a.device); leased = False
    try:
        if device.type == 'cuda':
            need(not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                 '--format=csv,noheader'], text=True).strip(), 'BATCHED_PROBE_GPU_RESIDENT')
            original.take_lease('29', 'batched-loss-probe'); leased = True
            target.to(device)
        policy = dict(bundle['policy'], device=str(device)); results = {}
        for arch in a.arch:
            initial = torch.load(original.ROOT/original.reference.PROOFS['initial'][0]/arch/'update-5.pt',
                                 map_location='cpu', weights_only=True)
            epoch = original.AnswerEpoch(corpus, bundle, target, target_pin, arch, initial, 5, policy, code,
                                         documents=sorted(a.documents))
            model, opt = epoch.model, epoch.optimizer; rows = []
            for doc in a.documents:
                item, request, _ = corpus.example(doc, fitting=True)
                arms = {label:one(model, opt, item, request, target, policy, device, label) for label in a.arms}
                with guarded_transient_attention(model, heads=True):
                    frames = learner.transfer((*item['context'], *item['answers']), device)
                    spans = chunked.plan(model.stream(request), frames)
                c, n = len(item['context']), len(item['answers'])
                widths = [e-s for lo, hi in spans for s, e in
                          batched.tiles(frames, max(lo, c-1), min(hi, c-1+n), model, policy['samples'],
                                        policy['working_bytes'], batched.window_counts(item))
                          if max(lo, c-1) < min(hi, c-1+n)]
                base = 'reference' if 'reference' in arms else 'chunked'
                comparison = equivalence.compare(payload(arms[base]), payload(arms['batched']))
                # Negative control: a 1 % change in the largest gradient tensor must be refused.
                bad = dict(arms['batched']); bad['gradients'] = dict(bad['gradients'])
                name = max(bad['gradients'], key=lambda k: float(bad['gradients'][k].norm()))
                bad['gradients'][name] = bad['gradients'][name]*1.01
                refused = not equivalence.compare(payload(arms[base]), payload(bad))['within']
                need(refused, 'BATCHED_PROBE_NEGATIVE_ACCEPTED')
                entry = dict(document=doc, atoms=c+n, answers=n, chunks=len(spans), tiles=len(widths),
                    widest_tile=max(widths, default=0), baseline=base, comparison=comparison,
                    speedup=arms[base]['seconds']/arms['batched']['seconds'],
                    negative_control=dict(perturbed=name, refused=refused),
                    arms={k:dict(seconds=v['seconds'], phases=v['phases'], storage=v['storage'],
                                 cuda_peak_allocated=v['cuda_peak_allocated'], rss_peak=v['rss_peak'])
                          for k, v in arms.items()})
                rows.append(entry); del arms; gc.collect()
                print(json.dumps(dict(arch=arch, document=doc, atoms=c+n, tiles=len(widths), widest=entry['widest_tile'],
                      baseline=base, within=comparison['within'], max_tensor=comparison['max_tensor'],
                      worst=comparison['worst_tensor'], max_scalar=comparison['max_scalar'],
                      speedup=round(entry['speedup'], 2),
                      seconds={k:round(v['seconds'], 2) for k, v in entry['arms'].items()},
                      saved={k:v['storage']['peak_saved_storage_bytes'] for k, v in entry['arms'].items()},
                      peak={k:v['cuda_peak_allocated'] for k, v in entry['arms'].items()})), flush=True)
            results[arch] = rows; del epoch, model, opt; gc.collect(); fresh()
        write(a.output/'report.json', dict(complete=True, device=str(device), arms=a.arms, results=results,
            rows=batched.ROWS, pad=batched.PAD, reused_credit=True,
            all_within=all(r['comparison']['within'] for rs in results.values() for r in rs),
            code=dict(batched=sha(batched.__file__), chunked=sha(chunked.__file__), probe=sha(__file__),
                      equivalence=sha(equivalence.__file__), reused=sha(reused.__file__)),
            acceptance='author-checked'))
        print(json.dumps(dict(path=str(a.output), pin=sha(a.output/'report.json'))), flush=True)
    finally:
        corpus.close(); corpus.cache.close(); corpus.reader.close()
        if leased: original.release_lease()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    p.add_argument('--arch', nargs='+', default=list(original.ARCHITECTURES))
    p.add_argument('--arms', nargs='+', default=['reference', 'batched'])
    p.add_argument('--documents', nargs='+', type=int, required=True)
    a = p.parse_args()
    try: run(a)
    except BaseException as e:
        if a.output.exists(): write(a.output/'failure.json', dict(error=repr(e)))
        raise
