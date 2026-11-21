"""Reference vs chunked full-history update: values, credit, time and memory.

Same initial state, same documents, no optimizer step. Tolerances are fixed
here before any measurement and are never tuned toward the result.
"""
import argparse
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
from model import chunked_full_history as chunked
from model import reused_credit_backward as reused
from contextlib import nullcontext
from model.guarded_transient_answer import guarded_transient_attention
from model.shared_saved_gradient_storage import SharedSavedStorage
from audit import chunked_equivalence as equivalence
from audit.surface_device_queue import need, sha, write

REUSED = [False]


def one(model, opt, item, request, target, policy, device, use_chunked):
    torch = original.torch
    opt.zero_grad(set_to_none=True); gc.collect()
    if device.type == 'cuda': torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    storage = SharedSavedStorage(policy['working_bytes'], device); tick = time.perf_counter()
    with guarded_transient_attention(model, heads=True), storage.hooks():
        if use_chunked:
            with chunked.chunked_history(), (reused.reused_credit() if REUSED[0] else nullcontext()):
                row, gradients, credit, phases = learner.backward(model, opt, item, 5, policy, request, target, True)
        else:
            row, gradients, credit, phases = learner.backward(model, opt, item, 5, policy, request, target, True)
    if device.type == 'cuda': torch.cuda.synchronize()
    seconds = time.perf_counter()-tick
    need(storage.current == 0, 'CHUNKED_PROBE_RETAINED_GRAPH')
    opt.zero_grad(set_to_none=True)
    return dict(row=row, gradients=gradients, credit=credit, phases=phases, seconds=seconds,
                storage=storage.report(),
                cuda_peak_allocated=torch.cuda.max_memory_allocated() if device.type == 'cuda' else 0,
                rss_peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)


def compare(ref, new):
    def payload(v): return dict(records=v['row']['records'], gradients=v['gradients'], early=v['credit'])
    return equivalence.compare(payload(ref), payload(new))


def run(a):
    torch = original.torch
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    a.output.mkdir(exist_ok=False)
    reports, code, fresh = original.authenticate(original.ROOT)
    corpus, labels, continuation, bundle, inherited = original.reference.prepare(original.ROOT)
    target, target_pin = original.extension(bundle)
    device = original.torch.device(a.device); leased = False
    try:
        if device.type == 'cuda':
            need(not subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid',
                 '--format=csv,noheader'], text=True).strip(), 'CHUNKED_PROBE_GPU_RESIDENT')
            original.take_lease('29', 'chunked-history-probe'); leased = True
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
                atoms = len(item['context'])+len(item['answers'])
                arms = {}
                for label in a.arms:
                    arms[label] = one(model, opt, item, request, target, policy, device, label == 'chunked')
                spans = None
                with guarded_transient_attention(model, heads=True):
                    frames = learner.transfer((*item['context'], *item['answers']), device)
                    stream = model.stream(request); plan = chunked.plan(stream, frames); spans = len(plan)
                    limits = [dict(heads=x.encoder.config.heads, width=x.encoder.config.width,
                                   layers=len(x.encoder.blocks), cache_bytes=x.cache_bytes,
                                   max_native_tokens=x.encoder.config.max_native_tokens,
                                   max_native_elements=x.encoder.config.max_native_elements,
                                   max_attention_elements=x.encoder.config.max_attention_elements)
                              for x in chunked.substreams(stream)][:1]
                    widest = max(hi-lo for lo, hi in plan)
                entry = dict(document=doc, atoms=atoms, chunks=spans, widest_chunk_atoms=widest, limits=limits,
                    arms={k:dict(seconds=v['seconds'], phases=v['phases'], storage=v['storage'],
                                 cuda_peak_allocated=v['cuda_peak_allocated'], rss_peak=v['rss_peak'])
                          for k, v in arms.items()})
                if set(arms) == {'reference', 'chunked'}:
                    entry['comparison'] = compare(arms['reference'], arms['chunked'])
                    entry['speedup'] = arms['reference']['seconds']/arms['chunked']['seconds']
                    # Negative control: a 1 % change in the largest gradient tensor must be refused.
                    bad = dict(arms['chunked']); bad['gradients'] = dict(bad['gradients'])
                    name = max(bad['gradients'], key=lambda n: float(bad['gradients'][n].norm()))
                    bad['gradients'][name] = bad['gradients'][name]*1.01
                    refused = not compare(arms['reference'], bad)['within']
                    need(refused, 'CHUNKED_PROBE_NEGATIVE_ACCEPTED')
                    entry['negative_control'] = dict(perturbed=name, refused=refused)
                rows.append(entry); del arms; gc.collect()
                summary = {k:v for k, v in entry.items() if k not in ('arms', 'comparison')}
                if 'comparison' in entry:
                    summary['comparison'] = {k:v for k, v in entry['comparison'].items()
                                             if k not in ('floor_tensors', 'group_norms')}
                    summary['floor_tensors'] = sorted({x['path'].split('/')[-1] for x in entry['comparison']['floor_tensors']})
                print(json.dumps(dict(arch=arch, **summary,
                      seconds={k:round(v['seconds'], 2) for k, v in entry['arms'].items()},
                      peak={k:v['cuda_peak_allocated'] for k, v in entry['arms'].items()})), flush=True)
            results[arch] = rows; del epoch, model, opt; gc.collect(); fresh()
        write(a.output/'report.json', dict(complete=True, device=str(device), arms=a.arms, results=results,
            atom_cap=chunked.ATOM_CAP, reused_credit=REUSED[0],
            all_within=all(r['comparison']['within'] for rs in results.values() for r in rs if 'comparison' in r),
            code=dict(chunked=sha(chunked.__file__), probe=sha(__file__), equivalence=sha(equivalence.__file__), reused=sha(reused.__file__)), acceptance='author-checked'))
        print(json.dumps(dict(path=str(a.output), pin=sha(a.output/'report.json'))), flush=True)
    finally:
        corpus.close(); corpus.cache.close(); corpus.reader.close()
        if leased: original.release_lease()


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--device', choices=('cpu', 'cuda:0'), required=True)
    p.add_argument('--arch', nargs='+', default=list(original.ARCHITECTURES))
    p.add_argument('--arms', nargs='+', default=['reference', 'chunked'])
    p.add_argument('--documents', nargs='+', type=int, required=True)
    p.add_argument('--reused-credit', action='store_true')
    a = p.parse_args(); REUSED[0] = a.reused_credit
    try: run(a)
    except BaseException as e:
        if a.output.exists(): write(a.output/'failure.json', dict(error=repr(e)))
        raise
