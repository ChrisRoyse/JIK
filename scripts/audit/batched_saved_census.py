"""Diagnostic only: which autograd saves make up saved storage, chunked vs batched.

Groups every saved tensor's backing storage (counted once, as SavedStorage does)
by the grad_fn that saved it. CPU, one document, one architecture; no update.
"""
import argparse
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit import legal_answer_source_training as original
from model import answer_full_history as learner
from model import batched_answer_losses as batched
from model import chunked_full_history as chunked
from model.guarded_transient_answer import guarded_transient_attention

POLICY = dict(chunked=chunked.chunked_history, batched=batched.batched_losses)


def census(model, item, request, target, policy, label):
    torch = original.torch; seen = {}; owners = Counter(); shapes = Counter()
    def pack(t):
        s = t.untyped_storage(); key = (s.data_ptr(), s.nbytes())
        if key not in seen:
            seen[key] = s.nbytes()
            node = torch._C._current_autograd_node()
            name = type(node).__name__ if node is not None else 'none'
            owners[name] += s.nbytes(); shapes[(name, tuple(t.shape), str(t.dtype))] += s.nbytes()
        return t
    with POLICY[label](), guarded_transient_attention(model, heads=True), \
            torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        total, end, records = learner.forward(model, item, 5, policy, request, target)
    del total, end
    return dict(total=sum(seen.values()), owners=owners.most_common(12),
                shapes=[(list(k), v) for k, v in shapes.most_common(12)])


def main(a):
    torch = original.torch; torch.set_num_threads(1)
    reports, code, fresh = original.authenticate(original.ROOT)
    corpus, labels, continuation, bundle, inherited = original.reference.prepare(original.ROOT)
    target, target_pin = original.extension(bundle)
    policy = dict(bundle['policy'], device='cpu')
    try:
        initial = torch.load(original.ROOT/original.reference.PROOFS['initial'][0]/a.arch/'update-5.pt',
                             map_location='cpu', weights_only=True)
        epoch = original.AnswerEpoch(corpus, bundle, target, target_pin, a.arch, initial, 5, policy, code,
                                     documents=[a.document])
        item, request, _ = corpus.example(a.document, fitting=True)
        print(json.dumps(dict(samples=policy['samples'], working_bytes=policy['working_bytes'])), flush=True)
        for label in ('chunked', 'batched'):
            print(json.dumps(dict(label=label, **census(epoch.model, item, request, target, policy, label))), flush=True)
    finally:
        corpus.close(); corpus.cache.close(); corpus.reader.close()


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('--arch', required=True); p.add_argument('--document', type=int, required=True)
    main(p.parse_args())
