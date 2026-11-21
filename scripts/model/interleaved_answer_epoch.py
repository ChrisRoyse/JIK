"""Full-population answer epoch in proportional source-interleaved order.

The canonical order is corpus row order: 1,959 documents of one collection,
then 12,873 of another, then 76,708 of the third in one block. The full-corpus
readout measured retention loss under exactly that tail (MNLM #29; paper 3rd
ed. section 5.9, J5). This epoch keeps every document, every document's
internal sequence and each collection's own row order, and only interleaves
collections in proportion to their size, with the same stride rule as
model/placement_source_order.py (position p of a group of n sits at
(2p+1)/(2n), ties broken by collection id).

Fail closed: the order must be an exact permutation of the canonical training
set, preserve each collection's subsequence, and have no collection run longer
than ceil(largest/second largest)+1. Explicit document lists (short and long
proofs) are untouched. The order is recorded in the epoch binding, so every
checkpoint carries it and the schedule fingerprint names it.
"""
from contextlib import contextmanager
from fractions import Fraction
import heapq
import math

import numpy as np

from model import legal_answer_epoch as base
from model.native_population_training import fingerprint
from text.constellation_corpus import need

ORDER = 'proportional-source-interleave-v1'


def interleave(documents, sources):
    groups = {}
    for document, source in zip(documents, sources): groups.setdefault(int(source), []).append(int(document))
    heap = [(Fraction(1, 2*len(g)), name, 0) for name, g in groups.items()]; heapq.heapify(heap); ordered = []
    while heap:
        _, name, position = heapq.heappop(heap)
        ordered.append(groups[name][position]); position += 1
        if position < len(groups[name]):
            heapq.heappush(heap, (Fraction(2*position+1, 2*len(groups[name])), name, position))
    return tuple(ordered), {str(k):len(v) for k, v in sorted(groups.items())}


def longest_run(values):
    best = run = 0; prior = None
    for v in values:
        run = run+1 if v == prior else 1; prior = v; best = max(best, run)
    return best


class InterleavedAnswerEpoch(base.AnswerEpoch):
    def __init__(self, corpus, bundle, target, target_pin, architecture, initial, initial_step, policy, code, *,
                 documents=None):
        super().__init__(corpus, bundle, target, target_pin, architecture, initial, initial_step, policy, code,
                         documents=documents)
        if documents is not None: return
        canonical = self.documents
        collections = np.asarray(corpus.rows['collection'][np.asarray(canonical)])
        ordered, sizes = interleave(canonical, collections)
        need(sorted(ordered) == list(canonical) and len(set(ordered)) == len(canonical), 'INTERLEAVED_PERMUTATION')
        position = {d:i for i, d in enumerate(canonical)}
        by_source = {}
        for d in ordered: by_source.setdefault(int(corpus.rows['collection'][d]), []).append(position[d])
        need(all(v == sorted(v) for v in by_source.values()), 'INTERLEAVED_SOURCE_ORDER')
        runs = longest_run(int(corpus.rows['collection'][d]) for d in ordered)
        counts = sorted(sizes.values(), reverse=True)
        need(len(counts) < 2 or runs <= math.ceil(counts[0]/counts[1])+1, 'INTERLEAVED_RUN_LENGTH')
        selected = np.asarray(ordered, dtype=np.int64); rows = corpus.rows[selected]
        lengths = dict(atoms=rows['stop']-rows['start'], answers=rows['stop']-rows['answer_start'],
                       decisions=rows['stop']-rows['answer_start']+1)
        self.documents = tuple(map(int, selected))
        self.prefix = {n:np.concatenate((np.zeros(1, dtype=np.int64), x.cumsum(dtype=np.int64)))
                       for n,x in lengths.items()}
        self.window_prefix = np.concatenate((np.zeros((1,6), dtype=np.int64),
                                             rows['windows'].cumsum(0,dtype=np.int64)))
        self.binding = dict(self.binding, schedule=fingerprint(self.documents),
                            order=dict(name=ORDER, canonical=fingerprint(canonical), sources=sizes, longest_run=runs))
        self.binding_pin = fingerprint(self.binding); self.chain = self.binding_pin
        self.fresh()


@contextmanager
def interleaved_order(module):
    """Swap the AnswerEpoch name bound in a training module (legal_answer_source_training)."""
    original = module.AnswerEpoch
    need(original is base.AnswerEpoch, 'INTERLEAVED_POLICY_CONFLICT')
    module.AnswerEpoch = InterleavedAnswerEpoch
    try:
        yield
    finally:
        intact = module.AnswerEpoch is InterleavedAnswerEpoch
        module.AnswerEpoch = original
        need(intact, 'INTERLEAVED_POLICY_CHANGED')
