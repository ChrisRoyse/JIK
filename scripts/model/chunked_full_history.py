"""Teacher-forced full-history forward, fed to the causal stream in atom chunks.

Same stream, same function: every token still attends to every token whose atom
is at or before its own (the stream's mask). Only the grouping into steps
changes, so history blocks number O(n/chunk) instead of O(n). Float rounding
differs from one-atom stepping; values do not otherwise change.

Each chunk is sized from the stream's own fixed limits (tokens, elements,
heads*size^2 attention elements), a fixed atom cap, and a fixed budget for the
attention scores the backward recompute saves against the whole prior history
(about 2*heads*size*history float32 per fold; planned at FOLD_FACTOR). Chunks
shrink as a document's history grows, so that transient never grows with
document length; the stream's own guards and the saved-storage guard still
fail closed.
Never installed by default: callers must qualify their runtime and population.
"""
from contextlib import contextmanager

import torch

from model import answer_full_history as reference
from model.native_branch_predictor import IndependentNativeStream

ATOM_CAP = 256
FOLD_BYTES = 128 << 20   # recompute scores saved per fold, all history blocks
FOLD_FACTOR = 3          # measured ~2.1 score-sized saves per block (masked score, softmax, mask)


def substreams(stream):
    if isinstance(stream, IndependentNativeStream):
        return tuple(stream.streams.values())
    return (stream,)


def plan(stream, frames, cap=ATOM_CAP):
    """Deterministic chunk spans; depends only on frame shapes and fixed limits."""
    reference.need(type(cap) is int and cap > 0, 'CHUNKED_HISTORY_CAP')
    subs = substreams(stream); spans = []; start = 0
    limits = [s.encoder.config for s in subs]; prior = [0]*len(subs)
    while start < len(frames):
        end = start; tokens = [0]*len(subs); elements = [0]*len(subs)
        while end < len(frames) and end-start < cap:
            frame = frames[end]; grown_t = []; grown_e = []
            for s, c, t, e, h in zip(subs, limits, tokens, elements, prior):
                t += sum(len(frame[n])+1 for n in s.names)
                e += sum(frame[n].numel() for n in s.names)
                if t > c.max_native_tokens or e > c.max_native_elements or c.heads*t*t > c.max_attention_elements                         or FOLD_FACTOR*c.heads*t*(h+t)*4 > FOLD_BYTES:
                    break
                grown_t.append(t); grown_e.append(e)
            if len(grown_t) != len(subs):
                break
            tokens, elements, end = grown_t, grown_e, end+1
        # A single frame over budget is passed alone: the stream's guard refuses it.
        if end == start:
            frame = frames[start]
            tokens = [sum(len(frame[n])+1 for n in s.names) for s in subs]; end = start+1
        prior = [h+t for h, t in zip(prior, tokens)]
        spans.append((start, end)); start = end
    return spans


def forward(model, item, step, policy, request, target):
    need, check, transfer = reference.need, reference.check, reference.transfer
    schedule = check(item)
    need(isinstance(request, reference.NativeRequest) and request.observed == len(item['context'])
         and request.pin == item['provenance']['request'], 'FULL_HISTORY_REQUEST')
    device = next(model.parameters()).device
    frames = transfer((*item['context'], *item['answers']), device)
    c, a = len(item['context']), len(item['answers'])
    codes = item['codes'].to(device); counts = {n:x.to(device) for n,x in item['counts'].items()}
    noise = torch.randn(a, policy['samples'], policy['noise_width'], device=device,
        generator=torch.Generator(device=device).manual_seed(policy['noise_seed']+step))
    stream = model.stream(request); state = None; losses = []; records = []
    spans = plan(stream, frames)
    need(spans[0][0] == 0 and spans[-1][1] == len(frames)
         and all(x[1] == y[0] for x, y in zip(spans, spans[1:])), 'CHUNKED_HISTORY_SPANS')
    for lo, hi in spans:
        chunk, state = stream.step(tuple(frames[lo:hi]), context='requested-answer:'+str(item['document']),
                                   offset=lo, state=state, detach_history=False)
        need(chunk.shape[0] == hi-lo, 'CHUNKED_HISTORY_HIDDEN')
        for position in range(lo, hi):
            if position < c-1: continue
            hidden = chunk[position-lo:position-lo+1]
            index = position-(c-1); row = schedule[index]
            stop = model.stop_loss(hidden, row['end']); loss = stop['loss']/(a+1); continuation = None
            if not row['end']:
                continuation = model.forecaster.losses(hidden, codes[index:index+1],
                    {n:x[index:index+1] for n,x in counts.items()}, frames[position+1:position+2],
                    noise[index:index+1], target=target)
                loss = loss+continuation['loss']/a
            need(bool(torch.isfinite(loss)), 'FULL_HISTORY_NONFINITE')
            losses.append(loss)
            records.append(dict(**row, stop=reference.cpu(stop), continuation=None if continuation is None else
                                float(continuation['loss'].detach()), weighted_loss=float(loss.detach())))
    need(len(losses) == a+1 and sum(r['end'] for r in records) == 1, 'FULL_HISTORY_COVERAGE')
    return torch.stack(losses).sum(), losses[-1], records


ORIGINAL = reference.forward


@contextmanager
def chunked_history():
    reference.need(reference.forward is ORIGINAL, 'CHUNKED_HISTORY_POLICY_CONFLICT')
    reference.forward = forward
    try:
        yield
    finally:
        intact = reference.forward is forward
        reference.forward = ORIGINAL
        reference.need(intact, 'CHUNKED_HISTORY_POLICY_CHANGED')
