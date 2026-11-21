"""One concatenated key/value history per layer instead of one block per earlier step (#29, PC-04/05).

NativePrefixStream keeps a MemoryBlock per step and loops over all of them in
Python on every later step, merging per-block softmaxes with a log-mass sigmoid.
That merge is exactly softmax over the concatenated keys, so step n costs O(n)
kernel launches and a trajectory O(n^2). Here each layer keeps one block whose
keys, values and atom addresses are the concatenation of every earlier step;
attention is one masked softmax over it. Same weights, same masking rule (an
address after the query's atom is masked), same budgets and cache checks; only
the floating-point accumulation order differs, so equivalence is proved with a
predeclared tolerance (audit/concat_stream_equivalence.py), never assumed.
"""
import math

import torch

from claims.codata_source import check
from model.native_branch_predictor import IndependentNativeStream
from model.native_prefix_stream import MemoryBlock, PrefixCache, memory_tensors, versions
from model.native_request_stream import RequestStream
from text.constellation_corpus import need


class ConcatRequestStream(RequestStream):
    def step(self, frames, *, context, offset, state=None, detach_history):
        self.check_cache(state, context, offset, detach_history)
        encoder = self.encoder; config = encoder.config; heads = config.heads; width = config.width
        check(frames and all(set(f) == set(self.names) for f in frames), 'PREFIX_STREAM_ROSTER')
        size = sum(len(x) for f in frames for x in f.values())+len(frames)*len(self.names)
        old_layers = tuple(() for _ in encoder.blocks) if state is None else state.layers
        check(all(len(layer) <= 1 for layer in old_layers), 'CONCAT_STREAM_LAYOUT')
        prior_bytes = sum(t.numel()*t.element_size() for t in memory_tensors(old_layers))
        check(prior_bytes+len(encoder.blocks)*size*(2*width*4+8) <= self.cache_bytes, 'PREFIX_STREAM_CACHE_MEMORY')
        prior = 0 if state is None or not old_layers[0] else len(old_layers[0][0].atoms)
        # The scores are now one (size x prior+size) array per head: budget that allocation.
        check(heads*size*(prior+size) <= config.max_attention_elements, 'PREFIX_STREAM_ATTENTION_MEMORY')
        x, atoms, selected = self.pack(frames, offset); layers = []; depth = width//heads
        for block, history in zip(encoder.blocks, old_layers):
            z = block.first(x)
            q, key, value = (m(z).reshape(1, size, heads, depth).transpose(1, 2) for m in (block.q, block.k, block.v))
            if history:
                past = history[0]
                keys = torch.cat((past.key, key), 2); values = torch.cat((past.value, value), 2)
                addresses = torch.cat((past.atoms, atoms))
            else:
                keys, values, addresses = key, value, atoms
            score = (q@keys.transpose(-1, -2))/math.sqrt(depth)
            future = addresses[None, :] > atoms[:, None]
            score = score.masked_fill(future[None, None], -torch.inf)
            combined = score.softmax(-1)@values
            x = x+block.out(combined.transpose(1, 2).contiguous().reshape(1, size, width))
            x = x+block.down(torch.nn.functional.gelu(block.up(block.second(x))))
            kept = MemoryBlock(keys.detach(), values.detach(), addresses) if detach_history else MemoryBlock(keys, values, addresses)
            layers.append((kept,))
        hidden = encoder.norm(x)[0, selected]
        check(bool(torch.isfinite(hidden).all()), 'PREFIX_STREAM_NONFINITE')
        layers = tuple(layers)
        result = PrefixCache(id(self), context, offset+len(frames), layers, versions(self.weights()),
                             versions(memory_tensors(layers)), detach_history)
        return hidden, result


def bind_concat(stream, projection, request):
    """The request binding of model.native_request_stream.bind, with concatenated history."""
    if isinstance(stream, IndependentNativeStream):
        stream.streams = {n: ConcatRequestStream(s, projection, request) for n, s in stream.streams.items()}
        return stream
    need(type(stream).__name__ == 'NativePrefixStream', 'CONCAT_STREAM_KIND')
    return ConcatRequestStream(stream, projection, request)
