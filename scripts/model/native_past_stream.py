"""Skip all-false masks only for this stream's authenticated earlier blocks.

All score and reduction operations keep the reference order and shapes. An
identity view retains the score's autograd edge without a masked-copy kernel.
"""
import math
from weakref import WeakValueDictionary

import torch
from torch import nn

from claims.codata_source import check
from model.native_device_transport import EfficientNativePrefixStream
from model.native_placement_efficient import IndependentStream
from model.native_prefix_stream import MemoryBlock, PrefixCache, memory_tensors, versions


class PastNativePrefixStream(EfficientNativePrefixStream):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._issued = WeakValueDictionary()

    def check_cache(self, state, context, offset, detached):
        super().check_cache(state, context, offset, detached)
        if state is not None:
            check(self._issued.get(id(state)) is state, 'PREFIX_STREAM_UNISSUED_CACHE')

    def restore(self, payload, *, context):
        # The original reader checks every block's contiguous atom order and
        # that its last atom precedes next_atom, before creating this cache.
        state = super().restore(payload, context=context)
        self._issued[id(state)] = state
        return state

    def step(self, frames, *, context, offset, state=None, detach_history):
        self.check_cache(state, context, offset, detach_history)
        encoder = self.encoder; config = encoder.config; heads = config.heads; width = config.width
        check(frames and all(set(f) == set(self.names) for f in frames), 'PREFIX_STREAM_ROSTER')
        size = sum(len(x) for f in frames for x in f.values())+len(frames)*len(self.names)
        old_layers = tuple(() for _ in encoder.blocks) if state is None else state.layers
        prior_bytes = sum(t.numel()*t.element_size() for t in memory_tensors(old_layers))
        check(prior_bytes+len(encoder.blocks)*size*(2*width*4+8) <= self.cache_bytes,
              'PREFIX_STREAM_CACHE_MEMORY')
        check(heads*size*size <= config.max_attention_elements
              and all(heads*size*len(block.atoms) <= config.max_attention_elements
                      for layer in old_layers for block in layer), 'PREFIX_STREAM_ATTENTION_MEMORY')
        x, atoms, selected = self.pack(frames, offset); layers = []
        for block, history in zip(encoder.blocks, old_layers):
            z = block.first(x); depth = width//heads
            q, key, value = (m(z).reshape(1, size, heads, depth).transpose(1, 2) for m in (block.q, block.k, block.v))
            current = MemoryBlock(key, value, atoms)
            combined = None; log_mass = None
            for memory in (*history, current):
                score = (q@memory.key.transpose(-1, -2))/math.sqrt(depth)
                if memory is current:
                    future = memory.atoms[None, :] > atoms[:, None]
                    score = score.masked_fill(future[None, None], -torch.inf)
                else:
                    # Issued/validated history ends before offset. Current pack
                    # starts at offset; its reference future mask is all false.
                    score = score.view_as(score)
                mass = torch.logsumexp(score, -1)
                weighted = score.softmax(-1)@memory.value
                if combined is None:
                    combined, log_mass = weighted, mass
                else:
                    weight = torch.sigmoid(log_mass-mass)
                    combined = weight[..., None]*combined+(1-weight[..., None])*weighted
                    log_mass = torch.logaddexp(log_mass, mass)
            x = x+block.out(combined.transpose(1, 2).contiguous().reshape(1, size, width))
            x = x+block.down(torch.nn.functional.gelu(block.up(block.second(x))))
            kept = MemoryBlock(key.detach(), value.detach(), atoms) if detach_history else current
            layers.append((*history, kept))
        hidden = encoder.norm(x)[0, selected]
        check(bool(torch.isfinite(hidden).all()), 'PREFIX_STREAM_NONFINITE')
        layers = tuple(layers)
        result = PrefixCache(id(self), context, offset+len(frames), layers, versions(self.weights()),
                             versions(memory_tensors(layers)), detach_history)
        self._issued[id(result)] = result
        return hidden, result


class PastIndependentStream(IndependentStream):
    def __init__(self, encoder, projectors, *, cache_bytes):
        check(type(cache_bytes) is int and cache_bytes >= len(encoder.lanes), 'BRANCH_CACHE_ALLOWANCE')
        self.encoder = encoder
        self.streams = {n: PastNativePrefixStream(branch, nn.ModuleDict({n: projectors[n]}),
                       cache_bytes=cache_bytes//len(encoder.lanes)) for n, branch in encoder.lanes.items()}


def stream_for(model):
    p = model.predictor
    cls = PastNativePrefixStream if model.architecture == 'shared' else PastIndependentStream
    return cls(p.encoder, p.projectors, cache_bytes=p.cache_bytes)
