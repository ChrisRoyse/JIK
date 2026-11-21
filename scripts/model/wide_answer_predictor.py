"""A shared-architecture answer predictor whose width and depth are its own (#29 capacity pilot).

The v4 predictor deep-copies the frozen codebook model's encoder, so its capacity is the
codebook's (width 32, one layer). Here the frozen codebook still supplies the region labels,
region values, reconstruction baseline, window-position code and normalisation statistics,
and is never trained; the predictor (projections, causal encoder, request path, region,
window-count, END and placement heads) has its own width and depth. The interface matches
the v4 RequestedAnswer surface used by the held-out and decoding audits (forecaster,
predictor, contexts, losses, stop_logits, _stream, request_projection, proposals).
"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from model.attention import Linear
from model.contracts import ModelConfig
from model.native_open_window_answer import OpenPlacement
from model.native_prefix_stream import NativePrefixStream
from model.native_prefix_transformer import NativePrefixTransformer
from model.native_region_predictor import NormalizedProjector
from model.native_request_stream import RequestProjection
from model.native_residual_codebook import AutoregressiveSemanticHead
from model.native_stochastic_placement import energy_loss
from model.native_window_end import WindowEnd, physical_limits
from text.constellation_corpus import need


class WidePlacement(OpenPlacement):
    """OpenPlacement with hidden width `width`; region and window-position codes stay the codebook's."""
    def __init__(self, target, *, width, **kwargs):
        super().__init__(target, **kwargs)
        base = target.config['width']; self.width = width
        self.context = nn.ModuleDict({n: Linear(width, width) for n in self.roster})
        self.region = nn.ModuleDict({n: Linear(base, width) for n in self.roster})
        self.noise = nn.ModuleDict({n: Linear(self.noise_width, width) for n in self.roster})
        self.position = nn.ModuleDict({n: Linear(base, width) for n in self.roster})
        self.residual = nn.ModuleDict({n: nn.Sequential(nn.LayerNorm(width), Linear(width, width), nn.GELU(),
                                                        Linear(width, d)) for n, d in self.dimensions.items()})


class WideAnswerModel(nn.Module):
    architecture = 'shared'

    def __init__(self, target, *, target_pin, width, heads, layers, seed, noise_width=8,
                 cache_bytes=2 << 30, output_bytes=16 << 20):
        super().__init__()
        need(not target.training and not any(p.requires_grad for p in target.parameters()), 'WIDE_TARGET_NOT_FROZEN')
        need(all(type(v) is int and v > 0 for v in (width, heads, layers)) and width % heads == 0 and width % 2 == 0,
             'WIDE_CONFIG')
        torch.manual_seed(seed)
        self.roster, self.sizes, self.proposals = tuple(target.roster), tuple(target.sizes), ('assembled',)
        self.config = dict(width=width, heads=heads, layers=layers)
        self.encoder = NativePrefixTransformer(ModelConfig(width=width, heads=heads, layers=layers,
            max_native_tokens=1 << 17, max_native_elements=1 << 28, max_attention_elements=(1 << 31)-1,
            max_parameters=1 << 30), target.encoder.specs)
        self.projectors = nn.ModuleDict({n: NormalizedProjector(Linear(target.dimensions[n], width),
            getattr(target, 'center_'+str(i)), getattr(target, 'variance_'+str(i))) for i, n in enumerate(self.roster)})
        self.request_projection = RequestProjection(self.roster, width)
        self.region = AutoregressiveSemanticHead(len(self.roster), width, self.sizes)
        limits = physical_limits(target, output_bytes); self.max_windows = limits
        frequency = torch.exp(torch.arange(0, width, 2)*(-math.log(10000.)/width))
        self.counts = nn.ModuleDict({n: WindowEnd(width, frequency, limits[n]) for n in self.roster})
        self.ending = nn.ModuleDict({'assembled': nn.ModuleDict({n: Linear(width, 2) for n in self.roster})})
        with torch.no_grad():
            for head in self.ending['assembled'].values(): head.weight.zero_(); head.bias.zero_()
        self.placement = nn.ModuleDict({'assembled': WidePlacement(target, width=width, target_pin=target_pin,
                                        seed=seed+1, noise_width=noise_width, output_bytes=output_bytes)})
        self.cache_bytes = cache_bytes

    # The v4 audits reach the predictor and forecaster through these names.
    @property
    def forecaster(self): return self

    @property
    def predictor(self): return self

    def stream(self):
        return NativePrefixStream(self.encoder, self.projectors, cache_bytes=self.cache_bytes)

    def _stream(self, proposal):
        need(proposal == 'assembled', 'WIDE_PROPOSAL')
        return self.stream(), lambda f: f, lambda h: (self, h)

    def check_hidden(self, hidden):
        need(hidden.ndim == 3 and hidden.shape[1:] == (len(self.roster), self.config['width'])
             and bool(torch.isfinite(hidden).all()), 'WIDE_HIDDEN')

    def contexts(self, hidden):
        return {'assembled': (self, hidden)}

    def stop_logits(self, context, proposal):
        need(proposal == 'assembled' and context.ndim == 3 and context.shape[1] == len(self.roster), 'WIDE_STOP_CONTEXT')
        return torch.stack([self.ending[proposal][n](context[:, i]) for i, n in enumerate(self.roster)]).mean(0)

    def forecast(self, hidden, *, generator=None):
        self.check_hidden(hidden); logits, codes = self.region(hidden, generator=generator)
        results = {n: self.counts[n].forecast(hidden[:, i], generator=generator) for i, n in enumerate(self.roster)}
        return dict(logits=logits, codes=codes, counts={n: r['counts'] for n, r in results.items()},
                    count_logits={n: r['logits'] for n, r in results.items()})

    def loss(self, hidden, codes, counts):
        self.check_hidden(hidden)
        logits, _ = self.region(hidden, codes)
        region = tuple(F.cross_entropy(score.double(), codes[:, i]) for i, score in enumerate(logits))
        window = {n: self.counts[n].loss(hidden[:, i], counts[n])['loss'] for i, n in enumerate(self.roster)}
        return dict(loss=torch.stack(region).mean()+torch.stack(list(window.values())).mean(),
                    region=region, counts=window, logits=logits)

    def losses(self, hidden, codes, counts, targets, noise, *, target):
        discrete = self.loss(hidden, codes, counts)
        samples = self.placement['assembled'](hidden, codes, counts, noise, target=target)
        native = energy_loss(samples, targets, self.placement['assembled'].variances())
        row = dict(loss=discrete['loss']+native['loss'], discrete=discrete, native=native, samples=samples)
        return dict(loss=row['loss'], proposals={'assembled': row})
