"""The wide training update with its per-atom operations grouped (#30, issue #5: PC-04/05 kernel launches).

Measured 2026-11-10 (wide-update-profile-v1, a4bafcff...): at w512-l8 one update launches ~1,250 CUDA
kernels per atom; 57% of its time is autograd walking that graph backwards and most of the rest is three
Python loops over (atom, instrument): the token pack, the placement and the energy loss. Model size hardly
matters. Here the same arithmetic is issued once per group instead of once per atom:
  pack       one projection per instrument over all windows of the step, one request projection per
             instrument over the step's atoms; tokens are then put in the reference order
  placement  per instrument, atoms with the same window count go through the residual network together
  energy     per instrument and window count, target and pair distances as one batched norm
Same weights, same operands, same order of the additions per element, same checks with the same error
codes (a non-finite value is still refused before it is used; the test is made once per group). Only the
row count of each matrix product and reduction differs, so results differ in the last bits. Equivalence is
proved with a predeclared tolerance (audit/grouped_update_equivalence.py), never assumed. Nothing in the
reference modules is changed; evaluation and generation do not use this module.
"""
from itertools import combinations
import math

import torch
from torch.nn import functional as F

from claims.codata_source import check
from model.concat_prefix_stream import ConcatRequestStream
from text.constellation_corpus import need


class GroupedRequestStream(ConcatRequestStream):
    """ConcatRequestStream whose pack issues one projection per instrument; step is the parent's."""
    def pack(self, frames, offset):
        encoder = self.encoder; config = encoder.config; device = encoder.query.device; specs = encoder.specs
        check(frames and all(set(f) == set(self.names) for f in frames), 'PREFIX_STREAM_ROSTER')
        need(tuple(s.name for s in specs) == tuple(self.names), 'GROUPED_STREAM_ROSTER_ORDER')
        lengths = [[len(f[s.name]) for s in specs] for f in frames]; A, K = len(frames), len(specs)
        windows = sum(map(sum, lengths)); elements = sum(x.numel() for f in frames for x in f.values())
        size = windows+A*K
        check(size <= config.max_native_tokens and elements <= config.max_native_elements, 'PREFIX_STREAM_CURRENT_MEMORY')
        positions = encoder.position(torch.arange(offset, offset+A, device=device))
        local = encoder.position(torch.arange(max(map(max, lengths)), device=device))
        rows = torch.tensor([min(offset+j, self.observed) for j in range(A)], device=device); feature = self.features[rows]
        # Reference order: for each atom, for each instrument, its windows then its query token.
        starts, cursor = [[0]*K for _ in range(A)], 0
        for a in range(A):
            for k in range(K): starts[a][k] = cursor; cursor += lengths[a][k]+1
        pieces, where, finite = [], [], []
        for k, spec in enumerate(specs):
            values = [f[spec.name] for f in frames]
            check(all(v.ndim == 2 and v.shape[1] == spec.dims and len(v) > 0 and v.device == device and v.dtype == torch.float32
                      and not v.requires_grad for v in values), 'PREFIX_STREAM_NATIVE')
            stacked = torch.cat(values, 0); finite.append(torch.isfinite(stacked).all())
            atom = torch.tensor([a for a in range(A) for _ in range(lengths[a][k])], device=device)
            inner = torch.tensor([i for a in range(A) for i in range(lengths[a][k])], device=device)
            request = self.projection.lanes[spec.name](feature)
            pieces.append(self.projectors[spec.name](stacked)+encoder.kind[k]+positions[atom]+local[inner]+request[atom])
            where.extend(starts[a][k]+i for a in range(A) for i in range(lengths[a][k]))
            pieces.append((encoder.query[k]+encoder.kind[k]+positions)+request)
            where.extend(starts[a][k]+lengths[a][k] for a in range(A))
        check(bool(torch.stack(finite).all()), 'PREFIX_STREAM_NATIVE')
        order = torch.empty(size, dtype=torch.int64); order[torch.tensor(where)] = torch.arange(size)
        x = torch.cat(pieces, 0)[order.to(device)]
        atoms = [offset+a for a in range(A) for k in range(K) for _ in range(lengths[a][k]+1)]
        queries = [[starts[a][k]+lengths[a][k] for k in range(K)] for a in range(A)]
        return x[None], torch.tensor(atoms, device=device), torch.tensor(queries, device=device)


def placement(module, hidden, codes, counts, noise, *, target):
    """NativeStochasticPlacement.forward, grouped: [(instrument, atom indices, samples (g, S, w, D))]."""
    b, s, rows = module.validate(hidden, codes, counts, noise, target); device = hidden.device
    with torch.no_grad():
        regions = target.values(codes).detach(); base = target.reconstruct(regions, rows)
        positions = {w: target.encoder.position(torch.arange(w, device=device)).detach() for w in {w for row in rows for w in row.values()}}
    groups, finite = [], []
    for lane, n in enumerate(module.roster):
        fixed = module.context[n](hidden[:, lane])+module.region[n](regions); random = module.noise[n](noise)
        scale = getattr(module, 'variance_'+str(lane)).sqrt()
        for w in sorted({row[n] for row in rows}):
            index = [i for i, row in enumerate(rows) if row[n] == w]; at = torch.tensor(index, device=device)
            value = fixed[at][:, None, None, :]+random[at][:, :, None, :]+module.position[n](positions[w])[None, None, :, :]
            x = torch.stack([base[i][n] for i in index])[:, None]+scale*module.residual[n](value)
            groups.append((n, index, x)); finite.append(torch.isfinite(x).all())
    need(bool(torch.stack(finite).all()), 'PLACEMENT_NONFINITE_OUTPUT')
    return b, s, groups


def energy(b, count, groups, targets, variances, *, working_bytes=512 << 20):
    """native_stochastic_placement.energy_loss (empirical=False) over grouped samples: (loss, per-row joint)."""
    roster = tuple(variances); scales = {n: float(v) for n, v in variances.items()}
    need(roster and all(math.isfinite(v) and v > 0 for v in scales.values()), 'PLACEMENT_SCORE_VARIANCE')
    need(isinstance(targets, (tuple, list)) and len(targets) == b and 0 < b <= 64 and 2 <= count <= 8, 'PLACEMENT_SCORE_BATCH')
    need(all(set(t) == set(roster) for t in targets) and {n for n, _, _ in groups} == set(roster), 'PLACEMENT_SCORE_ROSTER')
    device = groups[0][2].device; pairs = tuple(combinations(range(count), 2))
    left = torch.tensor([a for a, _ in pairs], device=device); right = torch.tensor([c for _, c in pairs], device=device)
    target_distance, pair_distance, finite, elements = {n: [] for n in roster}, {n: [] for n in roster}, [], 0
    position = {n: [] for n in roster}
    for n, index, x in groups:
        ys = [targets[i][n] for i in index]
        need(all(isinstance(y, torch.Tensor) and y.ndim == 2 and y.numel() > 0 and x.shape[1:] == (count, *y.shape)
                 and y.dtype in (torch.float32, torch.float64) and y.device == device and not y.requires_grad for y in ys)
             and x.ndim == 4 and x.dtype in (torch.float32, torch.float64) and x.device == device, 'PLACEMENT_SCORE_LAYOUT')
        y = torch.stack(ys); elements += y.numel(); finite.extend((torch.isfinite(x).all(), torch.isfinite(y).all()))
        x = x.double(); y = y.double(); scale = math.sqrt(ys[0].numel()*scales[n])
        target_distance[n].append(torch.linalg.vector_norm((x-y[:, None]).flatten(2), dim=2)/scale)
        pair_distance[n].append(torch.linalg.vector_norm((x[:, left]-x[:, right]).flatten(2), dim=2)/scale)
        position[n].extend(index)
    need(bool(torch.stack(finite).all()), 'PLACEMENT_SCORE_LAYOUT')
    need(4*8*elements*(count+count*(count-1)//2) <= working_bytes, 'PLACEMENT_SCORE_MEMORY')
    td, pd = [], []
    for n in roster:
        need(sorted(position[n]) == list(range(b)), 'PLACEMENT_SCORE_BATCH')
        back = torch.empty(b, dtype=torch.int64); back[torch.tensor(position[n])] = torch.arange(b); back = back.to(device)
        td.append(torch.cat(target_distance[n])[back]); pd.append(torch.cat(pair_distance[n])[back])
    td = torch.stack(td); pd = torch.stack(pd)  # (instruments, b, S) and (instruments, b, pairs)
    lanes = td.mean(2)-.5*pd.mean(2)
    joint = (torch.linalg.vector_norm(td, dim=0)/math.sqrt(len(roster))).mean(1)-.5*(torch.linalg.vector_norm(pd, dim=0)/math.sqrt(len(roster))).mean(1)
    return (lanes.mean(0)+joint).mean(), joint


def losses(model, hidden, codes, counts, targets, noise, *, target):
    """WideAnswerModel.losses for training: (total loss, native energy loss)."""
    discrete = model.loss(hidden, codes, counts); module = model.placement['assembled']
    b, s, groups = placement(module, hidden, codes, counts, noise, target=target)
    native, _ = energy(b, s, groups, targets, module.variances())
    return discrete['loss']+native, native


def compute(model, item, request, target, device, gen, *, window, samples):
    """Backward pass of audit.wide_capacity_pilot.train_document with grouped operations; gradients are left in .grad."""
    from model.native_device_transport import transfer
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
    stream = GroupedRequestStream(model.stream(), model.request_projection, request); state = None
    width = model.placement['assembled'].noise_width; log = dict(stop=0., continuation=0., native=0.)
    for start in range(0, len(frames), window):
        hidden, state = stream.step(tuple(frames[start:start+window]), context='wide-train', offset=start, state=state, detach_history=True)
        rows = [p for p in range(start, start+len(hidden)) if p >= c-1]
        if not rows: continue
        h = hidden[torch.tensor([p-start for p in rows], device=device)]
        ends = torch.tensor([int(p-(c-1) == a) for p in rows], device=device)
        stop = F.cross_entropy(model.stop_logits(h, 'assembled').double(), ends, reduction='sum')/(a+1)
        loss = stop; log['stop'] += float(stop.detach())
        cont = [p for p in rows if p-(c-1) < a]
        for g in range(0, len(cont), 64):
            group = cont[g:g+64]; index = [p-(c-1) for p in group]
            noise = torch.randn(len(group), samples, width, generator=gen, device=device)
            total, native = losses(model, hidden[torch.tensor([p-start for p in group], device=device)], codes[index],
                                   {n: x[index] for n, x in counts.items()}, [frames[p+1] for p in group], noise, target=target)
            part = total*len(group)/a; loss = loss+part; log['continuation'] += float(part.detach())
            log['native'] += float(native.detach())*len(group)/a
        need(bool(torch.isfinite(loss)), 'WIDE_TRAIN_NONFINITE'); loss.backward()
    return dict(log, atoms=len(frames))


def train_document(model, opt, item, request, target, device, gen, *, window, samples, clip):
    opt.zero_grad(set_to_none=True)
    log = compute(model, item, request, target, device, gen, window=window, samples=samples)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    need(bool(torch.isfinite(norm)), 'WIDE_TRAIN_GRADIENT'); opt.step()
    return dict(log, grad_norm=float(norm))
