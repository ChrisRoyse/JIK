"""Atom-chunked full-history forward with per-position losses evaluated in row tiles.

The chunked forward (model/chunked_full_history.py) still called the stop and
continuation heads once per answer position. Every head is row-wise and
returns the mean over its rows, so a tile of B rows contributes B*mean, which
is the same sum of per-position losses with the same 1/(a+1) and 1/a weights.
Float rounding differs; values do not otherwise change.

Per-position records keep their schema. Each row's stop, continuation and
weighted loss is rebuilt from the tile's own row-wise outputs (stop logits,
region logits, window-end NLL, energy joint/lane rows), and every tile must
reproduce the head's own mean from those rows (BATCHED_LOSS_ROW_SUM) before
its loss is used. The END position is evaluated alone, exactly as before,
because the credit probe differentiates it separately.

Tiles are sized from fixed limits only: at most ROWS rows (the heads' own
batch limit), the existing placement output and energy workspace budgets at
every proposal (the microtiles formula), and at most PAD times the one-row
window-end positions per lane (those heads evaluate every row of a tile up to
its largest count). A single row over the batch budget
is evaluated alone, as the one-row path did, and the heads' guards decide.

The native placement and its energy score (model/native_stochastic_placement.py)
loop over rows, lanes and sample pairs in Python. native_rows evaluates the
same arithmetic for a whole tile per lane: windows are zero-padded to the
tile's largest count (the same PAD bound) and masked, so padded entries add
zero to every distance and receive zero gradient. The placement's own
validate() and the energy score's variance, sample-count, layout, finiteness
and workspace checks run unchanged on the real rows.
Never installed by default: callers must qualify their runtime and population.
"""
from contextlib import contextmanager
from itertools import combinations
import math

import torch
from torch.nn import functional as F

from model import answer_full_history as reference
from model import chunked_full_history as chunked
from model.native_open_window_answer import OpenWindowForecaster as Forecaster

ROWS = 64
PAD = 2                    # padded window-end positions per tile <= PAD x real positions, per lane
ROW_SUM_TOLERANCE = 1e-9   # double-precision decomposition of the head's own mean
ENERGY_BYTES = 512 << 20   # energy_loss default workspace allowance, per proposal call
CALLS = [0]                # proves the wrapped forecaster.losses reached this tile form


def tiles(frames, lo, hi, model, samples, working_bytes, windows):
    """Row spans in [lo, hi); target of position i is frames[i+1], its window counts windows[i]."""
    need = reference.need
    need(type(working_bytes) is int and working_bytes > 0 and 2 <= samples <= 8, 'BATCHED_LOSS_POLICY')
    count = len(model.forecaster.proposals); output = next(iter(model.forecaster.placement.values())).output_bytes
    spans = []; start = lo
    while start < hi:
        end = start; elements = 0; top = {}; total = {}
        while end < hi and end-start < ROWS:
            candidate = elements+sum(x.numel() for x in frames[end+1].values())
            grown_top = {n:max(top.get(n, 0), w) for n, w in windows[end].items()}
            grown_total = {n:total.get(n, 0)+w for n, w in windows[end].items()}
            # Window-end heads evaluate every row up to the tile's largest count:
            # padding may at most double the one-row work in any lane.
            if count*4*8*candidate*(samples+samples*(samples-1)//2) > working_bytes \
                    or count*4*candidate*samples > output \
                    or any((end-start+1)*grown_top[n] > PAD*grown_total[n] for n in grown_top):
                break
            elements, end, top, total = candidate, end+1, grown_top, grown_total
        end = max(end, start+1)   # over budget alone: the one-row heads decide
        spans.append((start, end)); start = end
    return spans


def _padded(rows, name, size, device):
    """(B, size, d) zero-padded stack of rows[i][name] (W_i, d); padding carries no gradient."""
    first = rows[0][name]; out = first.new_zeros((len(rows), size, first.shape[1]))
    for i, row in enumerate(rows): out[i, :len(row[name])] = row[name]
    return out


def native_rows(placement, context, codes, counts, noise, targets, target):
    """Tile form of NativeStochasticPlacement.forward + energy_loss(empirical=False)."""
    need = reference.need
    b, s, rows = placement.validate(context, codes, counts, noise, target)
    roster = placement.roster; device = context.device
    need(isinstance(targets, (tuple, list)) and len(targets) == b and 0 < b <= 64, 'PLACEMENT_SCORE_BATCH')
    scales = {n:float(v) for n, v in placement.variances().items()}
    need(tuple(scales) == roster and all(math.isfinite(v) and v > 0 for v in scales.values()),
         'PLACEMENT_SCORE_VARIANCE')
    need(2 <= s <= 8, 'PLACEMENT_SCORE_SAMPLES')
    with torch.no_grad():
        regions = target.values(codes).detach()
        base = target.reconstruct(regions, rows)
    elements = 0
    for i, (row, goal) in enumerate(zip(rows, targets)):
        need(set(goal) == set(roster), 'PLACEMENT_SCORE_ROSTER')
        for n in roster:
            y = goal[n]
            need(isinstance(y, torch.Tensor) and y.ndim == 2 and y.shape == base[i][n].shape
                 and y.shape[0] == row[n] and y.numel() > 0 and y.dtype in (torch.float32, torch.float64)
                 and y.device == device and not y.requires_grad, 'PLACEMENT_SCORE_LAYOUT')
            elements += y.numel()
    need(4*8*elements*(s+s*(s-1)//2) <= ENERGY_BYTES, 'PLACEMENT_SCORE_MEMORY')
    first, second = (torch.tensor(v, dtype=torch.long, device=device) for v in zip(*combinations(range(s), 2)))
    finite = []; td = []; pd = []; lanes = {}
    for lane, n in enumerate(roster):
        windows = [row[n] for row in rows]; size = max(windows)
        live = torch.arange(size, device=device)[None] < torch.tensor(windows, device=device)[:, None]
        with torch.no_grad():
            positions = target.encoder.position(torch.arange(size, device=device)).detach()
            fixed_base = _padded(base, n, size, device); goal = _padded(targets, n, size, device)
        fixed = placement.context[n](context[:, lane])+placement.region[n](regions)
        random = placement.noise[n](noise)
        positional = placement.position[n](positions)
        value = fixed[:, None, None, :]+random[:, :, None, :]+positional[None, None, :, :]
        scale = getattr(placement, 'variance_'+str(lane)).sqrt()
        x = fixed_base[:, None]+scale*placement.residual[n](value)          # (B, S, W, d)
        mask = live[:, None, :, None]
        finite.extend((torch.where(mask, x, 0.).isfinite().all(), goal.isfinite().all()))
        x = x.double()*mask; y = goal.double()
        norm = torch.tensor([math.sqrt(w*goal.shape[2]*scales[n]) for w in windows],
                            dtype=torch.float64, device=device)[:, None]
        distance = torch.linalg.vector_norm((x-y[:, None]).flatten(2), dim=2)/norm
        flat = x.flatten(2)
        pairs = torch.linalg.vector_norm(flat[:, first]-flat[:, second], dim=2)/norm
        lanes[n] = distance.mean(1)-.5*pairs.mean(1); td.append(distance); pd.append(pairs)
    need(bool(torch.stack(finite).all()), 'PLACEMENT_NONFINITE_OUTPUT')
    width = math.sqrt(len(roster))
    joint = (torch.linalg.vector_norm(torch.stack(td), dim=0)/width).mean(1)         - .5*(torch.linalg.vector_norm(torch.stack(pd), dim=0)/width).mean(1)
    rows_loss = torch.stack([lanes[n] for n in roster]).mean(0)+joint
    return dict(loss=rows_loss.mean(), joint=joint, lanes=lanes)


def losses(self, hidden, codes, counts, targets, noise, *, target):
    """NativePlacementForecaster.losses with the placement/energy pair in tile form.

    Installed as the forecaster class method, so the training wrappers
    (transient head checkpoint and its weight-version guard) wrap it unchanged."""
    CALLS[0] += 1; rows = {}
    for name, (head, context) in self.contexts(hidden).items():
        discrete = head.loss(context, codes, counts)
        native = native_rows(self.placement[name], context, codes, counts, noise, targets, target)
        rows[name] = dict(loss=discrete['loss']+native['loss'], discrete=discrete, native=native)
    return dict(loss=torch.stack([r['loss'] for r in rows.values()]).mean(), proposals=rows)


def window_counts(item):
    """Answer position -> attested window count per lane (host-side labels, no device sync)."""
    c = len(item['context']); names = list(item['counts'])
    rows = list(zip(*(item['counts'][n].tolist() for n in names)))
    return {c-1+i:dict(zip(names, row)) for i, row in enumerate(rows)}


def _check_sum(rows, mean, label):
    total = float(sum(rows)); expected = float(mean)*len(rows)
    reference.need(abs(total-expected) <= ROW_SUM_TOLERANCE*max(1., abs(expected)), 'BATCHED_LOSS_ROW_SUM:'+label)


@torch.no_grad()
def _stop_rows(stop, end):
    """Per-row stop records with the one-row schema: loss, proposals{p: logits(1,2), loss}."""
    names = list(stop['proposals']); ce = {}
    for p in names:
        logits = stop['proposals'][p]['logits']
        label = torch.full((len(logits),), int(end), dtype=torch.long, device=logits.device)
        ce[p] = F.cross_entropy(logits.double(), label, reduction='none')
    rows = []
    for i in range(len(next(iter(ce.values())))):
        proposals = {p:dict(logits=stop['proposals'][p]['logits'][i:i+1], loss=ce[p][i]) for p in names}
        rows.append(dict(loss=torch.stack([proposals[p]['loss'] for p in names]).mean(), proposals=proposals))
    _check_sum([r['loss'] for r in rows], stop['loss'], 'stop')
    return rows


@torch.no_grad()
def _continuation_rows(model, hidden, codes, counts, out):
    forecaster = model.forecaster; roster = forecaster.roster; values = []
    for name, (head, context) in forecaster.contexts(hidden).items():
        r = out['proposals'][name]; d = r['discrete']; n = r['native']
        region = torch.stack([F.cross_entropy(score.double(), codes[:, level], reduction='none')
                              for level, score in enumerate(d['logits'])]).mean(0)
        window = torch.stack([head.counts[lane].loss(context[:, i], counts[lane])['nll']
                              for i, lane in enumerate(roster)]).mean(0)
        discrete = region+window
        _check_sum(discrete, d['loss'], 'discrete:'+name)
        native = torch.stack([n['lanes'][lane] for lane in n['lanes']]).mean(0)+n['joint']
        _check_sum(native, n['loss'], 'native:'+name)
        values.append(discrete+native)
    rows = torch.stack(values).mean(0)
    _check_sum(rows, out['loss'], 'continuation')
    return [float(x) for x in rows]


def forward(model, item, step, policy, request, target):
    need, check, transfer = reference.need, reference.check, reference.transfer
    schedule = check(item)
    need(isinstance(request, reference.NativeRequest) and request.observed == len(item['context'])
         and request.pin == item['provenance']['request'], 'FULL_HISTORY_REQUEST')
    device = next(model.parameters()).device
    frames = transfer((*item['context'], *item['answers']), device)
    c, a = len(item['context']), len(item['answers'])
    need(len(schedule) == a+1 and all(row['end'] == (i == a) for i, row in enumerate(schedule)),
         'BATCHED_LOSS_SCHEDULE')
    need(type(model.forecaster) is Forecaster and Forecaster.losses is losses, 'BATCHED_LOSS_FORECASTER')
    codes = item['codes'].to(device); counts = {n:x.to(device) for n,x in item['counts'].items()}
    windows = window_counts(item)
    noise = torch.randn(a, policy['samples'], policy['noise_width'], device=device,
        generator=torch.Generator(device=device).manual_seed(policy['noise_seed']+step))
    stream = model.stream(request); state = None; parts = []; records = []; end = None
    spans = chunked.plan(stream, frames)
    need(spans[0][0] == 0 and spans[-1][1] == len(frames)
         and all(x[1] == y[0] for x, y in zip(spans, spans[1:])), 'CHUNKED_HISTORY_SPANS')
    for lo, hi in spans:
        chunk, state = stream.step(tuple(frames[lo:hi]), context='requested-answer:'+str(item['document']),
                                   offset=lo, state=state, detach_history=False)
        need(chunk.shape[0] == hi-lo, 'CHUNKED_HISTORY_HIDDEN')
        first, last = max(lo, c-1), min(hi, c-1+a)   # answer positions with a continuation target
        for s, e in (tiles(frames, first, last, model, policy['samples'], policy['working_bytes'], windows)
                     if first < last else ()):
            hidden = chunk[s-lo:e-lo]; i0, i1 = s-(c-1), e-(c-1); b = e-s
            rc = codes[i0:i1]; rn = {n:x[i0:i1] for n,x in counts.items()}
            stop = model.stop_loss(hidden, False)
            calls = CALLS[0]
            out = model.forecaster.losses(hidden, rc, rn, frames[s+1:e+1], noise[i0:i1], target=target)
            need(CALLS[0] > calls, 'BATCHED_LOSS_NOT_INSTALLED')
            loss = stop['loss']*(b/(a+1))+out['loss']*(b/a)
            need(bool(torch.isfinite(loss)), 'FULL_HISTORY_NONFINITE')
            stops = _stop_rows(stop, False); conts = _continuation_rows(model, hidden, rc, rn, out)
            for k in range(b):
                weighted = float(stops[k]['loss'])/(a+1)+conts[k]/a
                records.append(dict(**schedule[i0+k], stop=reference.cpu(stops[k]), continuation=conts[k],
                                    weighted_loss=weighted))
            parts.append(loss)
        if hi == len(frames):
            hidden = chunk[hi-1-lo:hi-lo]; row = schedule[a]
            stop = model.stop_loss(hidden, True); end = stop['loss']/(a+1)
            need(bool(torch.isfinite(end)), 'FULL_HISTORY_NONFINITE')
            records.append(dict(**row, stop=reference.cpu(stop), continuation=None, weighted_loss=float(end.detach())))
    need(end is not None and len(records) == a+1 and sum(r['end'] for r in records) == 1
         and all({k:r[k] for k in row} == row for r, row in zip(records, schedule)), 'FULL_HISTORY_COVERAGE')
    return torch.stack(parts+[end]).sum(), end, records


ORIGINAL = reference.forward
ORIGINAL_LOSSES = Forecaster.losses


@contextmanager
def batched_losses():
    reference.need(reference.forward is ORIGINAL and Forecaster.losses is ORIGINAL_LOSSES,
                   'BATCHED_LOSS_POLICY_CONFLICT')
    reference.forward = forward; Forecaster.losses = losses
    try:
        yield
    finally:
        intact = reference.forward is forward and Forecaster.losses is losses
        reference.forward = ORIGINAL; Forecaster.losses = ORIGINAL_LOSSES
        reference.need(intact, 'BATCHED_LOSS_POLICY_CHANGED')
