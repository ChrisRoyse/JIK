"""Sampled autonomous answers of a wide predictor, persisted as a verifiable event stream (#29).

model/complete_answer_trace.py requires every stop decision to be the argmax of the stop
logits; that is the v4 greedy rule, which decoding-rule-comparison-v1 measured to loop. Here
END, region codes and window counts are drawn from the model's own probabilities. Each event
carries its stop logits and the uniform draw that decided it, so a reader re-derives every
stop decision: END iff draw < P(end), with P(end) computed in float64 on the CPU from the
persisted logits (the same computation the generator used). The emitted slots are always
the composed placement; with a snap pool, the atom fed back into the history is the
nearest real TRAIN atom in the sampled region (snapped-decoding-v1), recorded per event.
With a retriever (audit/retrieval_decoding.Retriever, sampled_retrieval), the emitted slots and
the fed-back atom are one real TRAIN atom of the sampled region, drawn from the retriever's
context-weighted distribution with its own seeded generator; no composed placement is made.
With a length plan (model/length_plan.Plan, planned_snap), the plan's head reads the state after
the prefix once and fixes the length n; the stop draw is still made and persisted at every step
(so the random stream, and hence every atom, is the one sampled_snap would produce), but the
trajectory ends iff n atoms have been generated. Every event carries the plan (head output y
and n); a reader re-derives n from y and every stop decision from n.
A trajectory ends on its own END, on a declared physical refusal, or at CAP steps, where it
is sealed as censored, never as ended. No reference length or content enters.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import struct
import time

import numpy as np
import torch

from claims.process_conditions import write_committed
from model.complete_answer_trace import EVENT_BYTES, PHYSICAL, tensor_bytes
from model.concat_prefix_stream import bind_concat
from model.length_plan import check_plan
from model.native_device_transport import transfer
from model.native_population_training import cpu, fingerprint
from model.native_request_input import NativeRequest
from text.capability_answer_source import stamp
from text.constellation_corpus import canonical, digest, file_sha, need

SCHEMA = 'sampled-native-answer-v1'
CAP = 4000


class SnapPool:
    """Pinned TRAIN atoms (audit/wide_snap_pool.py): per-sense vectors, code tuples, variances."""
    def __init__(self, path, pin, roster, device):
        need(file_sha(path) == pin, 'WIDE_TRACE_POOL_PIN'); saved = torch.load(path, map_location='cpu', weights_only=True)
        need(set(saved) == {'x', 'codes', 'census'} and set(saved['x']) == set(roster), 'WIDE_TRACE_POOL_FIELDS')
        self.x = {n: v.to(device) for n, v in saved['x'].items()}; self.codes = saved['codes'].to(device)
        self.roster, self.pin, self.census = tuple(roster), pin, saved['census']

    def snap(self, sample, code, variances):
        for depth in range(len(code), 0, -1):
            mask = (self.codes[:, :depth] == code[None, :depth]).all(1)
            if bool(mask.any()): break
        else:
            raise ValueError('WIDE_TRACE_SNAP_EMPTY_REGION')
        index = mask.nonzero()[:, 0]; distance = 0.
        for n in self.roster:
            x = sample[n].mean(0)
            distance = distance+((self.x[n][index]-x[None])**2).sum(1)/(x.numel()*float(variances[n]))
        best = int(index[distance.argmin()])
        return {n: self.x[n][best:best+1] for n in self.roster}, depth, best


class Rows:
    """Read-only row access to a pinned float32 [N, 768] file: rows[q:q+1] -> device tensor (as SnapPool.x[n])."""
    def __init__(self, array, device): self.array, self.device = array, device

    def __getitem__(self, key):
        need(isinstance(key, slice), 'WIDE_TRACE_POOL_ROWS'); return torch.from_numpy(np.array(self.array[key], copy=True)).to(self.device)

    def __len__(self): return len(self.array)


class FullSnapPool:
    """The full-TRAIN snap pool (audit/full_snap_pool.py), loaded by the sha256 of its pool.json.

    Same rule as SnapPool: the nearest pool row within the deepest non-empty prefix of the sampled code,
    distance sum_n ||x_n - mean(sample_n)||^2 / (768 var_n). Here every distance that decides is exact in
    float64 (CPU), and ties go to the lowest row. The pool (~93 GB) does not fit the GPU, so a certified lower
    bound, ||x - q|| >= ||s q8 - q|| - e from each row's int8 copy and its exact quantisation error (computed
    in float64 on the GPU over the whole prefix range), orders the candidates and excludes any whose bound,
    less the declared slack, exceeds the best exact distance. A second bound from the int8 residual (host RAM,
    ||x - q|| >= ||s q8 + s2 r8 - q|| - e2) is applied before any row is read from disk, so the fp32 rows read
    are the near-ties only. Both copies (~23 GB each) load at the first snap, so a reader that only feeds rows
    back (x[n][q:q+1]) never holds them. Every GATE-th snap is re-done by brute force over the whole range and
    must agree (fail closed). stats records counts and seconds per stage.
    """
    GATE, SLACK, BATCH = 997, 1e-6, 256

    def __init__(self, path, pin, roster, device):
        from concurrent.futures import ThreadPoolExecutor
        path = Path(path); need(file_sha(path) == pin, 'WIDE_TRACE_POOL_PIN'); m = json.loads(path.read_bytes())
        need(m['schema'] == 'full-snap-pool-v1' and m.get('kind') == 'int8x2' and tuple(m['roster']) == tuple(roster), 'WIDE_TRACE_FULL_POOL_SCHEMA')
        files = {**{Path(m['vectors']['path'])/n: s for n, s in m['vectors']['files'].items()},
                 **{Path(m['index']['path'])/n: s for n, s in m['index']['files'].items()},
                 **{Path(m['residual']['path'])/n: s for n, s in m['residual']['files'].items()}}
        with ThreadPoolExecutor(8) as ex: got = list(ex.map(file_sha, files))
        need(got == list(files.values()), 'WIDE_TRACE_FULL_POOL_FILES'); self.files = sorted(map(str, files))
        self.stamps = {p: stamp(p) for p in files}
        v, ix = Path(m['vectors']['path']), Path(m['index']['path']); K = len(roster)
        self.uids = np.load(v/'uids.npy'); codes = np.load(v/'codes.npy').astype(np.int64); N = len(codes)
        self.key = (codes[:, 0] << 16) | (codes[:, 1] << 8) | codes[:, 2]; need(bool((np.diff(self.key) >= 0).all()), 'WIDE_TRACE_FULL_POOL_ORDER')
        self.codes = torch.from_numpy(codes).to(device)
        self.host = [np.load(v/f'x-{i}.npy', mmap_mode='r') for i in range(K)]
        self.x = {n: Rows(self.host[i], device) for i, n in enumerate(roster)}
        self.index_dir, self.residual_dir, self.q8 = ix, Path(m['residual']['path']), None
        need(all(len(a) == N for a in self.host), 'WIDE_TRACE_FULL_POOL_ROWS')
        self.roster, self.pin, self.census, self.device = tuple(roster), pin, m['census'], device
        self.stats = dict(snaps=0, candidates=0, bound2=0, exact=0, brute_force_checks=0, depth={'1': 0, '2': 0, '3': 0},
                          seconds=dict(bound1=0., bound2=0., exact=0., brute_force=0., load=0.))

    def fresh(self):
        need(all(stamp(p) == s for p, s in self.stamps.items()), 'WIDE_TRACE_FULL_POOL_CHANGED')

    def range(self, code, depth):
        shift = 8*(3-depth); p = 0
        for j in range(depth): p |= code[j] << (8*(2-j))
        return int(np.searchsorted(self.key, p, 'left')), int(np.searchsorted(self.key, p+(1 << shift), 'left'))

    def load_index(self):
        K, N = len(self.roster), len(self.key); ix, rd = self.index_dir, self.residual_dir; t = time.perf_counter()
        self.r8 = [np.load(rd/f'r8-{i}.npy') for i in range(K)]  # host RAM; only the rows a bound2 batch needs cross to the GPU
        self.s2 = [torch.from_numpy(np.load(rd/f'scale2-{i}.npy').astype(np.float64)).to(self.device) for i in range(K)]
        self.e2 = [torch.from_numpy(np.load(rd/f'qerr2-{i}.npy').astype(np.float64)).to(self.device) for i in range(K)]
        need(all(len(a) == N for a in self.r8) and all(a.shape[0] == N for a in self.s2+self.e2), 'WIDE_TRACE_FULL_POOL_RESIDUAL')
        self.q8 = [torch.from_numpy(np.load(ix/f'q8-{i}.npy')).to(self.device) for i in range(K)]
        self.scale = [torch.from_numpy(np.load(ix/f'scale-{i}.npy')).to(self.device) for i in range(K)]
        self.qerr = [torch.from_numpy(np.load(ix/f'qerr-{i}.npy')).to(self.device) for i in range(K)]
        need(all(a.shape[0] == N for a in self.q8+self.scale+self.qerr) and all(a.dtype == torch.int8 for a in self.q8), 'WIDE_TRACE_FULL_POOL_INDEX')
        self.stats['seconds']['load'] += time.perf_counter()-t

    def bound2(self, rows, q, w):
        """Float64 on the GPU: y is formed by the same elementwise products and sums as before, so it is bit-equal;
        only the norm's summation order differs (ulps), which the declared slack covers. Exact distances decide."""
        idx = torch.from_numpy(rows).to(self.device); b = torch.zeros(len(rows), dtype=torch.float64, device=self.device)
        for i in range(len(self.roster)):
            r = torch.from_numpy(self.r8[i][rows]).to(self.device)
            y = self.q8[i][idx].double()*self.scale[i][idx].double()[:, None]+r.double()*self.s2[i][idx][:, None]
            b += w[i]*torch.clamp(torch.linalg.vector_norm(y-q[i][None], dim=1)-self.e2[i][idx], min=0.)**2
        return b.cpu().numpy()

    def exact(self, rows, q, w):
        d = np.zeros(len(rows))
        for i in range(len(self.roster)): d = d+w[i]*((np.asarray(self.host[i][rows], np.float64)-q[i][None])**2).sum(1)
        return d

    def snap(self, sample, code, variances):
        c = [int(v) for v in code.tolist()]
        for depth in range(len(c), 0, -1):
            lo, hi = self.range(c, depth)
            if hi > lo: break
        else:
            raise ValueError('WIDE_TRACE_SNAP_EMPTY_REGION')
        if self.q8 is None: self.load_index()
        qs = [sample[n].mean(0) for n in self.roster]  # a placed multi-window sample is compared by its window mean
        w = [1./(x.numel()*float(variances[n])) for x, n in zip(qs, self.roster)]
        t0 = time.perf_counter(); bound = torch.zeros(hi-lo, dtype=torch.float64, device=self.device); slack = 0.; q64 = []; qg = []
        for i, x in enumerate(qs):
            q = x.double()
            for a in range(lo, hi, 1 << 16):
                b = min(hi, a+(1 << 16)); y = self.q8[i][a:b].double()*self.scale[i][a:b].double()[:, None]
                bound[a-lo:b-lo] += w[i]*torch.clamp(torch.linalg.vector_norm(y-q[None], dim=1)-self.qerr[i][a:b], min=0.)**2
            slack += w[i]*self.SLACK*(1.+float(torch.linalg.vector_norm(q)))**2; q64.append(q.cpu().numpy()); qg.append(q)
        order = torch.argsort(bound, stable=True).cpu().numpy(); bound = bound.cpu().numpy()[order]
        sec = self.stats['seconds']; sec['bound1'] += time.perf_counter()-t0
        best, best_row, k = np.inf, -1, 0

        def consider(rows):
            nonlocal best, best_row
            if not len(rows): return
            t = time.perf_counter(); rows = np.sort(rows); d = self.exact(rows, q64, w)
            j = int(np.argmin(d))  # first minimum = lowest row among these ties
            if d[j] < best or (d[j] == best and rows[j] < best_row): best, best_row = float(d[j]), int(rows[j])
            self.stats['exact'] += len(rows); sec['exact'] += time.perf_counter()-t
        size = self.BATCH  # doubles per batch (to 64x): a long near-tie run costs few GPU round trips; any batch size gives the same exact argmin
        while k < len(order) and bound[k]-slack <= best:
            t = time.perf_counter(); rows = order[k:k+size]+lo; b2 = self.bound2(rows, qg, w)
            self.stats['bound2'] += len(rows); sec['bound2'] += time.perf_counter()-t; o = np.argsort(b2, kind='stable')
            if b2[o[0]]-slack <= best: consider(rows[o[:1]])  # the most promising row first, so best is tight
            consider(rows[o[1:]][b2[o[1:]]-slack <= best]); k += size; size = min(2*size, 64*self.BATCH)
        self.stats['snaps'] += 1; self.stats['candidates'] += hi-lo; self.stats['depth'][str(depth)] += 1
        if self.stats['snaps'] % self.GATE == 0:
            t = time.perf_counter(); d = np.concatenate([self.exact(np.arange(a, min(hi, a+4096)), q64, w) for a in range(lo, hi, 4096)])
            need(int(np.argmin(d))+lo == best_row and float(d.min()) == best, 'WIDE_TRACE_FULL_POOL_BRUTE_FORCE')
            self.stats['brute_force_checks'] += 1; self.fresh(); sec['brute_force'] += time.perf_counter()-t
        return {n: self.x[n][best_row:best_row+1] for n in self.roster}, depth, best_row


def load_pool(report_dir, report_pin, roster, device):
    """A pinned pool report -> SnapPool (wide-snap-pool-v1) or FullSnapPool (full-snap-pool-v1, index stage)."""
    report_dir = Path(report_dir); need(file_sha(report_dir/'report.json') == report_pin, 'WIDE_TRACE_POOL_REPORT_PIN')
    r = json.loads((report_dir/'report.json').read_bytes()); ref = r['pool']
    if r['schema'] == 'full-snap-pool-v1':
        need(r['stage'] == 'index' and r['complete'], 'WIDE_TRACE_FULL_POOL_REPORT'); return FullSnapPool(Path(ref['path']), ref['sha256'], roster, device)
    return SnapPool(Path(ref['path']), ref['sha256'], roster, device)


def pool_files(report_dir):
    """Every file a pool report makes the worker open (for the cohort's declared-input hook)."""
    report_dir = Path(report_dir); r = json.loads((report_dir/'report.json').read_bytes()); out = {report_dir/'report.json', Path(r['pool']['path'])}
    if r['schema'] == 'full-snap-pool-v1':
        m = json.loads(Path(r['pool']['path']).read_bytes())
        for part in ('vectors', 'index', 'residual'):
            if part in m: out.update(Path(m[part]['path'])/n for n in m[part]['files'])
    return {p.resolve() for p in out}


class PickShift:
    """The C1 pick scorer (audit/pick_scorer.py, #30 comment 6787173651), loaded by the sha256 of its shift.pt.
    It shifts each sense's snap query by A_n h_n (h_n lane n of the predictor state); the snap itself is unchanged,
    so a zero shift adds exact zeros and the pick is today's. Cost per step: one width x 768 product per sense, O(1) in N."""
    def __init__(self, path, pin, roster, width, device):
        need(file_sha(path) == pin, 'WIDE_TRACE_SHIFT_PIN'); saved = torch.load(path, map_location='cpu', weights_only=True)
        need(set(saved) == {'a.'+n for n in roster} | {'log_tau'}
             and all(saved['a.'+n].shape == (768, width) and bool(torch.isfinite(saved['a.'+n]).all()) for n in roster), 'WIDE_TRACE_SHIFT_FIELDS')
        self.a = {n: saved['a.'+n].float().to(device) for n in roster}; self.roster, self.pin = tuple(roster), pin

    @classmethod
    def zero(cls, roster, width, device):
        self = cls.__new__(cls); self.roster, self.pin = tuple(roster), 'zero'
        self.a = {n: torch.zeros(768, width, device=device) for n in roster}; return self

    def __call__(self, hidden):  # hidden (1, lanes, width) -> {n: (1, 768)}
        return {n: hidden[:, i]@self.a[n].T for i, n in enumerate(self.roster)}


def stop_probability(logits):
    return float(logits.double().softmax(-1)[0, 1])


def rollout(model, prefix, *, request, target, context, seed, pool=None, retriever=None, plan=None, shift=None):
    need(isinstance(request, NativeRequest) and request.observed == len(prefix) and prefix
         and type(seed) is int and seed >= 0 and isinstance(context, str) and context, 'WIDE_TRACE_REQUEST')
    need(all(set(f) == set(model.roster) for f in prefix), 'WIDE_TRACE_PREFIX_ROSTER')
    need(retriever is None or (pool is not None and retriever.pool is pool), 'WIDE_TRACE_RETRIEVER_POOL')
    need(plan is None or (pool is not None and retriever is None), 'WIDE_TRACE_PLAN_POOL')
    need(shift is None or (pool is not None and retriever is None and shift.roster == tuple(model.roster)), 'WIDE_TRACE_SHIFT_POOL')
    placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
    device = next(model.parameters()).device
    stream = bind_concat(model.stream(), model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    choice = torch.Generator(device=device).manual_seed(seed+7919)
    pick_rng = torch.Generator(device=device).manual_seed(seed+104729) if retriever is not None else None
    state = hidden = None; offset = generated = 0
    with torch.no_grad():
        for frame in transfer(prefix, device):
            hidden, state = stream.step((frame,), context=context, offset=offset, state=state, detach_history=True)
            offset += 1
        planned = None if plan is None else dict(plan=check_plan(plan(hidden, CAP), CAP))
        while generated < CAP:
            logits = model.stop_logits(hidden, 'assembled').detach().cpu()
            draw = float(torch.rand((), generator=choice, device=device))
            if (draw < stop_probability(logits)) if planned is None else generated == planned['plan']['length']:
                yield dict(kind='end', proposal='assembled', generated=generated, stop_logits=logits.clone(), stop_draw=draw,
                           **(planned or {}))
                return
            forecast = model.forecast(hidden, generator=choice)
            if retriever is not None:
                frame, depth, pick = retriever.pick(hidden, forecast['codes'][0], pick_rng); feed = frame
                history = dict(pool_index=pick, depth=depth)
            else:
                noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
                sample = placement(hidden, forecast['codes'], forecast['counts'], noise, target=target)[0]
                frame = {n: sample[n][0].detach() for n in model.roster}; history = None; feed = frame
            if pool is not None and retriever is None:
                query = frame if shift is None else {n: frame[n]+d[0][None] for n, d in shift(hidden).items()}
                feed, depth, pick = pool.snap(query, forecast['codes'][0], variances); history = dict(pool_index=pick, depth=depth)
            hidden, state = stream.step((feed,), context=context, offset=offset, state=state, detach_history=True)
            offset += 1
            yield dict(kind='constellation', proposal='assembled', index=generated, source='predicted',
                       slots={n: x.clone() for n, x in frame.items()}, codes=forecast['codes'].clone(),
                       counts={n: x.clone() for n, x in forecast['counts'].items()}, stop_logits=logits.clone(),
                       stop_draw=draw, history=history, **(planned or {}))
            generated += 1


def event_check(event, roster, generated, snapped, plan=None):
    """plan None: END iff draw < P(end). plan a dict: the event carries exactly it, END iff generated == its length."""
    need(isinstance(event, dict) and event.get('proposal') == 'assembled' and event.get('kind') in ('constellation', 'end'),
         'WIDE_TRACE_EVENT')
    logits, draw = event.get('stop_logits'), event.get('stop_draw')
    need(isinstance(logits, torch.Tensor) and logits.shape == (1, 2) and bool(torch.isfinite(logits).all())
         and type(draw) is float and 0. <= draw < 1., 'WIDE_TRACE_STOP')
    if plan is None: need('plan' not in event, 'WIDE_TRACE_UNPLANNED'); ended = draw < stop_probability(logits)
    else: need(event.get('plan') == plan, 'WIDE_TRACE_PLAN'); ended = generated == plan['length']
    if event['kind'] == 'end':
        need(ended and event.get('generated') == generated, 'WIDE_TRACE_END'); return generated, True
    need(not ended and event.get('index') == generated and event.get('source') == 'predicted'
         and set(event['slots']) == set(roster), 'WIDE_TRACE_ORDER')
    need((event['history'] is None) == (not snapped), 'WIDE_TRACE_HISTORY')
    for name, value in event['slots'].items():
        need(isinstance(value, torch.Tensor) and value.ndim == 2 and value.shape[1] == 768 and len(value) > 0
             and value.dtype == torch.float32 and not value.requires_grad and bool(torch.isfinite(value).all()),
             'WIDE_TRACE_NATIVE:'+name)
    return generated+1, False


def first_plan(event, planned):
    return check_plan(event.get('plan'), CAP) if planned else None


def collect(model, prefix, *, request, target, context, seed, output, authority, pool=None, retriever=None, plan=None, shift=None):
    """No future/reference argument. The caller binds the actual public prefix."""
    began = time.perf_counter(); output = Path(output); output.mkdir(exist_ok=False)
    model_pin = fingerprint(model.state_dict()); frozen = fingerprint(target.state_dict())
    manifest = dict(schema=SCHEMA, authority=authority, model=model_pin, target=frozen, roster=list(model.roster),
                    proposal='assembled', context=context, seed=seed, prefix=fingerprint(prefix), observed_atoms=len(prefix),
                    request=request.pin, request_descriptor=json.loads(request.descriptor), cache_bytes=model.cache_bytes,
                    serialized_event_bytes=EVENT_BYTES, cap=CAP, pool=None if pool is None else pool.pin,
                    decoding='sampled' if pool is None else 'sampled_retrieval' if retriever is not None
                    else 'sampled_snap' if plan is None else 'planned_snap', reference_visible=False)
    if retriever is not None: manifest['retriever'] = retriever.pin
    if plan is not None: manifest['plan'] = plan.pin
    if shift is not None: manifest['shift'] = shift.pin
    manifest_pin = write_committed(output/'request.json', manifest)
    generator = None; generated = count = 0; ended = False; refusal = None; chain = manifest_pin; fixed = None
    phases = dict(prepare=time.perf_counter()-began, open=0., generation=0., persistence=0., seal=0.)
    try:
        tick = time.perf_counter()  # file creation can stall on ZFS: it is a phase, not unaccounted time
        generator = rollout(model, prefix, request=request, target=target, context=context, seed=seed, pool=pool,
                            retriever=retriever, plan=plan, shift=shift)
        with (output/'events.bin').open('xb') as stream, (output/'index.jsonl').open('x') as index:
            phases['open'] = time.perf_counter()-tick
            while True:
                tick = time.perf_counter()
                try: event = next(generator)
                except ValueError as exc:
                    if str(exc) not in PHYSICAL: raise
                    refusal = str(exc); phases['generation'] += time.perf_counter()-tick; break
                except StopIteration: phases['generation'] += time.perf_counter()-tick; break
                phases['generation'] += time.perf_counter()-tick; tick = time.perf_counter()
                if count == 0: fixed = first_plan(event, plan is not None)
                generated, ended = event_check(event, model.roster, generated, pool is not None, fixed)
                need(tensor_bytes(event) <= EVENT_BYTES, 'WIDE_TRACE_EVENT_MEMORY')
                value = cpu(event); buffer = io.BytesIO(); torch.save(value, buffer); raw = buffer.getvalue()
                need(len(raw) <= EVENT_BYTES, 'WIDE_TRACE_SERIALIZED_MEMORY')
                row = dict(ordinal=count, offset=stream.tell(), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                           value=fingerprint(value), previous=chain)
                chain = digest(canonical(row)); row['chain'] = chain
                need(stream.write(struct.pack('>Q', len(raw))) == 8 and stream.write(raw) == len(raw), 'WIDE_TRACE_SHORT_WRITE')
                index.write(json.dumps(row, sort_keys=True)+'\n'); count += 1
                del event, value, buffer, raw
                phases['persistence'] += time.perf_counter()-tick
                if ended: break
            tick = time.perf_counter()
            stream.flush(); os.fsync(stream.fileno()); index.flush(); os.fsync(index.fileno())
        generator.close()
        need(fingerprint(model.state_dict()) == model_pin and fingerprint(target.state_dict()) == frozen, 'WIDE_TRACE_WEIGHTS_CHANGED')
        capped = not ended and refusal is None
        need(not capped or generated == CAP, 'WIDE_TRACE_TERMINATION')
        files = {n: file_sha(output/n) for n in ('request.json', 'events.bin', 'index.jsonl')}
        phases['seal'] = time.perf_counter()-tick
        report = dict(complete=True, status='ended' if ended else 'capped' if capped else 'physical_refusal', refusal=refusal,
                      generated_atoms=generated, events=count, chain=chain, files=files, phases=phases,
                      seconds=time.perf_counter()-began, model_ended=ended, reference_length_visible=False,
                      semantic_validity_established=False, generator_closed=True)
        if plan is not None: report['plan'] = fixed
        need(.9 <= sum(phases.values())/report['seconds'] <= 1.001, 'WIDE_TRACE_PHASES')
        return write_committed(output/'report.json', report)
    except BaseException as exc:
        write_committed(output/'failure.json', dict(error=type(exc).__name__, detail=str(exc)))
        raise
    finally:
        if generator is not None: generator.close()


def replay(output, pin):
    """Authenticate the whole stream and re-derive every stop decision; yield CPU events."""
    output = Path(output)
    need(file_sha(output/'report.json') == pin and not (output/'failure.json').exists(), 'WIDE_TRACE_REPORT')
    report = json.loads((output/'report.json').read_bytes())
    paths = {n: output/n for n in ('request.json', 'events.bin', 'index.jsonl')}
    need(set(report['files']) == set(paths), 'WIDE_TRACE_FILES')
    for n, p in paths.items(): need(file_sha(p) == report['files'][n], 'WIDE_TRACE_BYTES')
    snapshots = {n: stamp(p) for n, p in paths.items()}
    request = json.loads(paths['request.json'].read_bytes()); count = generated = 0; ended = False
    chain = report['files']['request.json']; snapped = request['pool'] is not None
    planned = request.get('plan') is not None; fixed = None
    need(planned == (request['decoding'] == 'planned_snap') and (not planned or snapped), 'WIDE_TRACE_PLAN_DECODING')
    need(request.get('shift') is None or (snapped and request['decoding'] in ('sampled_snap', 'planned_snap')), 'WIDE_TRACE_SHIFT_DECODING')
    need(request['schema'] == SCHEMA and request['serialized_event_bytes'] == EVENT_BYTES and request['cap'] == CAP
         and report['complete'] and report['reference_length_visible'] is False, 'WIDE_TRACE_SCHEMA')
    with paths['events.bin'].open('rb') as stream, paths['index.jsonl'].open() as index:
        for line in index:
            row = json.loads(line)
            need(not ended and row['ordinal'] == count and row['offset'] == stream.tell() and row['previous'] == chain,
                 'WIDE_TRACE_INDEX')
            chain = digest(canonical({k: v for k, v in row.items() if k != 'chain'}))
            need(chain == row['chain'] and type(row['bytes']) is int and 0 < row['bytes'] <= EVENT_BYTES, 'WIDE_TRACE_CHAIN')
            header = stream.read(8)
            need(len(header) == 8 and struct.unpack('>Q', header)[0] == row['bytes'], 'WIDE_TRACE_FRAME')
            raw = stream.read(row['bytes'])
            need(len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256'], 'WIDE_TRACE_PAYLOAD')
            event = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True); del raw
            need(fingerprint(event) == row['value'], 'WIDE_TRACE_VALUE')
            if count == 0: fixed = first_plan(event, planned)
            generated, ended = event_check(event, request['roster'], generated, snapped, fixed)
            count += 1; yield event
        need(stream.read(1) == b'', 'WIDE_TRACE_TRAILING_BYTES')
    need(generated == report['generated_atoms'] and count == report['events'] and chain == report['chain']
         and ended == report['model_ended'] and report.get('plan') == fixed, 'WIDE_TRACE_RECOUNT')
    need((ended and report['status'] == 'ended' and report['refusal'] is None)
         or (not ended and report['status'] == 'capped' and generated == CAP and report['refusal'] is None)
         or (not ended and report['status'] == 'physical_refusal' and report['refusal'] in PHYSICAL), 'WIDE_TRACE_TERMINAL')
    need(all(stamp(p) == snapshots[n] for n, p in paths.items()) and file_sha(output/'report.json') == pin,
         'WIDE_TRACE_CHANGED')
