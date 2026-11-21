"""Admission measured on the constellation, not on a lens alone (#30 v9). Written 2026-11-12, before any v9 reading.

Operator, 2026-11-12: "the meaning of one vector is where all the other vectors land in the array of vectors that form a
constellation ... a single vector is an index". Through v8 the admission estimator scored each sense's own answer list, one
sense at a time, in a greedy order that began with a sense alone. This file keeps the same bound and the same thresholds
(0.05 bits, NMI 0.6; nothing is tuned) and changes what is measured:

  bound      held-out log-loss bound over ALL outcomes with the TRAIN frequency prior as the base (Bits of Grounded
             Information, as audit/address_answers.py Bits): a readout of the typed readings (audit/address_whole.py
             Readout) is fitted on development fold 0 and scored on fold 1; intervals are 2,000 case-cluster resamples;
  whole      the bits the whole constellation carries about the next citation;
  blinded    for every unit, the bits lost when the readout is refitted without that unit's readings, the rest of the
             panel present: the contract's "conditional on the panel" read literally;
  panel      units whose loss on fold 0 is below 0.05 bits are removed one at a time, least loss first, each time
             refitting, until every unit left costs at least 0.05 bits when blinded. Each unit left is then certified on
             fold 1: ADMITTED iff the lower bound of its blinded loss is >= 0.05 and its NMI with every admitted unit is
             <= 0.6; NOT_ADMITTED iff the upper bound is below 0.05; else UNDERPOWERED. Known-zero controls (copy, doubled
             copy, noise) and planted positives decide whether the gate is usable, as before;
  certified  the lower bound of the admitted panel's own bits (fitted on fold 0, read on fold 1) against H(Y).
A unit alone is reported as `index_bits`, for the record only: it is a reading of an index, not a meaning.

stage lenses  units are the lenses inside the trained constellation (audit/address_joint.py). For each development event
              the constellation's KEEP nearest stored rows are taken, and each lens's landing on each of them is the
              reading (one typed entry per lens per row; an authority's standing is the mass of its rows). GPU; one lease.
stage senses  units are the model's senses (the constellation, the lookup, the association walk, the sparse and
              late-interaction readings), read as audit/address_whole.py reads them: four typed entries per sense per
              candidate authority. The run takes its admitted panel from this stage's report (--admission).
Known limit: candidates are the rows (or authorities) the full constellation lists; a blinded unit still helped choose them.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from text.constellation_corpus import file_sha, need

SCHEMA = 'address-measure-v1'
HRM, STEPS, LRM, SEEDM = 16, 500, .02, 20261117
CODE = ('audit/address_measure.py', 'audit/address_whole.py', 'audit/address_joint.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/citation_scored.py')


def code(): return {n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}


class Bound:
    """X (E, M, F) typed readings of M items; item_auth (E, M, W) the authorities each item stands for (-1 padded); units {name: columns}."""
    def __init__(self, X, item_auth, T, lp_all, case, fold, units, device):
        from audit.address_model import BOOT, SEED
        E, M, W = item_auth.shape; flat = item_auth.reshape(E, M*W); lists = []; U = 1
        for e in range(E):
            t = T[e][T[e] >= 0]; u = np.unique(np.concatenate([flat[e][flat[e] >= 0], t])); lists.append((u, t)); U = max(U, len(u))
        PA = np.zeros((E, M*W), dtype=np.int64); LP = np.zeros((E, U), dtype=np.float32); UV = np.zeros((E, U), dtype=bool); UL = np.zeros((E, U), dtype=bool); TG = np.zeros((E, U), dtype=bool); it = np.zeros((E, M), dtype=bool)
        for e, (u, t) in enumerate(lists):
            ok = flat[e] >= 0; w = np.searchsorted(u, flat[e][ok]); PA[e, ok] = w; UL[e, w] = True; UV[e, :len(u)] = True; LP[e, :len(u)] = lp_all[u]; TG[e, np.searchsorted(u, t)] = True; it[e] = np.isin(item_auth[e], t).any(1)
        g = lambda v: torch.from_numpy(v).to(device); self.device = device; self.E, self.M, self.W = E, M, W; self.X = g(np.ascontiguousarray(X, dtype=np.float32)); self.PA, self.PV, self.LP, self.UV, self.UL, self.TG = g(PA), g(flat >= 0), g(LP), g(UV), g(UL), g(TG)
        self.lp_all = g(lp_all.astype(np.float32)); self.units = {n: list(c) for n, c in units.items()}; self.fold = fold; self.cache = {}
        noise = torch.randn(E, M, 3, generator=torch.Generator(device='cpu').manual_seed(SEED)).to(device); t_ = g(it).float()
        for j, (n, d) in enumerate((('noise', 0.), ('planted-2', 2.), ('planted-0.5', .5))): self.add(n, (noise[:, :, j]+d*t_)[:, :, None])
        ids = np.unique(case, return_inverse=True)[1]; self.inv = ids; self.n = np.bincount(ids).astype(np.float64); self.draws = np.random.default_rng(SEED+7).integers(0, len(self.n), size=(BOOT, len(self.n)))
        with torch.no_grad(): self.base = ((torch.logsumexp(self.LP.masked_fill(~(self.UV & self.TG), -math.inf), 1)-torch.logsumexp(self.lp_all, 0))/math.log(2)).cpu().numpy()

    def add(self, name, cols):  # (E, M, n) more columns as one unit
        self.units[name] = list(range(self.X.shape[2], self.X.shape[2]+cols.shape[2])); self.X = torch.cat([self.X, cols.float()], 2)

    def cols(self, name):
        if name.startswith('copy:'): return self.units[name[5:]]
        if name.startswith('double:') and name not in self.units: self.add(name, 2*self.X[:, :, self.units[name[7:]]])
        return self.units[name]

    def logp(self, m, w0, c, idx, X=None):
        e = len(idx); s = m(self.X[idx] if X is None else X)[:, :, None].expand(e, self.M, self.W).reshape(e, -1); pv = self.PV[idx]; s = s.masked_fill(~pv, -math.inf); mx = s.amax(1, keepdim=True).clamp(min=-1e4)
        mass = torch.zeros(e, self.UV.shape[1], device=self.device).scatter_add_(1, self.PA[idx], torch.where(pv, (s-mx).exp(), torch.zeros((), device=self.device)))
        ul, uv, lp = self.UL[idx], self.UV[idx], w0*self.LP[idx]; sc = torch.where(ul, mass.clamp(min=1e-30).log()+mx, c)+lp; listed = torch.logsumexp(sc.masked_fill(~uv, -math.inf), 1)
        allp = torch.logsumexp(w0*self.lp_all, 0); seen = torch.logsumexp(lp.masked_fill(~uv, -math.inf), 1); rest = c+allp+torch.log1p(-(seen-allp).exp().clamp(max=1-1e-7))
        return torch.logsumexp(sc.masked_fill(~(uv & self.TG[idx]), -math.inf), 1)-torch.logaddexp(listed, rest)

    def fit(self, names):
        """Readout of these units fitted on fold 0 -> per-event log2 p(target set) for every event. No unit: the prior."""
        from audit.address_whole import Readout
        key = tuple(names)
        if key not in self.cache:
            if not names: self.cache[key] = self.base
            else:
                torch.manual_seed(SEEDM); m = Readout([c for n in names for c in self.cols(n)], HRM).to(self.device); w0 = torch.ones((), device=self.device, requires_grad=True); c = torch.zeros((), device=self.device, requires_grad=True)
                opt = torch.optim.Adam(list(m.parameters())+[w0, c], lr=LRM); idx = torch.from_numpy(np.flatnonzero(self.fold == 0)).to(self.device); X0 = self.X[idx]
                for _ in range(STEPS): opt.zero_grad(set_to_none=True); (-self.logp(m, w0, c, idx, X0).mean()).backward(); opt.step()
                with torch.no_grad(): self.cache[key] = (torch.cat([self.logp(m, w0, c, torch.arange(g, min(g+4096, self.E), device=self.device)) for g in range(0, self.E, 4096)])/math.log(2)).cpu().numpy()
        return self.cache[key]

    def interval(self, v, fold=1):
        m = self.fold == fold; s = np.bincount(self.inv[m], v[m], minlength=len(self.n)); c = np.bincount(self.inv[m], minlength=len(self.n)).astype(np.float64); boot = s[self.draws].sum(1)/np.maximum(c[self.draws].sum(1), 1)
        return dict(value=float(s.sum()/c.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def measure(b, units, scalar):
    """Whole, blinded, panel by elimination, certification, controls, D1 -> the record (admitted names under `admitted`)."""
    from audit.address_answers import nmi
    from audit.address_model import CEIL, FLOOR
    f0 = b.fold == 0; base = b.fit([]); H = b.interval(-base); whole = b.fit(units); solo = {u: b.fit([u]) for u in units}; first = max(units, key=lambda u: float((solo[u]-base)[f0].mean())); controls = {}
    for c in (f'copy:{first}', f'double:{first}', 'noise', 'planted-2', 'planted-0.5'): controls[c] = b.interval(b.fit([first, c])-solo[first])
    usable = all(controls[c]['ci'][0] < FLOOR for c in (f'copy:{first}', f'double:{first}', 'noise')) and all(controls[c]['ci'][0] >= FLOOR for c in ('planted-2', 'planted-0.5'))
    verdict = lambda iv: 'ADMITTED' if usable and iv['ci'][0] >= FLOOR else 'NOT_ADMITTED' if usable and iv['ci'][1] < FLOOR else 'UNDERPOWERED'
    without = lambda panel, u: b.fit([x for x in panel if x != u]); blinded = {u: b.interval(whole-without(units, u)) for u in units}; panel, cur, removed = list(units), whole, []
    while len(panel) > 1:
        loss = {u: float((cur-without(panel, u))[f0].mean()) for u in panel}; u = min(panel, key=loss.get)
        if loss[u] >= FLOOR: break
        nxt = without(panel, u); removed.append(dict(unit=u, design_loss=loss[u], loss_on_fold_1=b.interval(cur-nxt))); panel.remove(u); cur = nxt
    final = {u: b.interval(cur-without(panel, u)) for u in panel}; admitted, rows = [], []
    for u in sorted(panel, key=lambda u: -final[u]['value']):
        red = max([nmi(scalar[u], scalar[m]) for m in admitted], default=0.); v = verdict(final[u]); v = 'REDUNDANT' if v == 'ADMITTED' and red > CEIL else v; rows.append(dict(unit=u, blinded_bits=final[u], redundancy=red, verdict=v))
        if v == 'ADMITTED': admitted.append(u)
    admitted = [u for u in units if u in admitted]; ab = b.interval(b.fit(admitted)-base); certified = max(ab['ci'][0], 0.) if admitted else 0.
    return dict(entropy_bits=H, whole_bits=b.interval(whole-base), panel_after_elimination_bits=b.interval(cur-base), index_bits={u: b.interval(solo[u]-base) for u in units}, first=first, controls=controls, gate_usable=bool(usable),
                blinded_in_full_panel={u: dict(blinded[u], verdict=verdict(blinded[u])) for u in units}, eliminated=removed, panel=rows, admitted=admitted, admitted_panel_bits=ab, certified_panel_bits=certified,
                sufficient=bool(certified >= H['value']), deficit_bits=max(H['value']-certified, 0.), redundancy={f'{x}|{y}': nmi(scalar[x], scalar[y]) for i, x in enumerate(units) for y in units[i+1:]})


def anchor(a, ev, events):
    """The grounded anchor of these cohort events: target sets, the TRAIN frequency prior over all outcomes, case clusters and folds."""
    z = np.load(a.events/'events.npz'); pc = np.load(a.events/'pool-citing.npz'); V = ev['data']['train_universe']; total = V+ev['data']['cohort_only_citations']; toff, tids = z['target_offsets'], z['targets']
    tmax = int(np.diff(toff).max()); T = np.full((len(events), tmax), -2, dtype=np.int64)
    for i, e in enumerate(events): t = tids[toff[e]:toff[e+1]]; T[i, :len(t)] = t
    freq = np.zeros(total); freq[:V] = pc['train_occurrences']; return T, np.log((freq+1.)/(freq.sum()+total)), z['case'][events], z['fold'][z['case'][events]]


def stage_lenses(a):
    from audit.address_joint import Banks, Joint, QB, RC
    from audit.address_model import KEEP, C, D, pinned
    from audit.address_panel import cohort, sources
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, _, _ = sources(a); z, G, events, cctx = cohort(a); sel = np.isin(events, G['development_new']); events, cctx = events[sel], cctx[sel]
    tr = pinned(a.train, a.train_pin, 'MEASURE_TRAIN_PIN'); need(tr['stage'] == 'train' and tr['embed'] == list(a.embed_pin) and tr['store'] == a.store_pin and file_sha(a.train/'joint.pt') == tr['file'] and (a.limit or not tr['smoke']), 'MEASURE_TRAIN')
    gpu_ready(a.output); take_lease('30', 'address-measure-lenses')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); bank = Banks(a, st, pool_uids, device); K = len(bank.names); model = Joint(bank.widths).to(device).eval(); model.load_state_dict(torch.load(a.train/'joint.pt', map_location=device, weights_only=True)); P = model.panel; S = bank.S
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            Gm = [torch.cat([P.row(i, bank.R[i][g:g+65536], bank.kind[g:g+65536]) for g in range(0, S, 65536)]).half() for i in range(K)]
        bank.R = None
        for x in bank.b: x.R = None
        torch.cuda.empty_cache(); places = bank.places(cctx, cctx >= 0); n = len(places); rows = np.zeros((n, KEEP), dtype=np.int64); land = np.zeros((n, KEEP, K), dtype=np.float16); stand = np.zeros((n, KEEP), dtype=np.float32); t = time.perf_counter()
        with torch.no_grad():
            for g in range(0, n, QB):
                r = places[g:g+QB]; B = len(r); m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device); sc = torch.empty(B, S, device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16): pts = [P.ctx(i, xs[i]).half() for i in range(K)]
                for q in range(0, S, RC):
                    L = torch.stack([(pts[i].reshape(B*C, D)@Gm[i][q:q+RC].T).view(B, C, -1).masked_fill(~mask[:, :, None], -2.).amax(1) for i in range(K)], -1)
                    with torch.autocast('cuda', dtype=torch.bfloat16): sc[:, q:q+RC] = model.standing(L).float()
                v, ro = torch.topk(sc, KEEP, dim=1); L = torch.stack([torch.einsum('bcd,bkd->bck', pts[i], Gm[i][ro]).masked_fill(~mask[:, :, None], -2.).amax(1) for i in range(K)], -1)
                rows[g:g+B] = ro.cpu().numpy(); land[g:g+B] = L.cpu().numpy(); stand[g:g+B] = v.cpu().numpy()
        print(json.dumps(dict(swept='development', events=n, seconds=round(time.perf_counter()-t))), flush=True); item_auth = bank.auth[torch.from_numpy(rows).to(device)].cpu().numpy(); del Gm; torch.cuda.empty_cache()
        np.savez(a.output/'landings.npz', event=events, rows=rows.astype(np.int32), landings=land, standing=stand); T, lp_all, case, fold = anchor(a, ev, events); Lf = land.astype(np.float32); mu, sd = Lf.mean((0, 1)), Lf.std((0, 1))+1e-6
        b = Bound((Lf-mu)/sd, item_auth, T, lp_all, case, fold, {nm: [i] for i, nm in enumerate(bank.names)}, device); rec = measure(b, list(bank.names), {nm: Lf[:, 0, i] for i, nm in enumerate(bank.names)})
        b.add('joint-standing', torch.from_numpy((stand-stand.mean())/(stand.std()+1e-6)).to(device)[:, :, None]); rec['trained_joint_standing_bits'] = b.interval(b.fit(['joint-standing'])-b.base)
    finally:
        release_lease()
    rep = dict(schema=SCHEMA, stage='measure-lenses', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, embed=list(a.embed_pin), train=a.train_pin, units=bank.names, development_events=int(n), rows_per_event=KEEP,
               readout=dict(hidden=HRM, steps=STEPS, lr=LRM, seed=SEEDM), landings=file_sha(a.output/'landings.npz'), measure=rec, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    pin = write_committed(a.output/'report.json', rep); print(json.dumps(dict(complete=True, report=pin, whole=rec['whole_bits'], admitted=rec['admitted'], gate_usable=rec['gate_usable'], certified=rec['certified_panel_bits'])), flush=True)


def stage_senses(a):
    from audit.address_model import pinned
    from audit.address_whole import FEATS, answers, load, readings, stats, typed
    from audit.citation_scored import groups
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); S = load(a.sense, a.sense_pin, a, 'MEASURE_SENSE'); names = list(S); ev = pinned(a.events, a.events_pin, 'MEASURE_EVENTS_PIN'); z = np.load(a.events/'events.npz'); dev = groups(z)['development_new']; events = np.intersect1d(dev, S[names[0]][0]['event'])
    nh = min(len(f['hold_auth']) for fs in S.values() for f in fs if len(f['hold_auth'])); gpu_ready(a.output); take_lease('30', 'address-measure-senses')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); _, hx = readings([answers(S[n], n=nh) for n in names], device); sc = stats(hx); del hx; lists = [answers(S[n], events) for n in names]; cand, cx = readings(lists, device)
        T, lp_all, case, fold = anchor(a, ev, events); b = Bound(typed(cx, sc), cand[:, :, None], T, lp_all, case, fold, {n: list(range(s*FEATS, (s+1)*FEATS)) for s, n in enumerate(names)}, device)
        rec = measure(b, names, {n: l[2][:, 0] for n, l in zip(names, lists)})
    finally:
        release_lease()
    rep = dict(schema=SCHEMA, stage='measure-senses', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, units=names, sense_reports=list(a.sense_pin), development_events=int(len(events)), candidates_most=int(cand.shape[1]),
               readout=dict(hidden=HRM, steps=STEPS, lr=LRM, seed=SEEDM), measure=rec, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    pin = write_committed(a.output/'report.json', rep); print(json.dumps(dict(complete=True, report=pin, whole=rec['whole_bits'], admitted=rec['admitted'], gate_usable=rec['gate_usable'], certified=rec['certified_panel_bits'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('lenses', 'senses'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--embed', type=Path, action='append'); p.add_argument('--embed-pin', action='append')
    p.add_argument('--train', type=Path); p.add_argument('--train-pin'); p.add_argument('--sense', type=Path, action='append'); p.add_argument('--sense-pin', action='append'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'MEASURE_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(lenses=stage_lenses, senses=stage_senses)[a.stage](a)


if __name__ == '__main__':
    main()
