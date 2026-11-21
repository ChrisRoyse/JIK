"""Answering side of the address model (audit/address_model.py holds the design, the store and the instruments).

Each sense ranks the store alone; this file holds the engine, rank fusion, the bits estimator for admission and
sufficiency, the absolute cutoffs, the kernel gate, the typed verdict, the guard, the surface and the write test.
Nothing here is trained.

--trail adds one more reading per dense sense, "<sense>@trail": the same frozen instrument ranks only the rows that memory
associates with the document's trail (rows of the stored documents that cite an authority of this document's last TRAILN
citing sentences; own document removed). The walk is attested containment, not a parameter and not a count used as a score:
the instrument still measures every row it ranks. Whether such a reading is a separate sense is decided by D1/D2 as for any other.

--extra (repeatable) adds senses answered beforehand for the same events by their own frozen instruments: the continuation
sense (audit/address_continue.py) and any sense written in the same file layout. The fusion roster is chosen as before among
every sense but the continuation sense. The continuation sense then joins in one of four ways, the one with the best
first-answer recall on development fold 0: not at all; as one more list in the fusion; leading when its first answer is above
its own absolute cutoff; leading whenever it answers. When it leads, its first answer is put first and the fused list follows.
The kernel is a set of rows, so the kernel gate compares the row senses' fused answer only.
"""
import json
import math
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from text.constellation_corpus import file_sha, need
from audit.address_model import (A, ALPHA, BOOT, C, CALIB, CEIL, D, EXTRA, FAR, FLOOR, GUARD_SAMPLE, HOLD, KEEP, KERNEL_GATE, KERNEL_TEST, LU, LW, MIN_SENSES, NU, REFINE, RENDER, RRF, SCHEMA, SEED,
                                 SHORT, TOP, TOUCH, WA, WRITE_SAMPLE, Memory, Senses, code, load_store, pinned, pool_paths, train_events)


TRAILN = 4


class Trail:
    """Memory walk over attested containment: authority -> rows that cite it -> their documents -> those documents' rows."""
    def __init__(self, st, total):
        n = np.diff(st['auth_off']); self.total = total; self.pairs = [(np.repeat(np.arange(len(n)), n), st['auth_ids'])]; self.nd = len(st['docs'])
        self.dr = [(np.repeat(np.arange(self.nd), np.diff(st['doc_off'])), st['doc_rows'])]; self.build()

    def build(self):
        r = np.concatenate([p[0] for p in self.pairs]); a = np.concatenate([p[1] for p in self.pairs]); o = np.argsort(a, kind='stable'); self.a_rows = r[o]; self.a_off = np.searchsorted(a[o], np.arange(self.total+1))
        d = np.concatenate([p[0] for p in self.dr]); r = np.concatenate([p[1] for p in self.dr]); o = np.argsort(d, kind='stable'); self.d_rows = r[o]; self.d_off = np.searchsorted(d[o], np.arange(self.nd+1))
        o = np.argsort(r, kind='stable'); self.r_docs = d[o]; self.r_off = np.searchsorted(r[o], np.arange(int(r.max())+2))

    def write(self, first_row, auth, doc_key):
        """Rows first_row.. were written with these authorities; doc_key groups them into their documents."""
        rows = first_row+np.arange(len(auth)); m = auth >= 0; self.pairs.append((np.repeat(rows, m.sum(1)), auth[m])); d = self.nd+np.unique(doc_key, return_inverse=True)[1]; self.dr.append((d, rows)); self.nd = int(d.max())+1; self.build()

    def rows(self, auths, own=-1):
        auths = [int(x) for x in dict.fromkeys(auths) if 0 <= x < self.total]
        if not auths: return np.zeros(0, dtype=np.int64)
        r = np.concatenate([self.a_rows[self.a_off[x]:self.a_off[x+1]] for x in auths]); r = np.unique(r[r < len(self.r_off)-1])
        if not len(r): return np.zeros(0, dtype=np.int64)
        d = np.unique(np.concatenate([self.r_docs[self.r_off[x]:self.r_off[x+1]] for x in r])); d = d[d != own]
        return np.unique(np.concatenate([self.d_rows[self.d_off[x]:self.d_off[x+1]] for x in d])) if len(d) else np.zeros(0, dtype=np.int64)

    def batch(self, lists, owns, device):
        got = [self.rows(l, o) for l, o in zip(lists, owns)]; b = np.concatenate([np.full(len(g), j, dtype=np.int64) for j, g in enumerate(got)])
        return torch.from_numpy(b).to(device), torch.from_numpy(np.concatenate(got)).to(device)


class Engine:
    """Each sense ranks the store alone; an authority's standing in a sense is the mass of its rows among that sense's KEEP nearest."""
    def __init__(self, model, mem):
        self.m, self.mem, self.device, self.K = model, mem, mem.device, model.K; self.taus = [float(t) for t in model.taus()]; self.VT = mem.total+1
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            parts = [model.row_points(mem.x(torch.arange(g, min(g+65536, mem.S), device=self.device)), mem.kind[g:g+65536], mem.lex[g:g+65536]) for g in range(0, mem.S, 65536)]
        self.G = [torch.cat([p[s] for p in parts]).half() for s in range(self.K+1)]; self.auth = mem.auth; self.uni = mem.uni; self.S = mem.S

    def extend(self, x, lex, uni, auth):
        """Write rows (kind 0) with every instrument frozen. x (n, K, 768) float, lex (n, LW), uni (n, LU), auth (n, WA)."""
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            for g in range(0, len(x), 32768):
                xs = torch.from_numpy(np.asarray(x[g:g+32768], dtype=np.float32)).to(self.device); pts = self.m.row_points(xs, torch.zeros(len(xs), dtype=torch.long, device=self.device), torch.from_numpy(lex[g:g+32768]).to(self.device))
                self.G = [torch.cat([G, p.half()]) for G, p in zip(self.G, pts)]
        self.auth = torch.cat([self.auth, torch.from_numpy(auth).to(self.device)]); self.uni = torch.cat([self.uni, torch.from_numpy(uni.astype(np.int32)).to(self.device)]); self.S = len(self.auth)

    def aggregate(self, vals, rows, tau):
        B, M = vals.shape; dev = self.device; ids = self.auth[rows.clamp(min=0)]; ok = (ids >= 0) & (vals > -1.5)[:, :, None]
        auth = torch.full((B, A), -1, dtype=torch.long, device=dev); lmass = torch.full((B, A), -1e9, device=dev); best = torch.full((B, A), -2., device=dev); brow = torch.full((B, A), -1, dtype=torch.long, device=dev)
        if not bool(ok.any()): return auth, lmass, best, brow
        b = torch.arange(B, device=dev)[:, None, None].expand_as(ids)[ok]; pos = torch.arange(B*M, device=dev).view(B, M, 1).expand_as(ids)[ok]; key = b*self.VT+ids[ok]
        uniq, inv = torch.unique(key, return_inverse=True); v = vals.flatten()[pos]; mass = torch.zeros(len(uniq), dtype=torch.float64, device=dev).index_add_(0, inv, (v.double()/tau).exp())
        first = torch.full((len(uniq),), B*M, dtype=torch.long, device=dev).scatter_reduce_(0, inv, pos, 'amin'); lm = mass.log().float(); ub = uniq//self.VT
        o = torch.argsort(lm, descending=True); o = o[torch.argsort(ub[o], stable=True)]; bs = ub[o]; start = torch.searchsorted(bs, torch.arange(B, device=dev)); rank = torch.arange(len(o), device=dev)-start[bs]; k = rank < A
        bi, ri, oo = bs[k], rank[k], o[k]; auth[bi, ri] = uniq[oo] % self.VT; lmass[bi, ri] = lm[oo]; best[bi, ri] = vals.flatten()[first[oo]].float(); brow[bi, ri] = rows.flatten()[first[oo]]
        return auth, lmass, best, brow

    @torch.no_grad()
    def answer(self, x, mask, lex, uni, own=None, alive=None, trail=None):
        """-> auth, lmass, best, brow (K+2, B, A) and the dense senses' TOUCH nearest rows (K+1, B, TOUCH)."""
        B = len(x); out = [[], [], [], []]; touch = []; tout = []; ttouch = []
        with torch.autocast('cuda', dtype=torch.bfloat16): pts = self.m.ctx_points(x, lex)
        for s in range(self.K+1):
            sc = (pts[s].reshape(B*C, D).half()@self.G[s].T).view(B, C, -1).masked_fill(~mask[:, :, None], -2.).amax(1)
            if alive is not None: sc = sc.masked_fill(~alive[None], -2.)
            if own is not None: sc[own[0], own[1]] = -2.
            vals, rows = torch.topk(sc.float(), KEEP, dim=1); touch.append(rows[:, :TOUCH])
            for o_, v_ in zip(out, self.aggregate(vals, rows, self.taus[s])): o_.append(v_)
            if trail is not None:  # the same instrument over the rows the document's trail leads to
                ts = torch.full_like(sc, -2.); ts[trail[0], trail[1]] = sc[trail[0], trail[1]]; v2, r2 = torch.topk(ts.float(), KEEP, dim=1)
                tout.append(self.aggregate(v2, r2, self.taus[s])); ttouch.append(torch.where(v2[:, :TOUCH] > -1.5, r2[:, :TOUCH], rows[:, :TOUCH]))
        short = torch.cat([b_[:, :SHORT] for b_ in out[3]], 1); short, _ = torch.sort(short, dim=1); short[:, 1:][short[:, 1:] == short[:, :-1]] = -1
        with torch.autocast('cuda', dtype=torch.bfloat16): sv = torch.cat([self.m.interaction(uni[g:g+16], self.uni[short[g:g+16].clamp(min=0)]) for g in range(0, B, 16)]).float()
        sv = sv.masked_fill(short < 0, -2.); sv, o = torch.sort(sv, dim=1, descending=True); short = torch.gather(short, 1, o)
        for o_, v_ in zip(out, self.aggregate(sv, short, self.taus[self.K+1])): o_.append(v_)
        for t_ in tout:
            for o_, v_ in zip(out, t_): o_.append(v_)
        touch += ttouch
        return [torch.stack(o_).cpu().numpy() for o_ in out], torch.stack(touch).cpu().numpy()

    def sweep(self, provider, n, tag, alive=None, size=48):
        acc = [[], [], [], []]; touch = []; t = time.perf_counter()
        for g in range(0, n, size):
            x, mask, lex, uni, own, trail = provider(slice(g, min(g+size, n))); res, tc = self.answer(x, mask, lex, uni, own, alive, trail)
            for a_, r_ in zip(acc, res): a_.append(r_)
            touch.append(tc)
        print(json.dumps(dict(swept=tag, events=n, seconds=round(time.perf_counter()-t))), flush=True)
        return dict(auth=np.concatenate(acc[0], 1).astype(np.int32), lmass=np.concatenate(acc[1], 1), best=np.concatenate(acc[2], 1), brow=np.concatenate(acc[3], 1).astype(np.int32), touch=np.concatenate(touch, 1).astype(np.int32))


def fuse(auth, roster):
    """Reciprocal-rank fusion of the roster's separate rankings -> top (E, TOP), first score, margin to the second."""
    E = auth.shape[1]; top = np.full((E, TOP), -1, dtype=np.int32); first = np.zeros(E, dtype=np.float32); margin = np.zeros(E, dtype=np.float32); lists = [auth[s].tolist() for s in roster]
    for e in range(E):
        d = {}
        for l in lists:
            for r, x in enumerate(l[e]):
                if x < 0: break
                d[x] = d.get(x, 0.)+1./(RRF+r+1)
        if not d: continue
        rk = sorted(d.items(), key=lambda t: (-t[1], t[0]))[:TOP]; top[e, :len(rk)] = [x for x, _ in rk]; first[e] = rk[0][1]; margin[e] = rk[0][1]-(rk[1][1] if len(rk) > 1 else 0.)
    return top, first, margin


def hits(top, T):
    h = (top[:, :, None] == T[:, None, :]).any(2) & (top >= 0); return h[:, 0], h.any(1)


def nmi(u, v):
    n = len(u); bins = int(min(32, max(4, round(math.sqrt(n)))))

    def cut(x):
        lo, hi = float(x.min()), float(x.max()); return np.zeros(n, dtype=np.int64) if hi <= lo else np.minimum(((x-lo)/(hi-lo)*bins).astype(np.int64), bins-1)

    def ent(c):
        p = c[c > 0]/n; return float(-(p*np.log2(p)).sum())
    a, b = cut(u), cut(v); ha, hb, hab = ent(np.bincount(a, minlength=bins)), ent(np.bincount(b, minlength=bins)), ent(np.bincount(a*bins+b, minlength=bins*bins))
    return 0. if ha <= 0 or hb <= 0 else max(ha+hb-hab, 0.)/math.sqrt(ha*hb)


class Bits:
    """Held-out log-loss bound over all outcomes (Bits of Grounded Information, eq. 36 with the TRAIN frequency prior as the base term)."""
    def __init__(self, res, T, lp_all, case, fold, names, device):
        E = T.shape[0]; S = len(names); self.names = list(names); self.device = device; uni_lists = []; UM = 0
        for e in range(E):
            u = dict.fromkeys(int(x) for s in range(S) for x in res['auth'][s, e] if x >= 0); u.update(dict.fromkeys(int(x) for x in T[e] if x >= 0)); uni_lists.append(list(u)); UM = max(UM, len(u))
        Z = np.zeros((E, UM, S), dtype=np.float32); LP = np.zeros((E, UM), dtype=np.float32); TG = np.zeros((E, UM), dtype=bool); VA = np.zeros((E, UM), dtype=bool); floor = np.zeros((E, S), dtype=np.float32)
        for e in range(E):
            u = uni_lists[e]; at = {x: i for i, x in enumerate(u)}; n = len(u); VA[e, :n] = True; LP[e, :n] = lp_all[u]; TG[e, [at[int(x)] for x in T[e] if x >= 0]] = True
            for s in range(S):
                au = res['auth'][s, e]; ok = au >= 0
                if not ok.any(): continue
                lm = res['lmass'][s, e][ok]; z = (lm-lm.mean())/(lm.std()+1e-6); floor[e, s] = z.min()-1.; Z[e, :n, s] = floor[e, s]; Z[e, [at[int(x)] for x in au[ok]], s] = z
        g = lambda v: torch.from_numpy(v).to(device); self.Z, self.LP, self.TG, self.VA, self.floor = g(Z), g(LP), g(TG), g(VA), g(floor); self.lp_all = g(lp_all.astype(np.float32)); self.case, self.fold = case, fold; self.E = E
        rng = torch.Generator(device='cpu').manual_seed(SEED); noise = torch.randn(E, UM, 3, generator=rng).to(device); self.extra = {}
        self.extra['noise'] = (noise[:, :, 0]*self.VA, torch.zeros(E, device=device)); self.extra['planted-2'] = ((noise[:, :, 1]+2.*self.TG)*self.VA, torch.zeros(E, device=device)); self.extra['planted-0.5'] = ((noise[:, :, 2]+.5*self.TG)*self.VA, torch.zeros(E, device=device))
        ids = np.unique(case, return_inverse=True)[1]; self.inv = ids; self.n = np.bincount(ids).astype(np.float64); self.draws = np.random.default_rng(SEED+7).integers(0, len(self.n), size=(BOOT, len(self.n)))

    def column(self, name):
        if name in self.extra: return self.extra[name]
        if name.startswith('copy:'): z, f = self.column(name[5:]); return z, f
        if name.startswith('double:'): z, f = self.column(name[7:]); return 2*z, 2*f
        s = self.names.index(name); return self.Z[:, :, s], self.floor[:, s]

    def logp(self, cols, w, w0, idx):
        sc = w0*self.LP[idx]; fl = torch.zeros(len(idx), device=self.device)
        for j, c in enumerate(cols): z, f = self.column(c); sc = sc+w[j]*z[idx]; fl = fl+w[j]*f[idx]
        va = self.VA[idx]; listed = torch.logsumexp(sc.masked_fill(~va, -math.inf), 1); allp = torch.logsumexp(w0*self.lp_all, 0); seen = torch.logsumexp((w0*self.LP[idx]).masked_fill(~va, -math.inf), 1)
        rest = fl+allp+torch.log1p(-(seen-allp).exp().clamp(max=1-1e-7)); return torch.logsumexp(sc.masked_fill(~(va & self.TG[idx]), -math.inf), 1)-torch.logaddexp(listed, rest)

    def fit(self, cols, fit_fold):
        """Weights fitted on one fold; per-event log2 p(target set) for every event."""
        if not cols:
            with torch.no_grad(): return (self.logp([], None, torch.ones((), device=self.device), torch.arange(self.E, device=self.device))/math.log(2)).cpu().numpy()
        idx = torch.from_numpy(np.flatnonzero(self.fold == fit_fold)).to(self.device); w = torch.ones(len(cols), device=self.device, requires_grad=True); w0 = torch.ones((), device=self.device, requires_grad=True); opt = torch.optim.Adam([w, w0], lr=.05)
        for _ in range(300): opt.zero_grad(); (-self.logp(cols, w, w0, idx).mean()).backward(); opt.step()
        with torch.no_grad(): return (self.logp(cols, w, w0, torch.arange(self.E, device=self.device))/math.log(2)).cpu().numpy()

    def interval(self, v, fold):
        m = self.fold == fold; s = np.bincount(self.inv[m], v[m], minlength=len(self.n)); c = np.bincount(self.inv[m], minlength=len(self.n)).astype(np.float64); boot = s[self.draws].sum(1)/np.maximum(c[self.draws].sum(1), 1)
        return dict(value=float(s.sum()/c.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def admission(bits, scalar):
    """Greedy order on fold 0, certification on fold 1, controls, D1; -> admitted names and the record."""
    names = bits.names; base = bits.fit([], 0); H = bits.interval(-base, 1); solo = {n: bits.fit([n], 0) for n in names}; design = {n: float((solo[n]-base)[bits.fold == 0].mean()) for n in names}
    first = max(names, key=lambda n: design[n]); p1 = solo[first]; controls = {}
    for c in (f'copy:{first}', f'double:{first}', 'noise', 'planted-2', 'planted-0.5'): controls[c] = bits.interval(bits.fit([first, c], 0)-p1, 1)
    usable = all(controls[c]['ci'][0] < FLOOR for c in (f'copy:{first}', f'double:{first}', 'noise')) and all(controls[c]['ci'][0] >= FLOOR for c in ('planted-2', 'planted-0.5'))

    def verdict(iv): return 'ADMITTED' if usable and iv['ci'][0] >= FLOOR else 'NOT_ADMITTED' if usable and iv['ci'][1] < FLOOR else 'UNDERPOWERED'
    panel, cur, steps, left, stopped = [], base, [], list(names), False
    while left:
        cand = {}
        for n in left:
            red = max([nmi(scalar[n], scalar[m]) for m in panel], default=0.)
            if red > CEIL: steps.append(dict(sense=n, verdict='REDUNDANT', redundancy=red)); continue
            lp = bits.fit(panel+[n], 0); cand[n] = (float((lp-cur)[bits.fold == 0].mean()), lp, red)
        left = [n for n in left if n in cand]
        if not left: break
        n = max(left, key=lambda k: cand[k][0]); iv = bits.interval(cand[n][1]-cur, 1); v = verdict(iv) if not stopped else 'NOT_CERTIFIED_AFTER_STOP'
        steps.append(dict(sense=n, design_gain=cand[n][0], conditional_bits=iv, redundancy=cand[n][2], verdict=v)); left.remove(n)
        if v == 'ADMITTED': panel.append(n); cur = cand[n][1]
        else: stopped = True
    certified = float(sum(s['conditional_bits']['ci'][0] for s in steps if s['verdict'] == 'ADMITTED')); allp = bits.fit(names, 0)
    return panel, dict(entropy_bits=H, standalone_bits={n: bits.interval(solo[n]-base, 1) for n in names}, first=first, controls=controls, gate_usable=bool(usable), order=steps, admitted=panel,
                       certified_panel_bits=certified, all_senses_bits=bits.interval(allp-base, 1), sufficient=bool(certified >= H['value']), deficit_bits=max(H['value']-certified, 0.),
                       redundancy={f'{x}|{y}': nmi(scalar[x], scalar[y]) for i, x in enumerate(names) for y in names[i+1:]})


def cutoff(bad):
    """Smallest cutoff whose false-accept rate on known-bad scores is <= FAR with an exact one-sided binomial test at ALPHA (accept iff score > cutoff)."""
    from scipy.stats import binom
    b = np.sort(bad)[::-1]; n = len(b); k = np.arange(n); ok = (k/n <= FAR) & (binom.cdf(k, n, FAR) <= ALPHA); j = int(np.flatnonzero(ok).max()) if ok.any() else 0
    return float(b[j]), dict(known_bad=int(n), accepted_bad=j, far=j/max(n, 1))


def stage_run(a):
    from audit.checkable_cohort import Texts, citations
    from audit.citation_events import REUSE
    from audit.citation_query import readings
    from audit.citation_scored import groups
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.legal_complete_answer_plan import SIDES
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'ADDRESS_EVENTS_PIN'); sr, st = load_store(a, a.events_pin); tr = pinned(a.train, a.train_pin, 'ADDRESS_TRAIN_PIN')
    need(tr['stage'] == 'train' and tr['store'] == a.store_pin and all(file_sha(a.train/n) == s for n, s in tr['files'].items()) and (a.limit or not tr['smoke']), 'ADDRESS_TRAIN_FILES')
    pool, vdir, ix = pool_paths(a.pool); roster = tuple(pool['roster']); K = len(roster); names = list(roster)+list(EXTRA)+([f'{n}@trail' for n in list(roster)+['words']] if a.trail else []); exts = {}
    for d_, pin_ in zip(a.extra or [], a.extra_pin or []):  # senses answered beforehand by their own frozen instruments; files of one sense are read in the order given
        xr = pinned(d_, pin_, 'ADDRESS_EXTRA_PIN'); fn = xr.get('answers_file', 'continuation.npz')
        need(xr['stage'] in ('continuation', 'sense') and xr['store'] == a.store_pin and xr['events'] == a.events_pin and (a.limit or not xr['smoke']) and file_sha(Path(d_)/fn) == xr['file'], 'ADDRESS_EXTRA_FILES'); exts.setdefault(xr.get('sense', 'continuation'), []).append(np.load(Path(d_)/fn))
    names += list(exts); NX = len(exts); LD = names.index('continuation') if 'continuation' in exts and not a.roster else None; need(all(n in names for n in a.roster or []), 'ADDRESS_ROSTER_NAME')  # --roster: only these senses may answer, and none leads
    NS = len(names); corpus, *_ = prepare(ROOT); need(tuple(corpus.cache.roster) == roster and tuple(tr['roster']) == roster, 'ADDRESS_ROSTER')
    pool_uids = np.load(vdir/'uids.npy'); P = len(pool_uids); V = ev['data']['train_universe']; total = V+ev['data']['cohort_only_citations']
    pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(P)
    z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); pc = np.load(a.events/'pool-citing.npz'); G = groups(z, a.fresh); toff, tids = z['target_offsets'], z['targets']
    tmax = int(np.diff(toff).max()); Tall = np.full((len(z['case']), tmax), -2, dtype=np.int64)
    for j in range(tmax):
        m = np.diff(toff) > j; Tall[m, j] = tids[toff[:-1][m]+j]
    freq = np.zeros(total); freq[:V] = pc['train_occurrences']; lp_all = np.log((freq+1.)/(freq.sum()+total)); held = np.zeros(total, dtype=bool); held[st['auth_ids']] = True
    q8 = [np.load(ix/f'q8-{i}.npy', mmap_mode='r') for i in range(K)]; scale = [np.load(ix/f'scale-{i}.npy') for i in range(K)]; lex_pool = np.load(a.store/'lex-pool.npy', mmap_mode='r'); uni_pool = np.load(a.store/'uni-pool.npy', mmap_mode='r')
    cu = np.load(a.store/'cohort-uids.npy'); lex_co = np.load(a.store/'lex-cohort.npy'); uni_co = np.load(a.store/'uni-cohort.npy')
    order = np.random.default_rng(ORDER_SEED).permutation(np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))); hold_docs = order[-HOLD:]; hctx, htgt, hdp = train_events(corpus, st, pool_of, hold_docs)
    hp = np.random.default_rng(SEED+1).permutation(len(htgt)); n_cal = min(CALIB, len(hp)//2) if not a.limit else a.limit; cal = hp[:n_cal]; ref = hp[n_cal:n_cal+(REFINE[-1] if not a.limit else a.limit)]
    off, ids = st['auth_off'], st['auth_ids']; doff, drows = st['doc_off'], st['doc_rows']
    walk = Trail(st, total) if a.trail else None; run0 = np.maximum.accumulate(np.where(np.r_[True, hdp[1:] != hdp[:-1]], np.arange(len(hdp)), 0))  # first held-out event of each document's run
    zo = np.lexsort((z['index'], z['case'])); zpos = np.empty(len(zo), dtype=np.int64); zpos[zo] = np.arange(len(zo)); zc = z['case'][zo]

    def hold_trail(e):  # authorities of the document's last TRAILN earlier citing rows
        return [int(x) for r in htgt[max(run0[e], e-TRAILN):e] for x in ids[off[r]:off[r+1]]]

    def cohort_trail(e):
        p = int(zpos[e]); return [int(x) for q in range(max(p-TRAILN, 0), p) if zc[q] == zc[p] for x in tids[toff[zo[q]]:toff[zo[q]+1]]]

    def plus(res, idx, hold=False):
        """Append every extra sense's answers for these events (held-out TRAIN events by position, cohort events by id)."""
        for files in exts.values():
            f0_ = files[0]; shape = (len(idx),)+f0_['auth'].shape[1:]; au = np.full(shape, -1, dtype=np.int32); lm = np.full(shape, -1e9, dtype=np.float32); be = np.full(shape, -2., dtype=np.float32); got = np.zeros(len(idx), dtype=bool)
            if hold: hf = next(f for f in files if 'hold_auth' in f.files and len(f['hold_auth'])); au, lm, be = hf['hold_auth'][idx], hf['hold_lmass'][idx], hf['hold_best'][idx]; got[:] = True
            for f in ([] if hold else files):
                ev_ = f['event']
                if not len(ev_): continue
                w = np.minimum(np.searchsorted(ev_, idx), len(ev_)-1); m = (ev_[w] == idx) & ~got; au[m] = f['auth'][w[m]]; lm[m] = f['lmass'][w[m]]; be[m] = f['best'][w[m]]; got |= m
            need(bool(got.all()), 'ADDRESS_EXTRA_EVENTS'); add = dict(auth=au, lmass=lm, best=be, brow=np.full_like(au, -1))
            for k, v in add.items(): res[k] = np.concatenate([res[k], v[None].astype(res[k].dtype)])
        return res

    def led_of(res, lead):
        return (res['auth'][lead[0]][:, 0] >= 0) & ((res['best'][lead[0]][:, 0] > cut[lead[0]]) | (not lead[1]))

    def pick(res, ro, lead):
        """Fused list of the roster; a leading sense above its cutoff puts its first answer first."""
        top, first, margin = fuse(res['auth'], ro)
        if lead is not None:
            a1 = res['auth'][lead[0]][:, 0]
            for e in np.flatnonzero(led_of(res, lead)):
                rest = [x for x in top[e] if x != a1[e] and x >= 0][:TOP-1]; top[e] = -1; top[e, 0] = a1[e]; top[e, 1:1+len(rest)] = rest
        return top, first, margin

    def hold_T(idx):
        T = np.full((len(idx), WA), -2, dtype=np.int64)
        for j, e in enumerate(idx): au = ids[off[htgt[e]]:off[htgt[e]+1]][:WA]; T[j, :len(au)] = au
        return T

    def cohort_ctx(events):
        po, ro = cases['prefix_offsets'], cases['reference_offsets']; ctx = np.full((len(events), C), -1, dtype=np.int64)
        for i, e in enumerate(events):
            c = int(z['case'][e]); s = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]])[-C:]; ctx[i, C-len(s):] = s
        return ctx
    dev = G['development_new']; qn = G['query_new']; qr = G['query_repeat']
    if a.limit: dev = dev[:a.limit]; qn = qn[:0]; qr = qr[:0]
    wrng = np.random.default_rng(SEED+3); wsel = np.sort(wrng.choice(len(qn), min(WRITE_SAMPLE, len(qn)), replace=False)) if len(qn) else np.zeros(0, dtype=np.int64)
    dev_all = np.flatnonzero(z['side'][z['case']] == 1)
    if a.limit: dev_all = dev_all[:a.limit]
    ctxs = {n: cohort_ctx(e) for n, e in (('dev', dev), ('qn', qn), ('qr', qr))}; t = time.perf_counter()
    uq, table = readings(corpus.reader, roster, np.concatenate([c[c >= 0] for c in ctxs.values()]+[z['uid'][dev_all]])); read_seconds = time.perf_counter()-t
    print(json.dumps(dict(cohort_sentences_read=len(uq), seconds=round(read_seconds))), flush=True)
    gpu_ready(a.output); take_lease('30', 'address-run')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEED); mem = Memory(st, q8, scale, lex_pool, uni_pool, total, device); model = Senses(K).to(device).eval()
        model.load_state_dict(torch.load(a.train/f'epoch-{tr["epochs"]}.pt', map_location='cpu', weights_only=True)); eng = Engine(model, mem); S0 = mem.S; taus = eng.taus

        def prov_hold(idx):
            def get(sl):
                e = idx[sl]; r = hctx[e]; m = r >= 0; flat = np.where(m, r, 0).ravel(); u2, inv = np.unique(flat, return_inverse=True); B = len(e)
                x = torch.from_numpy(np.stack([np.asarray(q8[i][u2], dtype=np.float32)*scale[i][u2, None] for i in range(K)], 1)[inv]).to(device).view(B, C, K, 768)
                uni = np.asarray(uni_pool[u2])[inv].astype(np.int32).reshape(B, C, LU); uni[~m] = NU; lex = torch.from_numpy(np.asarray(lex_pool[u2])[inv]).to(device).view(B, C, LW)
                ob = np.concatenate([np.full(doff[d+1]-doff[d], j) for j, d in enumerate(hdp[e])]); orow = np.concatenate([drows[doff[d]:doff[d+1]] for d in hdp[e]])
                return x, torch.from_numpy(m).to(device), lex, torch.from_numpy(uni.reshape(B, C*LU)).to(device), (torch.from_numpy(ob).to(device), torch.from_numpy(orow).to(device)), walk.batch([hold_trail(x_) for x_ in e], hdp[e], device) if walk else None
            return get

        def prov_cohort(ctx, evs):
            def get(sl):
                r = ctx[sl]; m = r >= 0; flat = np.where(m, r, r[:, -1:]).ravel(); B = len(r); x = torch.from_numpy(table[np.searchsorted(uq, flat)].astype(np.float32)).to(device).view(B, C, K, 768)
                w = np.searchsorted(cu, flat); uni = uni_co[w].astype(np.int32).reshape(B, C, LU); uni[~m] = NU
                return x, torch.from_numpy(m).to(device), torch.from_numpy(lex_co[w]).to(device).view(B, C, LW), torch.from_numpy(uni.reshape(B, C*LU)).to(device), None, walk.batch([cohort_trail(x_) for x_ in evs[sl]], [-1]*B, device) if walk else None
            return get
        # ---- held-out TRAIN: absolute cutoffs per sense, and the rows a kernel must hold
        rc = plus(eng.sweep(prov_hold(cal), len(cal), 'held-out-calibration'), cal, True); Tc = hold_T(cal); cut, cut_info, hold_r1 = [], {}, {}
        leak = sum(int(np.isin(rc['brow'][:, j, 0], drows[doff[hdp[e]]:doff[hdp[e]+1]]).sum()) for j, e in enumerate(cal[:500])); need(leak == 0, f'ADDRESS_OWN_ROWS_RETURNED_{leak}')
        for s, n in enumerate(names):
            r1 = (rc['auth'][s, :, :1] == Tc).any(1) & (rc['auth'][s, :, 0] >= 0); bad = rc['best'][s, :, 0][(rc['auth'][s, :, 0] >= 0) & ~r1]; c_, info = cutoff(bad) if len(bad) >= 50 else (2., dict(known_bad=int(len(bad)), refused='fewer than 50 known-bad scores'))
            cut.append(c_); info.update(cutoff=c_, held_out_recall_at_1=float(r1.mean()), accepted_good=int((r1 & (rc['best'][s, :, 0] > c_)).sum())); cut_info[n] = info; hold_r1[n] = float(r1.mean())
        cut = np.array(cut, dtype=np.float32); print(json.dumps(dict(cutoffs=cut_info)), flush=True)
        rr = eng.sweep(prov_hold(ref), len(ref), 'held-out-refinement')
        # ---- development: roster, admission and sufficiency, kernel gate
        rd = plus(eng.sweep(prov_cohort(ctxs['dev'], dev), len(dev), 'development'), dev); Td = Tall[dev]; fold = z['fold'][z['case'][dev]]; case_d = z['case'][dev]; f0, f1 = fold == 0, fold == 1
        single = {n: dict(recall_at_1=float(hits(rd['auth'][s, :, :TOP], Td)[0][f1].mean()), recall_at_10=float(hits(rd['auth'][s, :, :TOP], Td)[1][f1].mean())) for s, n in enumerate(names)}
        r1_of = lambda ro: float(hits(fuse(rd['auth'][:, f0], ro)[0], Td[f0])[0].mean())
        NR = NS-NX; FS = [s for s in range(NS) if s != LD and (not a.roster or names[s] in a.roster)]; ros = [max(FS, key=lambda s: float(hits(rd['auth'][s, f0][:, :TOP], Td[f0])[0].mean()))]; cur = r1_of(ros); trail = [dict(roster=[names[s] for s in ros], recall_at_1=cur)]
        while len(ros) < len(FS):
            cand = {s: r1_of(ros+[s]) for s in FS if s not in ros}; s = max(cand, key=cand.get)
            if cand[s] <= cur: break
            ros.append(s); cur = cand[s]; trail.append(dict(roster=[names[x] for x in ros], recall_at_1=cur))
        lead = None; topd, fd, md = fuse(rd['auth'], ros); plain = float(hits(topd, Td)[0][f0].mean())
        if LD is not None:
            ways = {'absent': (ros, None), 'fused': (ros+[LD], None), 'leads above cutoff': (ros, (LD, True)), 'leads when it answers': (ros, (LD, False))}
            got = {k: float(hits(pick(rd, r_, l_)[0], Td)[0][f0].mean()) for k, (r_, l_) in ways.items()}; way = max(got, key=got.get); ros0 = list(ros); ros, lead = ways[way]; trail.append(dict(continuation=got, chosen=way)); topd, fd, md = pick(rd, ros, lead)
        d1, d10 = hits(topd, Td); dev_read = dict(fold1_recall_at_1=float(d1[f1].mean()), fold1_recall_at_10=float(d10[f1].mean()), single_sense_fold1=single, roster_trail=trail)
        print(json.dumps(dict(development=dev_read)), flush=True)
        need(dev_read['fold1_recall_at_1'] >= max(v['recall_at_1'] for v in single.values())-.01, 'ADDRESS_FUSION_BELOW_BEST_SENSE')
        bits = Bits(rd, Td, lp_all, case_d, fold, names, device); panel, adm = admission(bits, {n: rd['best'][s, :, 0] for s, n in enumerate(names)})
        if a.admission:  # the admitted panel is the one measured on the constellation (audit/address_measure.py); this file's per-sense estimator is kept for the record only
            mr = pinned(a.admission, a.admission_pin, 'ADDRESS_ADMISSION_PIN'); mm = mr['measure']; need(mr['stage'] == 'measure-senses' and mr['events'] == a.events_pin and mr['store'] == a.store_pin and (a.limit or not mr['smoke']) and all(n in names for n in mm['admitted']), 'ADDRESS_ADMISSION')
            panel = list(mm['admitted']); adm = dict(measured_by=a.admission_pin, admitted=panel, gate_usable=mm['gate_usable'], certified_panel_bits=mm['certified_panel_bits'], entropy_bits=mm['entropy_bits'], sufficient=mm['sufficient'], whole_bits=mm['whole_bits'], per_sense_estimator_superseded=adm)
        admitted = [names.index(n) for n in panel]
        print(json.dumps(dict(admission=dict(admitted=panel, gate_usable=adm['gate_usable'], certified_panel_bits=adm['certified_panel_bits'], entropy_bits=adm['entropy_bits']['value'], sufficient=adm['sufficient']))), flush=True)
        kt = np.flatnonzero(f1)[:KERNEL_TEST]; kernel = dict(sizes=[]); alive = None; row_senses = [x for x in ros if x < NR] if all(x < NR for x in ros) else []  # a kernel of rows restricts only the senses this run sweeps; a roster with a sense answered beforehand is gated by audit/address_kernel.py
        if not row_senses: kernel['not_evaluated'] = 'the roster holds a sense answered beforehand over the whole store, which this run cannot restrict to a kernel; see audit/address_kernel.py'
        for nq in ((REFINE if not a.limit else (a.limit,)) if row_senses else ()):
            al = torch.zeros(S0, dtype=torch.bool, device=device); al[torch.from_numpy(np.unique(rr['touch'][:, :nq])).to(device).long()] = True
            rk = plus(eng.sweep(prov_cohort(ctxs['dev'][kt], dev[kt]), len(kt), f'kernel-{nq}', alive=al), dev[kt]); rows_only = [x for x in ros if x < NR]; tk = fuse(rk['auth'], rows_only)[0]; tf = fuse(rd['auth'][:, kt], rows_only)[0]; had = tf[:, 0] >= 0; need(float(had.mean()) >= .5, 'ADDRESS_KERNEL_NOTHING_TO_COMPARE'); same = float((tk[:, 0] == tf[:, 0])[had].mean())  # two empty answers are not an agreement
            nb = float(np.mean([len(set(x[x >= 0]) & set(y[y >= 0]))/max(1, int((y >= 0).sum())) for x, y in zip(tk, tf)]))
            kernel['sizes'].append(dict(refinement_queries=int(nq), rows=int(al.sum()), share_of_store=float(al.float().mean()), first_answer_recall=same, top_ten_recall=nb))
            if same >= KERNEL_GATE and alive is None: alive = al; kernel.update(accepted=True, refinement_queries=int(nq), rows=int(al.sum()), share_of_store=float(al.float().mean()), first_answer_recall=same)
        if alive is None: kernel['accepted'] = False
        print(json.dumps(dict(kernel=kernel)), flush=True)

        def verdicts(res, top):
            agree = (res['auth'][:, :, 0] == top[None, :, 0]) & (top[None, :, 0] >= 0); sup = agree & (res['best'][:, :, 0] > cut[:, None])
            return agree, sup, sup.sum(0) >= MIN_SENSES, (sup[admitted].sum(0) >= MIN_SENSES if len(admitted) >= MIN_SENSES else np.zeros(top.shape[0], dtype=bool))

        def features(res, top, first, margin):
            agree, sup, v_all, v_adm = verdicts(res, top); E = top.shape[0]; zs = np.zeros((NS, E), dtype=np.float32)
            for s in range(NS):
                au = res['auth'][s]; ok = au >= 0; lm = np.where(ok, res['lmass'][s], np.nan); mu = np.nanmean(lm, 1) if ok.any() else np.zeros(E); sd = np.nanstd(lm, 1)+1e-6 if ok.any() else np.ones(E)
                hit = au == top[:, :1]; zz = np.where(hit.any(1), (np.nan_to_num(lm)[np.arange(E), hit.argmax(1)]-np.nan_to_num(mu))/np.nan_to_num(sd, nan=1.), -3.); zs[s] = np.clip(np.nan_to_num(zz, nan=-3.), -3., 6.)
            led = led_of(res, lead) if lead is not None else np.zeros(E, dtype=bool); ls = np.where(led, res['best'][lead[0]][:, 0], 0.) if lead is not None else np.zeros(E)
            return np.concatenate([np.stack([agree.sum(0), sup.sum(0), sup[admitted].sum(0) if admitted else np.zeros(E), first, margin, v_all, v_adm, led, ls]).astype(np.float32), zs]).T, agree, sup, v_all, v_adm

        def loso(res):
            E = res['auth'].shape[1]; out = np.full((E, 2*NS), -1, dtype=np.int32); full = pick(res, ros, lead)[0][:, 0]
            for s in range(NS):
                ro = [x for x in ros if x != s]; out[:, NS+s] = res['auth'][s, :, 0]; ld = None if lead is not None and s == lead[0] else lead
                out[:, s] = full if s not in ros and ld is lead else pick(res, ro, ld)[0][:, 0] if ro else (np.where(led_of(res, ld), res['auth'][ld[0]][:, 0], -1) if ld is not None else -1)
            return out
        fnames = ['senses_first', 'senses_above_cutoff', 'admitted_above_cutoff', 'fused_score', 'fused_margin', 'verdict_all', 'verdict_admitted', 'lead_answered', 'lead_score']+[f'standing:{n}' for n in names]
        packs = {}; fdv, *_ = features(rd, topd, fd, md); packs['dev'] = (dev, topd, fdv, loso(rd))
        if a.limit:
            report = dict(schema=SCHEMA, stage='answers', complete=True, smoke=True, events=a.events_pin, cutoffs=cut_info, development=dev_read, admission=adm, kernel=kernel, code=code(), acceptance='author-checked')
            pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, smoke=True, report=pin)), flush=True); return
        # ---- query events (read only now)
        typed = {}; kept = {}
        for tag, events in ((t_, e_) for t_, e_ in (('qn', qn), ('qr', qr)) if len(e_)):
            rf = plus(eng.sweep(prov_cohort(ctxs[tag], events), len(events), f'query-{tag}-full'), events); top, fs, mg = pick(rf, ros, lead); feats, agree, sup, v_all, v_adm = features(rf, top, fs, mg); lo = loso(rf); used_kernel = np.zeros(len(events), dtype=bool); brow = rf['brow'][:, :, 0].copy()
            if alive is not None:
                rk = plus(eng.sweep(prov_cohort(ctxs[tag], events), len(events), f'query-{tag}-kernel', alive=alive), events); tk, fk, mk = pick(rk, ros, lead); fe2, ag2, su2, va2, vd2 = features(rk, tk, fk, mk); lk = loso(rk); used_kernel = va2.copy()
                top[used_kernel] = tk[used_kernel]; feats[used_kernel] = fe2[used_kernel]; lo[used_kernel] = lk[used_kernel]; agree[:, used_kernel] = ag2[:, used_kernel]; sup[:, used_kernel] = su2[:, used_kernel]; v_adm[used_kernel] = vd2[used_kernel]; v_all[used_kernel] = True; brow[:, used_kernel] = rk['brow'][:, used_kernel, 0]
                kernel.setdefault('answered_kernel_first', {})[tag] = dict(events=int(used_kernel.sum()), share=float(used_kernel.mean()), same_first_as_full=float((tk[used_kernel, 0] == pick(rf, ros, lead)[0][used_kernel, 0]).mean()) if used_kernel.any() else None)
            packs[tag] = (events, top, feats, lo); kept[tag] = dict(full=rf, agree=agree, sup=sup, brow=brow); r1, r10 = hits(top, Tall[events])

            def acc(v): return dict(answered=int(v.sum()), right=int((v & r1).sum()), wrong=int((v & ~r1).sum()), precision=float(r1[v].mean()) if v.any() else None, coverage=float((v & r1).mean()))
            short = {names[s]: int((~sup[s] & ~v_all).sum()) for s in range(NS)}
            typed[tag] = dict(events=int(len(events)), recall_at_1=float(r1.mean()), recall_at_10=float(r10.mean()), all_trained_senses_provisional=acc(v_all),
                              admitted_senses=acc(v_adm) if len(admitted) >= MIN_SENSES else dict(verdict='SENSORY_GAP', admitted=len(admitted), answered=0),
                              by_support={str(k): dict(events=int((sup.sum(0) == k).sum()), precision=float(r1[sup.sum(0) == k].mean()) if (sup.sum(0) == k).any() else None) for k in range(NS+1)}, refused_short_senses=short)
        events = np.concatenate([packs[t][0] for t in packs]); o = np.argsort(events); events = events[o]
        with (a.output/'answers.npz').open('xb') as f:
            np.savez(f, event=events, top=np.concatenate([packs[t][1] for t in packs])[o][None], features=np.concatenate([packs[t][2] for t in packs])[o][None],
                     loso=np.concatenate([packs[t][3] for t in packs])[o][None], variants=np.array(['address']), feature_names=np.array(fnames))
        # ---- guard and surface on a seeded sample of query new events
        texts = Texts(REUSE); lines = [c for c in (a.events/'vocabulary.txt').read_text(encoding='utf-8').split('\n') if c]; gs = np.sort(np.random.default_rng(SEED+5).choice(len(qn), min(GUARD_SAMPLE, len(qn)), replace=False))
        topq = packs['qn'][1]; kq = kept['qn']; pr = st['pool_row']; xs = [np.load(vdir/f'x-{i}.npy', mmap_mode='r') for i in range(K)]; g_text = dict(rows=0, hold=0, content_edge=0); g_meas = dict(slots=0, passed=0, max_abs_difference=0.); render = []
        cache = {}
        for e in gs:
            ans = int(topq[e, 0]);
            if ans < 0: continue
            sense_rows = [(s, int(kq['brow'][s, e])) for s in range(NS) if kq['agree'][s, e] and kq['brow'][s, e] >= 0 and kq['brow'][s, e] < S0]
            need_t = [r for _, r in sense_rows if r not in cache]
            if need_t:
                for r, tx in zip(need_t, texts.take(pool_uids[pr[need_t]])): cache[r] = tx
            for s, r in sense_rows:
                if st['kind'][r] == 1: g_text['content_edge'] += 1
                else: g_text['rows'] += 1; g_text['hold'] += int(lines[ans] in citations(cache[r]))
            ctx = ctxs['qn'][e]; m = ctx >= 0
            with torch.no_grad():
                x = torch.from_numpy(table[np.searchsorted(uq, np.where(m, ctx, ctx[-1]))].astype(np.float32)).to(device)[None]; xn = (x-model.mu)/model.sd[:, None]
                for s, r in sense_rows:
                    li = s if s < K else s-K-2 if K+2 <= s < 2*K+2 else -1
                    if li < 0: continue
                    xr = torch.from_numpy(np.asarray(xs[li][pr[r]], dtype=np.float32)).to(device)[None]; xr = (xr-model.mu[li])/model.sd[li]
                    cos = float((model.lens[li].ctx(xn[:, :, li])[0][torch.from_numpy(m).to(device)]@model.lens[li].row(xr, mem.kind[r:r+1])[0]).max()); was = float(kq['full']['best'][s, e, 0]) if int(kq['full']['brow'][s, e, 0]) == r else None
                    g_meas['slots'] += 1; g_meas['passed'] += int(cos > cut[s] or not kq['sup'][s, e])
                    if was is not None: g_meas['max_abs_difference'] = max(g_meas['max_abs_difference'], abs(cos-was))
            if len(render) < RENDER:
                ct = texts.take(ctx[m][-3:]); render.append(dict(event=int(qn[e]), context=[t_[:400] for t_ in ct], answer=lines[ans], right=bool((Tall[qn[e]] == ans).any()), senses_above_cutoff=[names[s] for s in range(NS) if kq['sup'][s, e]],
                                                                short_senses=[names[s] for s in range(NS) if not kq['sup'][s, e]], hops=[dict(sense=names[s], row_uid=int(pool_uids[pr[r]]), edge='is the text of' if st['kind'][r] == 1 else 'cites', quote=cache[r][:400]) for s, r in sense_rows[:3]]))
        (a.output/'rendered.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in render), encoding='utf-8', newline='\n')
        # ---- write test: development documents' citing sentences are written; nothing is retrained
        def write_test():
            wu = z['uid'][dev_all]; wa = np.full((len(dev_all), WA), -1, dtype=np.int64)
            for j, e in enumerate(dev_all): au = tids[toff[e]:toff[e+1]][:WA]; wa[j, :len(au)] = au
            before = hits(pick({k: kept['qn']['full'][k][:, wsel] for k in ('auth', 'best')}, ros, lead)[0], Tall[qn[wsel]]); w = np.searchsorted(cu, wu); eng.extend(table[np.searchsorted(uq, wu)], lex_co[w], uni_co[w], wa)
            if walk: walk.write(S0, wa, z['case'][dev_all])
            rw = plus(eng.sweep(prov_cohort(ctxs['qn'][wsel], qn[wsel]), len(wsel), 'write-test'), qn[wsel]); after = hits(pick(rw, ros, lead)[0], Tall[qn[wsel]]); held2 = held.copy(); held2[wa[wa >= 0]] = True
            reach = lambda h: float(np.mean([h[t_[t_ >= 0]].any() for t_ in Tall[qn[wsel]]]))
            write = dict(rows_written=int(len(wu)), events=int(len(wsel)), instruments_retrained=False, reachable=dict(before=reach(held), after=reach(held2)),
                         recall_at_1=dict(before=float(before[0].mean()), after=float(after[0].mean())), recall_at_10=dict(before=float(before[1].mean()), after=float(after[1].mean())))
            return write
        write = dict(skipped='fresh events are development events: writing development documents would hand them their own rows') if a.fresh else write_test()
    finally:
        release_lease()
    report = dict(schema=SCHEMA, stage='answers', complete=True, smoke=False, fresh=bool(a.fresh), events=a.events_pin, store=a.store_pin, train=a.train_pin, roster=roster, senses=names, trail=dict(enabled=bool(a.trail), last_citing_sentences=TRAILN), extra=a.extra_pin, extra_senses=list(exts), leading_sense=dict(sense=names[lead[0]], only_above_cutoff=lead[1]) if lead is not None else None, variants=['address'], events_done=int(len(events)),
                  answers=file_sha(a.output/'answers.npz'), rendered=file_sha(a.output/'rendered.jsonl'), parameters=tr['parameters'], store_rows=int(S0), temperatures=dict(zip(names, taus)), cutoffs=cut_info, fusion_roster=[names[s] for s in ros],
                  development=dev_read, admission=adm, kernel=kernel, typed_verdict=typed, guard=dict(sample=int(len(gs)), text=g_text, remeasured=g_meas), write_test=write,
                  seconds=dict(read=read_seconds, total=time.perf_counter()-began), code=code(), acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, admitted=panel, sufficient=adm['sufficient'], kernel=kernel.get('accepted'), typed=typed['qn'], write_test=write)), flush=True)
