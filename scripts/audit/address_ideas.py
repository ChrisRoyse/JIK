"""Five senses and readings without gradient descent for the address model (#30). Written 2026-11-13, before any reading.

Operator, 2026-11-13: stop thinking like a language model; try memory and counting where backpropagation was used. What the
measurements said first: the best sense has no trained parameter (the lookup), the trained constellation adds 0.6 bits, and
no small subset of rows answers like the whole store. Nothing in this file is fitted by gradient descent. Every stage reads
the frozen lens readings of sentences (the panel's embed stages) or the senses' answer files, and counts.

stage atoms     idea 1. One atom per authority: per lens, the count and the mean of where its citing sentences land, and one
                spread shared by all authorities of that lens (closed form: class means and a pooled within-class
                covariance, shrunk by SHRINK). A context sentence's standing for an authority is the log likelihood under
                that atom plus the log count; a context is read sentence by sentence (best sentence per lens), lenses added.
                The atoms are the memory: the rows are not kept. Held-out TRAIN events are answered by atoms built without
                the rows of the held-out documents.
                idea 4 (same stage, sense `own-text`): atoms built only from the sentences of documents that name
                themselves (store kind 1), i.e. an authority read from its own text and never from who cites it.
stage surprise  idea 3. Rows are read once, in document order. A row is written only when memory fails to predict it (the
                nearest kept row, lenses added, shares no authority with it); otherwise the kept row that predicted it counts
                one more. The kept rows with their counts are the memory (a kernel by construction). Rows of held-out
                documents are never offered.
stage codes     idea 2. The lookup in meaning instead of words. Every sentence gets TABLES codes of BITS bits per lens (signs
                of fixed random directions). A stored transition matches a context in a table when their last sentences
                share the code; the match is as long as the sentences before also share it (up to LMAX). An authority's mass
                is the sum of squared match lengths over tables and lenses, as the word lookup's.
stage tables    idea 5. The senses' lists are fused by counted evidence: per sense, how often a candidate at this rank with
                this reading was the answer on held-out TRAIN events; the log odds are added across senses. No weight is
                fitted. Held-out events are answered by tables counted on the other half of the documents.
Each stage writes a sense in the layout the address run and audit/address_whole.py read. Lenses of surprise and codes: the
six the v10 measure admitted. Constants below were set once, before any reading, and are not tuned.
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
import torch.nn.functional as F
from text.constellation_corpus import file_sha, need

SCHEMA = 'address-ideas-v1'
SHRINK, TAU, WB, TABLES, BITS, LMAX, CAP, SEEDI = .1, .05, 2048, 4, 13, 3, 128, 20261119
ADMITTED = ('multilingual-e5-base', 'nomic-embed-text-v1.5', 'bge-small-en-v1.5', 'qwen3-embedding-0.6b', 'gte-base', 'bge-base-en-v1.5')
RANKS, QUANT = (1, 2, 3, 5, 10), (.2, .4, .6, .8)
CODE = ('audit/address_ideas.py', 'audit/address_whole.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/citation_scored.py')


def code(): return {n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}


class Lenses:
    """The frozen lens readings of every sentence the panel read (float16 on disk), one table of sentences for all lenses."""
    def __init__(self, a, only=None):
        from audit.address_model import pinned
        self.X, self.names, self.uids = [], [], None
        for e, p in zip(a.embed, a.embed_pin):
            er = pinned(e, p, 'IDEAS_EMBED_PIN'); need(er['stage'] == 'embed' and er['store'] == a.store_pin and (a.limit or not er['smoke']), 'IDEAS_EMBED'); vd = Path(er['vectors']); need(file_sha(vd/'uids.npy') == er['uids'], 'IDEAS_EMBED_FILES')
            u = np.load(vd/'uids.npy'); self.uids = u if self.uids is None else self.uids; need(np.array_equal(u, self.uids), 'IDEAS_SENTENCE_TABLES_DIFFER')
            for l in er['lenses']:
                if only is not None and l['name'] not in only: continue
                need(a.limit or file_sha(vd/f'x-{l["name"]}.npy') == l['file'], 'IDEAS_EMBED_FILES'); self.names.append(l['name']); self.X.append(np.load(vd/f'x-{l["name"]}.npy', mmap_mode='r'))
        need(len(self.names) > 0 and (only is None or len(self.names) == len(only)), 'IDEAS_LENSES_MISSING'); self.K = len(self.names)

    def where(self, uids):
        w = np.minimum(np.searchsorted(self.uids, uids), len(self.uids)-1); need(bool((self.uids[w] == uids).all()), 'IDEAS_SENTENCE_NOT_READ'); return w

    def places(self, uids, ok):
        out = np.full(uids.shape, -1, dtype=np.int64); out[ok] = self.where(uids[ok]); return out

    def take(self, i, idx, device):  # unit readings of these sentences in lens i
        uq, inv = np.unique(idx, return_inverse=True); return F.normalize(torch.from_numpy(np.asarray(self.X[i][uq])).to(device).float(), dim=-1)[torch.from_numpy(inv).to(device)]


def setup(a, only=None):
    from audit.address_model import WA
    from audit.address_panel import cohort, sources
    ev, st, pool_uids, tr, (hctx, htgt, hdp) = sources(a); z, G, events, cctx = cohort(a); L = Lenses(a, only); S = len(st['pool_row']); off, ids = st['auth_off'], st['auth_ids']; n = np.diff(off); pad = np.full((S, WA), -1, dtype=np.int64)
    for j in range(WA):
        m = n > j; pad[m, j] = ids[off[:-1][m]+j]
    hold = np.zeros(S, dtype=bool); doff, drows = st['doc_off'], st['doc_rows']
    for d in np.unique(hdp): hold[drows[doff[d]:doff[d+1]]] = True
    hctx_all, htgt_all, hdp_all = hctx, htgt, hdp
    if a.limit: hctx, htgt, hdp = hctx[:a.limit], htgt[:a.limit], hdp[:a.limit]
    return dict(hctx_all=hctx_all, htgt_all=htgt_all, hdp_all=hdp_all, ev=ev, st=st, pool_uids=pool_uids, tr=tr, hctx=hctx, htgt=htgt, hdp=hdp, z=z, G=G, events=events, L=L, S=S, pad=pad, hold=hold, total=ev['data']['train_universe']+ev['data']['cohort_only_citations'],
                srow=L.where(pool_uids[st['pool_row']]), hp=L.places(np.where(hctx >= 0, pool_uids[np.maximum(hctx, 0)], -1), hctx >= 0), cp=L.places(cctx, cctx >= 0))


def write_sense(a, c, name, hold, coh, began, **more):
    """Answers in the extra-sense layout and a report with what the sense does alone."""
    from audit.address_model import TOP
    from claims.process_conditions import write_committed
    st, z, events = c['st'], c['z'], c['events']; off, ids = st['auth_off'], st['auth_ids']; toff, tids = z['target_offsets'], z['targets']; d = a.output/name if more.pop('subdir', False) else a.output; d.mkdir(exist_ok=True)
    with (d/'answers.npz').open('xb') as f: np.savez(f, hold_auth=hold[0], hold_lmass=hold[1], hold_best=hold[2], event=events, auth=coh[0], lmass=coh[1], best=coh[2])

    def recall(auth, targets):
        return dict(events=int(len(auth)), answered=float((auth[:, 0] >= 0).mean()), recall_at_1=float(np.mean([int(x[0]) in t_ for x, t_ in zip(auth, targets)])), recall_at_10=float(np.mean([bool(set(x[:TOP].tolist()) & t_) for x, t_ in zip(auth, targets)])))
    dev = np.isin(events, c['G']['development_new']); ht = [set(ids[off[r]:off[r+1]].tolist()) for r in c['htgt'][:len(hold[0])]]; dt = [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]
    rep = dict(schema=SCHEMA, stage='sense', sense=name, answers_file='answers.npz', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, file=file_sha(d/'answers.npz'), trained_by_gradient_descent=False,
               held_out_train=recall(hold[0], ht), development_new=recall(coh[0][dev], dt), cohort_events_answered_not_scored=int((~dev).sum()), seconds=time.perf_counter()-began, code=code(), acceptance='author-checked', **more)
    pin = write_committed(d/'report.json', rep); print(json.dumps(dict(sense=name, report=pin, held_out_train=rep['held_out_train'], development_new=rep['development_new'], **{k: v for k, v in more.items() if not isinstance(v, (list, dict))})), flush=True); return pin


def empty(n):
    from audit.address_model import A
    return [np.full((n, A), -1, dtype=np.int32), np.full((n, A), -1e9, dtype=np.float32), np.full((n, A), -2., dtype=np.float32)]


def stage_atoms(a):
    from audit.address_model import A
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a); L, S, T = c['L'], c['S'], c['total']+1; kind = c['st']['kind']; gpu_ready(a.output); take_lease('30', 'address-ideas-atoms')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); pad = torch.from_numpy(c['pad']).to(device)

        def build(pl, au):  # sentences (places) and the authorities each stands for -> per lens (projection (atoms, width), bias (atoms,)), the authorities that have an atom
            pr = torch.from_numpy(au).to(device); ok = pr >= 0; ir = torch.arange(len(pl), device=device)[:, None].expand_as(pr)[ok]; ia = pr[ok]; n = torch.zeros(T, device=device, dtype=torch.float64).index_add_(0, ia, torch.ones(len(ia), device=device, dtype=torch.float64))
            have = torch.nonzero(n > 0).squeeze(1); slot = torch.full((T,), -1, dtype=torch.long, device=device); slot[have] = torch.arange(len(have), device=device); nn_ = n[have]; out = []; mult = ok.sum(1).double()
            for i in range(L.K):
                R = L.take(i, pl, device); w = R.shape[1]; M = torch.zeros(len(have), w, device=device, dtype=torch.float64)
                for g in range(0, len(ia), 1 << 17): M.index_add_(0, slot[ia[g:g+(1 << 17)]], R[ir[g:g+(1 << 17)]].double())
                mu = M/nn_[:, None]
                G = torch.zeros(w, w, device=device, dtype=torch.float64)
                for g in range(0, len(pl), 1 << 17): r_ = R[g:g+(1 << 17)].double(); G += (r_*mult[g:g+(1 << 17), None]).T@r_
                Sw = (G-(mu*nn_[:, None]).T@mu)/float(len(ia)); Sw = Sw+SHRINK*torch.trace(Sw)/w*torch.eye(w, device=device, dtype=torch.float64); P = torch.linalg.solve(Sw, mu.T).T
                out.append((P.float(), (-.5*(P*mu).sum(1)+nn_.log()).float())); del R, M, G
            return out, have

        def answer(model, have, places):
            n = len(places); res = empty(n)
            with torch.no_grad():
                for g in range(0, n, 64):
                    r = places[g:g+64]; B = len(r); m = torch.from_numpy(r >= 0).to(device); tot = torch.zeros(B, len(have), device=device)
                    for i, (P, b) in enumerate(model):
                        x = L.take(i, np.where(r >= 0, r, 0).ravel(), device); tot += (x@P.T).view(B, r.shape[1], -1).masked_fill(~m[:, :, None], -math.inf).amax(1)+b
                    tot = tot/L.K; v, j = torch.topk(tot, min(A, len(have)), dim=1); ok = torch.isfinite(v).cpu().numpy(); k = v.shape[1]
                    res[0][g:g+B, :k] = np.where(ok, have[j].cpu().numpy(), -1); res[1][g:g+B, :k] = np.where(ok, v.cpu().numpy(), -1e9); res[2][g:g+B, :k] = np.where(ok, torch.softmax(v.nan_to_num(neginf=-1e30), 1).cpu().numpy(), -2.)
            return res
        every = np.arange(S); out = {}; sr, pd = c['srow'], c['pad']; rows = lambda m: (sr[m], pd[m])
        if a.side == 'row': variants = (('authority-atoms', rows(every), rows(every[~c['hold']])), ('own-text', rows(every[kind == 1]), rows(every[(kind == 1) & ~c['hold']])))
        else:  # like with like: an atom is where the sentences BEFORE its citations land (the last LMAX of each stored transition), not where the citing sentences land
            tctx, ttgt, tdp = c['tr']; mctx = np.concatenate([tctx, c['hctx_all']])[:, -LMAX:]; mtgt = np.concatenate([ttgt, c['htgt_all']]); held = np.r_[np.zeros(len(ttgt), dtype=bool), np.ones(len(c['htgt_all']), dtype=bool)]
            mp = L.places(np.where(mctx >= 0, c['pool_uids'][np.maximum(mctx, 0)], -1), mctx >= 0); ok_ = mp >= 0; tr_ = np.repeat(np.arange(len(mtgt)), LMAX).reshape(-1, LMAX); ctxs = lambda m: (mp[m], pd[mtgt[tr_[m]]])
            variants = (('context-atoms', ctxs(ok_), ctxs(ok_ & ~held[:, None])),)
        for name, (pl_c, au_c), (pl_h, au_h) in variants:
            rows_c = pl_c; model, have = build(pl_c, au_c); coh = answer(model, have, c['cp']); atoms = int(len(have)); del model; torch.cuda.empty_cache(); model, hv = build(pl_h, au_h); hold = answer(model, hv, c['hp']); del model; torch.cuda.empty_cache()
            out[name] = write_sense(a, c, name, hold, coh, began, subdir=True, atoms=atoms, store_rows=int(S), atoms_share_of_rows=atoms/S, rows_read=int(len(rows_c)), lenses=L.names, shrink=SHRINK, memory='one count and one mean per lens per authority; the rows are not kept')
    finally:
        release_lease()
    from claims.process_conditions import write_committed
    print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', dict(schema=SCHEMA, stage='ideas-atoms', complete=True, smoke=bool(a.limit), senses=out, seconds=time.perf_counter()-began, code=code())))), flush=True)


def stage_surprise(a):
    from audit.address_answers import Engine
    from audit.address_model import A, KEEP
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a, ADMITTED); L, S = c['L'], c['S']; dr = c['st']['doc_rows']; first = dr[np.sort(np.unique(dr, return_index=True)[1])]; first = first[~c['hold'][first]]; ipl = c['srow'][first]
    if a.side == 'context':  # like with like: what is kept is the sentence before a citation, with the row it led to (transitions of the documents that are not held out)
        tctx, ttgt, _ = c['tr']; ok_ = tctx[:, -1] >= 0; first = ttgt[ok_]; ipl = L.where(c['pool_uids'][tctx[ok_, -1]])
    if a.limit: first, ipl = first[:a.limit*100], ipl[:a.limit*100]
    gpu_ready(a.output); take_lease('30', 'address-ideas-surprise')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); pad = torch.from_numpy(c['pad']).to(device); cap = len(first); Cn = [torch.zeros(cap, x.shape[1], device=device, dtype=torch.float16) for x in L.X]; found = torch.zeros(cap, dtype=torch.long, device=device)
        count = torch.zeros(cap, device=device); N = 0; curve = []
        with torch.no_grad():
            for g in range(0, cap, WB):
                rows = first[g:g+WB]; B = len(rows); x = [L.take(i, ipl[g:g+WB], device).half() for i in range(L.K)]; rt = torch.from_numpy(rows).to(device); ok = torch.zeros(B, dtype=torch.bool, device=device)
                if N:
                    best = torch.full((B,), -9., device=device); arg = torch.zeros(B, dtype=torch.long, device=device)
                    for q in range(0, N, 1 << 17):
                        s = sum((x[i]@Cn[i][q:min(N, q+(1 << 17))].T).float() for i in range(L.K)); v, j = s.max(1); up = v > best; best = torch.where(up, v, best); arg = torch.where(up, j+q, arg)
                    ok = ((pad[found[arg]][:, :, None] == pad[rt][:, None, :]) & (pad[rt][:, None, :] >= 0)).any(2).any(1); count.index_add_(0, arg[ok], torch.ones(int(ok.sum()), device=device))
                new = ~ok; k = int(new.sum())
                for i in range(L.K): Cn[i][N:N+k] = x[i][new]
                found[N:N+k] = rt[new]; count[N:N+k] = 1.; N += k; curve.append(k/B)
            Cn = [x[:N] for x in Cn]; found, count = found[:N], count[:N]; eng = Engine.__new__(Engine); eng.device = device; eng.auth = pad[found]; eng.VT = c['total']+1; lw = TAU*count.log()

            def answer(places):
                n = len(places); res = empty(n)
                for g in range(0, n, 32):
                    r = places[g:g+32]; B = len(r); m = torch.from_numpy(r >= 0).to(device); s = sum((L.take(i, np.where(r >= 0, r, 0).ravel(), device).half()@Cn[i].T).float() for i in range(L.K))/L.K
                    s = s.view(B, r.shape[1], N).masked_fill(~m[:, :, None], -2.).amax(1); s = torch.where(s > -1.5, s+lw[None], s); v, rows = torch.topk(s, min(KEEP, N), dim=1); au, lm, be, _ = eng.aggregate(v, rows, TAU)
                    res[0][g:g+B] = au.cpu().numpy(); res[1][g:g+B] = lm.cpu().numpy(); res[2][g:g+B] = be.cpu().numpy()
                return res
            hold, coh = answer(c['hp']), answer(c['cp'])
        kept = np.zeros(S, dtype=bool); kept[found.cpu().numpy()] = True; np.savez(a.output/'kernel.npz', rows=found.cpu().numpy(), count=count.cpu().numpy())
    finally:
        release_lease()
    dec = np.array_split(np.array(curve), 10)
    write_sense(a, c, 'surprise-memory' if a.side == 'row' else 'context-surprise', hold, coh, began, rows_offered=int(cap), rows_kept=int(N), kept_share_of_offered=N/cap, kept_share_of_store=N/S, written_share_by_tenth_of_the_reading=[float(x.mean()) for x in dec], lenses=L.names,
                kernel_file=file_sha(a.output/'kernel.npz'), memory='the rows memory failed to predict, each with the count of rows it predicted')


def stage_codes(a):
    from audit.address_answers import Engine
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a, ADMITTED); L = c['L']; tctx, ttgt, tdp = c['tr']; NT = L.K*TABLES; pu = c['pool_uids']
    mctx = np.concatenate([tctx, c['hctx']])[:, -LMAX:]; mtgt = np.concatenate([ttgt, c['htgt']]); mdoc = np.concatenate([tdp, c['hdp']]); mp = L.places(np.where(mctx >= 0, pu[np.maximum(mctx, 0)], -1), mctx >= 0)
    gpu_ready(a.output); take_lease('30', 'address-ideas-codes')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); pad = torch.from_numpy(c['pad']).to(device); used = np.unique(np.concatenate([mp[mp >= 0], c['hp'][c['hp'] >= 0], c['cp'][c['cp'] >= 0]])); codes = torch.zeros(len(used), NT, dtype=torch.int16, device=device)
        pw = (2**torch.arange(BITS, device=device)).float()
        for i in range(L.K):
            H = torch.randn(L.X[i].shape[1], TABLES*BITS, generator=torch.Generator().manual_seed(SEEDI+i)).to(device)
            for g in range(0, len(used), 1 << 17):
                x = F.normalize(torch.from_numpy(np.asarray(L.X[i][used[g:g+(1 << 17)]])).to(device).float(), dim=-1); codes[g:g+(1 << 17), i*TABLES:(i+1)*TABLES] = (((x@H) > 0).float().view(-1, TABLES, BITS)*pw).sum(-1).to(torch.int16)

        def coded(places, missing):  # (n, l) places -> (n, l, NT) codes; a missing sentence gets a code nothing equals
            w = torch.from_numpy(np.searchsorted(used, np.maximum(places, 0))).to(device); out = codes[w].long(); out[torch.from_numpy(places < 0).to(device)] = missing; return out
        mc = coded(mp, -1); n = len(mc); MT, MD = torch.from_numpy(mtgt).to(device), torch.from_numpy(mdoc).to(device); perm = torch.randperm(n, generator=torch.Generator().manual_seed(SEEDI)).to(device); order, starts = [], []
        for t in range(NT):
            k = mc[perm, -1, t]; o = torch.argsort(k, stable=True); order.append(perm[o]); starts.append(torch.searchsorted(k[o].contiguous(), torch.arange(-1, 2**BITS+1, device=device)))  # starts[code+1]: a stored transition without a last sentence sits in bucket -1
        eng = Engine.__new__(Engine); eng.device = device; eng.auth = pad; eng.VT = c['total']+1; ar = torch.arange(CAP, device=device)[None]

        def answer(places, own):
            E = len(places); res = empty(E); qc = coded(places[:, -LMAX:], -2); od = None if own is None else torch.from_numpy(own).to(device)
            with torch.no_grad():
                for g in range(0, E, 512):
                    q = qc[g:g+512]; B = len(q); vals, rows = [], []
                    for t in range(NT):
                        k = q[:, -1, t]; has = k >= 0; lo = starts[t][k.clamp(min=0)+1]; hi = starts[t][k.clamp(min=0)+2]; idx = lo[:, None]+ar; ok = (idx < hi[:, None]) & has[:, None]; cand = order[t][idx.clamp(max=n-1)]
                        e2 = mc[cand, -2, t] == q[:, None, -2, t]; e3 = e2 & (mc[cand, -3, t] == q[:, None, -3, t]); ml = 1.+e2.float()+e3.float()
                        if od is not None: ok &= MD[cand] != od[g:g+B, None]
                        vals.append(torch.where(ok, 2*TAU*ml.log(), torch.full_like(ml, -2.))); rows.append(MT[cand])
                    au, lm, be, _ = eng.aggregate(torch.cat(vals, 1), torch.cat(rows, 1), TAU); res[0][g:g+B] = au.cpu().numpy(); res[1][g:g+B] = lm.cpu().numpy(); res[2][g:g+B] = be.cpu().numpy()
            return res
        hold, coh = answer(c['hp'], c['hdp']), answer(c['cp'], None)
    finally:
        release_lease()
    write_sense(a, c, 'meaning-lookup', hold, coh, began, stored_transitions=int(n), tables_per_lens=TABLES, bits=BITS, longest_match_sentences=LMAX, places_read_per_table=CAP, lenses=L.names, memory='per stored transition, the codes of its last sentences and the row it cites')


def stage_tables(a):
    from audit.address_model import RRF, WA
    from audit.address_panel import sources
    from audit.address_whole import answers, load, rank, readings
    from audit.citation_scored import groups
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); Sn = load(a.sense, a.sense_pin, a, 'IDEAS_SENSE'); names = list(Sn); ev, st, _, _, (_, htgt, hdp) = sources(a); off, ids = st['auth_off'], st['auth_ids']
    nh = min(len(f['hold_auth']) for fs in Sn.values() for f in fs if len(f['hold_auth'])); need(a.limit or nh == len(htgt), 'IDEAS_HELD_OUT_EVENTS'); htgt, hdp = htgt[:nh], hdp[:nh]; events = Sn[names[0]][0]['event']; z = np.load(a.events/'events.npz'); G = groups(z)
    gpu_ready(a.output); take_lease('30', 'address-ideas-tables')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); g = lambda v: torch.from_numpy(v).to(device); hc, hx = readings([answers(Sn[n], n=nh) for n in names], device); cc, cx = readings([answers(Sn[n], events) for n in names], device); HT = np.full((nh, WA), -2, dtype=np.int64)
        for j, r in enumerate(htgt): au = ids[off[r]:off[r+1]][:WA]; HT[j, :len(au)] = au
        HC, CC = g(hc), g(cc); hv, cv = HC >= 0, CC >= 0; tg = (HC[:, :, None] == g(HT)[:, None, :]).any(2) & hv; edges = [np.quantile(hx[:, :, s, 2][hx[:, :, s, 0] > 0], QUANT) if (hx[:, :, s, 0] > 0).any() else np.zeros(len(QUANT)) for s in range(len(names))]; NB = (len(RANKS)+1)*(len(QUANT)+1)+1

        def cells(X):  # (E, M, S, 4) -> (E, M, S) cell of the sense's table; 0 = the sense does not list the candidate
            out = np.zeros(X.shape[:3], dtype=np.int64)
            for s in range(X.shape[2]):
                p = X[:, :, s, 0] > 0; rk = np.rint(RRF/np.maximum(X[:, :, s, 3], 1e-9)-RRF); out[:, :, s] = np.where(p, 1+np.digitize(rk, RANKS)*(len(QUANT)+1)+np.digitize(X[:, :, s, 2], edges[s]), 0)
            return torch.from_numpy(out).to(device)
        HCe, CCe = cells(hx), cells(cx); par = g(hdp % 2)

        def count(sel):  # log odds that a candidate in this cell is the answer, per sense
            lo = torch.zeros(len(names), NB, device=device)
            for s in range(len(names)):
                c_ = HCe[sel][:, :, s][hv[sel]]; t_ = tg[sel][hv[sel]]; n = torch.bincount(c_, minlength=NB).float(); p = torch.bincount(c_[t_], minlength=NB).float(); lo[s] = ((p+.5)/(n-p+.5)).log()
            return lo

        class Sum(torch.nn.Module):
            def __init__(self, lo): super().__init__(); self.lo = lo
            def forward(self, Ce): return sum(self.lo[s][Ce[..., s]] for s in range(len(names)))
        from audit.address_model import A
        hold = [np.full((nh, A), -1, dtype=np.int32), np.full((nh, A), -1e9, dtype=np.float32), np.full((nh, A), -2., dtype=np.float32)]
        for f_ in (0, 1):
            te = par == f_; res = rank(Sum(count(par != f_)), HCe[te], hv[te], HC[te])
            for o_, r_ in zip(hold, res): o_[te.cpu().numpy()] = r_
        lo = count(torch.ones(nh, dtype=torch.bool, device=device)); coh = rank(Sum(lo), CCe, cv, CC)
    finally:
        release_lease()
    c = dict(st=st, z=z, events=events, G=G, htgt=htgt)
    write_sense(a, c, 'whole-counted', hold, coh, began, senses=names, sense_reports=list(a.sense_pin), cells_per_sense=NB, rank_edges=list(RANKS), reading_quantiles=list(QUANT), log_odds={n: lo[s].tolist() for s, n in enumerate(names)},
                memory='per sense, a table of how often a candidate at this rank with this reading was the answer')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('atoms', 'surprise', 'codes', 'tables'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--embed', type=Path, action='append'); p.add_argument('--embed-pin', action='append')
    p.add_argument('--sense', type=Path, action='append'); p.add_argument('--sense-pin', action='append'); p.add_argument('--limit', type=int, default=0); p.add_argument('--side', choices=('row', 'context'), default='row', help='atoms and surprise: read the citing sentences (row) or the sentences before them (context)')
    a = p.parse_args(); need(not a.output.exists(), 'IDEAS_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(atoms=stage_atoms, surprise=stage_surprise, codes=stage_codes, tables=stage_tables)[a.stage](a)


if __name__ == '__main__':
    main()
