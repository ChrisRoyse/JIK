"""Kernel of the address model (#30), v2. Written 2026-11-13, before any reading of it.

A kernel is a subset of the stored rows. It is accepted when the model answering from it alone gives the same first answer
as the model answering from the whole store on at least 0.95 of unseen development events (AGENTS.md: "gated on held-out
recall >= 0.95"), while the same number of rows drawn at random does not. v1 of this file (commit 973b192) made the gate
able to fail; it restricted one sense of six and tried one construction (every row a query touches), which was no more
often right than random rows. Operator, 2026-11-13: the kernel is not negotiable and the system is built around it. So:

  every sense answers from the kernel   the constellation (rows masked in its own sweep), the association walk (walks only
                                        kernel citing rows), the lookup (reads a citation only from a kernel sentence; it
                                        may match the MAXL words before it) and, through audit/address_lexical.py --masks,
                                        the two sparse senses and the late-interaction rerank. The fitted whole-constellation
                                        instrument is not refitted for the kernel: it reads the restricted lists.
  the kernel is built from association  paper T2: the kernel is the rows from which the rest is recovered by association.
                                        Each stored TRAIN transition is asked of the whole store (own document removed);
                                        the rows that carry its first answer among the KEEP nearest are its supporters.
                                        cover-m keeps, for every query, the m supporters that support the most queries.

stage graph  GPU. Queries: every STRIDE-th transition of the documents the constellation was trained on and every held-out
             TRAIN transition. Writes each query's first answer and its SUP nearest supporters.
stage build  CPU. Kernels cover-m for m in COVER; for each, two controls of the same size: `authority` (rows dealt one per
             authority, then a second per authority, ...; no association read) and `random`. Every row set is read twice:
             plain, and `counted` (v3), where a kernel row stands for its share of the stored rows of its first authority
             and every sense reads that count as mass.
stage rows   GPU. The constellation answers the test events (first KERNEL_TEST development fold-1 events, as v1) from the
             whole store and from every kernel and control.
stage bytes  CPU. The association walk and the lookup answer the same events from the same row sets.
stage gate   The whole-constellation instrument is refitted exactly as audit/address_whole.py fits it and must reproduce
             that file. ACCEPTED: the smallest cover whose final first answer equals the whole-store one on >= 0.95 of the
             test events with every sense restricted and the random rows below 0.95. UNDERPOWERED if the random rows pass
             too; PARTIAL if a sense still read the whole store.
Not done here: answering query events kernel-first through the scorer; that follows the gate.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from text.constellation_corpus import file_sha, need

SCHEMA = 'address-kernel-v3'
SEEDK, MIN_ANSWERED, REPRODUCE, STRIDE, SUP, COVER = 20261118, .5, .98, 2, 8, (1, 2, 4, 8)
PARTS = ('auth', 'lmass', 'best')
CODE = ('audit/address_kernel.py', 'audit/address_whole.py', 'audit/address_joint.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/address_continue.py', 'audit/address_graph.py',
        'audit/address_lexical.py', 'audit/citation_scored.py')


def code(): return {n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}


def key(sense, mask, part): return f'{sense}__{mask}__{part}'


def masks(a):
    """The pinned kernels and controls -> build report, names, alive (n, S) bool, weight (n, S): the stored rows each kernel row stands for."""
    from audit.address_model import pinned
    r = pinned(a.masks, a.masks_pin, 'KERNEL_MASKS_PIN'); need(r['stage'] == 'kernel-build' and r['store'] == a.store_pin and file_sha(a.masks/'masks.npz') == r['file'] and (a.limit or not r['smoke']), 'KERNEL_MASKS')
    z = np.load(a.masks/'masks.npz'); return r, [str(x) for x in z['names']], z['alive'], z['weight']


def test_events(z, G, events):
    from audit.address_model import KERNEL_TEST
    dev = G['development_new']; dev = dev[np.isin(dev, events)]; test = dev[z['fold'][z['case'][dev]] == 1][:KERNEL_TEST]; need(len(test) > 0, 'KERNEL_NO_TEST_EVENTS'); return test


def constellation(a, st, pool_uids, total, device):
    """-> bank, sweep(places, own documents, alive rows, supporters wanted): the trained constellation over the store."""
    from audit.address_answers import Engine
    from audit.address_joint import Banks, Joint, QB, RC
    from audit.address_model import A, KEEP, C, D, pinned
    tr = pinned(a.train, a.train_pin, 'KERNEL_TRAIN_PIN'); need(tr['stage'] == 'train' and tr['embed'] == list(a.embed_pin) and tr['store'] == a.store_pin and file_sha(a.train/'joint.pt') == tr['file'] and (a.limit or not tr['smoke']), 'KERNEL_TRAIN')
    bank = Banks(a, st, pool_uids, device); K = len(bank.names); model = Joint(bank.widths).to(device).eval(); model.load_state_dict(torch.load(a.train/'joint.pt', map_location=device, weights_only=True)); P = model.panel
    eng = Engine.__new__(Engine); eng.device = device; eng.auth = bank.auth; eng.VT = total+1; doff, drows = st['doc_off'], st['doc_rows']; S = bank.S; tau = float(model.log_t.exp()); ar = torch.arange(KEEP, device=device)[None]
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
        Gm = [torch.cat([P.row(i, bank.R[i][g:g+65536], bank.kind[g:g+65536]) for g in range(0, S, 65536)]).half() for i in range(K)]
    bank.R = None
    for x in bank.b: x.R = None
    torch.cuda.empty_cache()

    def sweep(places, own_docs, alive=None, support=False, weight=None):
        n = len(places); au_, lm_, be_ = np.full((n, A), -1, dtype=np.int32), np.full((n, A), -1e9, dtype=np.float32), np.full((n, A), -2., dtype=np.float32); su_ = np.full((n, SUP if support else 0), -1, dtype=np.int64); t = time.perf_counter()
        with torch.no_grad():
            for g in range(0, n, QB):
                r = places[g:g+QB]; B = len(r); m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device); sc = torch.empty(B, S, device=device)
                with torch.autocast('cuda', dtype=torch.bfloat16): pts = [P.ctx(i, xs[i]).reshape(B*C, D).half() for i in range(K)]
                for q in range(0, S, RC):
                    L = torch.stack([(pts[i]@Gm[i][q:q+RC].T).view(B, C, -1).masked_fill(~mask[:, :, None], -2.).amax(1) for i in range(K)], -1)
                    with torch.autocast('cuda', dtype=torch.bfloat16): sc[:, q:q+RC] = model.standing(L).float()
                if own_docs is not None:
                    lists = [drows[doff[d]:doff[d+1]] for d in own_docs[g:g+QB]]; sc[torch.from_numpy(np.repeat(np.arange(B), [len(x) for x in lists])).to(device), torch.from_numpy(np.concatenate(lists)).to(device)] = -2.
                if weight is not None: sc = sc+tau*weight.clamp(min=1.).log()[None]  # a kernel row stands for `weight` rows: its mass exp(score/tau) is multiplied by it
                if alive is not None: sc = sc.masked_fill(~alive[None], -2.)
                vals, rows = torch.topk(sc, KEEP, dim=1); au, lm, be, _ = eng.aggregate(vals, rows, tau); au_[g:g+B] = au.cpu().numpy(); lm_[g:g+B] = lm.cpu().numpy(); be_[g:g+B] = be.cpu().numpy()
                if support:  # the nearest rows that carry the first answer
                    hit = (eng.auth[rows] == au[:, :1, None]).any(-1) & (vals > -1.5) & (au[:, :1] >= 0); idx = torch.where(hit, ar, KEEP).sort(1).values[:, :SUP]; su_[g:g+B] = torch.where(idx < KEEP, rows.gather(1, idx.clamp(max=KEEP-1)), -1).cpu().numpy()
                if n > 20000 and (g//QB) % 1000 == 0: print(json.dumps(dict(swept=g, of=n, seconds=round(time.perf_counter()-t))), flush=True)
        return au_, lm_, be_, su_
    return bank, sweep


def stage_graph(a):
    from audit.address_panel import sources
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, (tctx, ttgt, tdp), (hctx, htgt, hdp) = sources(a); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']; off, ids = st['auth_off'], st['auth_ids']
    if a.limit: tctx, ttgt, tdp, hctx, htgt, hdp = tctx[:a.limit*STRIDE], ttgt[:a.limit*STRIDE], tdp[:a.limit*STRIDE], hctx[:a.limit], htgt[:a.limit], hdp[:a.limit]
    ctx = np.concatenate([tctx[::STRIDE], hctx]); tgt = np.concatenate([ttgt[::STRIDE], htgt]); dp = np.concatenate([tdp[::STRIDE], hdp]); nt = len(ttgt[::STRIDE])
    gpu_ready(a.output); take_lease('30', 'address-kernel-graph')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); bank, sweep = constellation(a, st, pool_uids, total, device); au, _, _, su = sweep(bank.places(pool_uids[np.maximum(ctx, 0)], ctx >= 0), dp, None, True)
    finally:
        release_lease()
    first = au[:, 0]; right = np.array([int(f) in ids[off[r]:off[r+1]] for f, r in zip(first, tgt)]); need(float((first >= 0).mean()) >= MIN_ANSWERED, 'KERNEL_NOTHING_TO_COMPARE')
    np.savez(a.output/'graph.npz', row=tgt, doc=dp, first=first, support=su, right=right, trained_on=np.arange(len(tgt)) < nt)
    rep = dict(schema=SCHEMA, stage='kernel-graph', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, embed=list(a.embed_pin), train=a.train_pin, store_rows=int(bank.S), stride=STRIDE, supporters=SUP,
               queries=dict(trained_on=int(nt), held_out=int(len(tgt)-nt)), answered=float((first >= 0).mean()), first_answer_is_the_row_s_own=dict(trained_on=float(right[:nt].mean()), held_out=float(right[nt:].mean())),
               distinct_supporters={str(m): int(len(np.unique(su[:, :m][su[:, :m] >= 0]))) for m in COVER}, file=file_sha(a.output/'graph.npz'), seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', rep), queries=rep['queries'], own=rep['first_answer_is_the_row_s_own'], distinct=rep['distinct_supporters'])), flush=True)


def stage_build(a):
    from audit.address_model import pinned
    from claims.process_conditions import write_committed
    began = time.perf_counter(); gr = pinned(a.graph, a.graph_pin, 'KERNEL_GRAPH_PIN'); need(gr['stage'] == 'kernel-graph' and gr['store'] == a.store_pin and file_sha(a.graph/'graph.npz') == gr['file'] and (a.limit or not gr['smoke']), 'KERNEL_GRAPH')
    pinned(a.store, a.store_pin, 'KERNEL_STORE_PIN'); st = np.load(a.store/'store.npz'); off, ids = st['auth_off'], st['auth_ids']; S = len(off)-1; need(S == gr['store_rows'] and int(np.diff(off).min()) >= 1, 'KERNEL_STORE'); sup = np.load(a.graph/'graph.npz')['support']
    cnt = np.bincount(sup[sup >= 0], minlength=S); rng = np.random.default_rng(SEEDK); fa = ids[off[:-1]]; perm = rng.permutation(S); o = perm[np.argsort(fa[perm], kind='stable')]; start = np.flatnonzero(np.r_[True, fa[o][1:] != fa[o][:-1]])
    by_auth = o[np.argsort(np.arange(S)-np.repeat(start, np.diff(np.r_[start, S])), kind='stable')]; rank = np.argsort(-np.where(sup >= 0, cnt[np.maximum(sup, 0)], -1), axis=1, kind='stable'); names, alive, weight, recs = [], [], [], []; per = np.diff(off); na = np.bincount(fa, minlength=int(ids.max())+1).astype(np.float64)
    for m in COVER:
        ch = np.take_along_axis(sup, rank[:, :m], 1); rows = np.unique(ch[ch >= 0]); n = len(rows)
        for role, sel in (('kernel', rows), ('authority', by_auth[:n]), ('random', rng.choice(S, n, replace=False))):
            al = np.zeros(S, dtype=bool); al[sel] = True; nm = f'cover{m}' if role == 'kernel' else f'{role}-at-cover{m}'; ka = np.bincount(fa[al], minlength=len(na)); reach = int(len(np.unique(ids[np.repeat(al, per)])))
            for cn, ww in (('', al.astype(np.float32)), ('-counted', np.where(al, na[fa]/np.maximum(ka[fa], 1), 0.).astype(np.float32))):  # counted: a kernel row stands for its share of the stored rows of its first authority
                names.append(nm+cn); alive.append(al); weight.append(ww); recs.append(dict(mask=nm+cn, cover=f'{m}{cn}', role=role, rows=int(n), share_of_store=n/S, rows_stood_for=float(ww.sum()/S), authorities_with_a_row=reach)); print(json.dumps(recs[-1]), flush=True)
    np.savez(a.output/'masks.npz', names=np.array(names), alive=np.stack(alive), weight=np.stack(weight))
    rep = dict(schema=SCHEMA, stage='kernel-build', complete=True, smoke=bool(a.limit), store=a.store_pin, graph=a.graph_pin, store_rows=int(S), authorities=int(len(np.unique(ids))), rows_that_support_a_query=int((cnt > 0).sum()), masks=recs,
               file=file_sha(a.output/'masks.npz'), seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', rep))), flush=True)


def stage_rows(a):
    from audit.address_panel import cohort, sources
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, _, _ = sources(a); z, G, events, cctx = cohort(a); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']; mr, names, alive, weight = masks(a); test = test_events(z, G, events)
    ctx_t = cctx[np.searchsorted(events, test)]; out = dict(event=test); gpu_ready(a.output); take_lease('30', 'address-kernel-rows')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); bank, sweep = constellation(a, st, pool_uids, total, device); cw = bank.places(ctx_t, ctx_t >= 0)
        for nm, al, ww in [('full', None, None)]+list(zip(names, alive, weight)):
            res = sweep(cw, None, None if al is None else torch.from_numpy(al).to(device), weight=None if al is None else torch.from_numpy(ww).to(device)); out.update({key('constellation', nm, p): v for p, v in zip(PARTS, res)}); print(json.dumps(dict(mask=nm, answered=float((res[0][:, 0] >= 0).mean()))), flush=True)
    finally:
        release_lease()
    np.savez(a.output/'kernel.npz', **out)
    rep = dict(schema=SCHEMA, stage='kernel-sense', senses=['constellation'], complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, masks=a.masks_pin, train=a.train_pin, test_events=int(len(test)), file=file_sha(a.output/'kernel.npz'),
               seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', rep))), flush=True)


def stage_bytes(a):
    from audit.address_continue import CTXS, MAXL, SEED as CSEED, Index, pack as cpack
    from audit.address_graph import LAST, SEED as GSEED, Walk, pack as gpack
    from audit.address_model import load_store, pinned, pool_paths, train_events
    from audit.address_panel import cohort
    from audit.checkable_cohort import Texts, citations
    from audit.citation_events import REUSE
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from claims.process_conditions import write_committed
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'KERNEL_EVENTS_PIN'); sr, st = load_store(a, a.events_pin); pool, vdir, _ = pool_paths(a.pool); corpus, *_ = prepare(ROOT); pool_uids = np.load(vdir/'uids.npy'); P = len(pool_uids)
    total = ev['data']['train_universe']+ev['data']['cohort_only_citations']; pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(P)
    mr, names, alive, weight = masks(a); z, G, events, _ = cohort(a); test = test_events(z, G, events); cases = np.load(a.checkable/'cases.npz'); po, ro = cases['prefix_offsets'], cases['reference_offsets']; texts = Texts(REUSE)
    lines = [c for c in (a.events/'vocabulary.txt').read_text(encoding='utf-8').split('\n') if c]; ids_of = {c: i for i, c in enumerate(lines)}
    seqs = [np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]]) for e in test for c in [int(z['case'][e])]]; need_u = np.unique(np.concatenate(seqs)); tx = dict(zip(need_u.tolist(), texts.take(need_u))); cited = {}
    for u, t in tx.items():
        got = [x for x in (ids_of.get(s) for s in dict.fromkeys(citations(t))) if x is not None]
        if got: cited[u] = got

    def recent(lists):  # authority lists, most recent first -> the last LAST distinct authorities (as audit/address_graph.py)
        out = []
        for l in lists:
            for x in l:
                if x not in out: out.append(x)
            if len(out) >= LAST: break
        return out[:LAST]
    trails = [recent(cited[x] for x in reversed(u.tolist()) if x in cited) for u in seqs]; ctxs = [[tx[int(u)] for u in s[-CTXS:]] for s in seqs]; _, tgt, dp = train_events(corpus, st, pool_of, st['docs'])
    ix = Index(corpus, st, pool_of, pool_uids, texts); print(json.dumps(dict(index=ix.stats)), flush=True); blen = np.array([len(t.encode('utf-8')) for t in ix.text], dtype=np.int64); out = dict(event=test); recs = []
    for nm, al, ww in [('full', None, None)]+list(zip(names, alive, weight)):
        keep = np.ones(len(tgt), dtype=bool) if al is None else al[tgt]; rng = np.random.default_rng(GSEED); walk = Walk(st, tgt[keep], dp[keep], total) if keep.any() else None
        if walk is not None and ww is not None: walk.w = ww[tgt[keep]].astype(np.float64)
        wa = gpack([walk.answer(t, -1, rng) if walk else [] for t in trails])
        if al is None: ix.alive = None; ix.weight = None; sent = np.unique(st['pool_row'])
        else:
            sent = np.unique(st['pool_row'][al]); ap = np.zeros(P+1, dtype=bool); ap[sent] = True; where = np.where(ix.row >= 0, ix.row, P); ix.alive = ap[where]; pw = np.zeros(P+1, dtype=np.float64); np.maximum.at(pw, st['pool_row'][al], ww[al]); ix.weight = pw[where]
        rng = np.random.default_rng(CSEED); ca = cpack([ix.lookup(c, -1, rng, ids_of) for c in ctxs]); out.update({key('association-walk', nm, p): v for p, v in zip(PARTS, wa)}); out.update({key('continuation', nm, p): v for p, v in zip(PARTS, ca)})
        recs.append(dict(mask=nm, citing_places_walked=int(keep.sum()), sentences_kept=int(len(sent)), sentence_bytes=int(blen[sent].sum()), walk_answered=float((wa[0][:, 0] >= 0).mean()), lookup_answered=float((ca[0][:, 0] >= 0).mean()))); print(json.dumps(recs[-1]), flush=True)
    np.savez(a.output/'kernel.npz', **out)
    rep = dict(schema=SCHEMA, stage='kernel-sense', senses=['association-walk', 'continuation'], complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, masks=a.masks_pin, test_events=int(len(test)), sizes=recs,
               lookup_reads=f'a citation only from a kernel sentence; it may match up to {MAXL} words before it', file=file_sha(a.output/'kernel.npz'), seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', rep))), flush=True)


def stage_gate(a):
    from audit.address_model import KERNEL_GATE, WA, pinned
    from audit.address_panel import sources
    from audit.address_whole import FEATS, SEEDW, answers, fit, load, rank, readings, stats, typed
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); S = load(a.sense, a.sense_pin, a, 'KERNEL_SENSE'); names = list(S); wr = pinned(a.whole, a.whole_pin, 'KERNEL_WHOLE_PIN'); mr, _, _, _ = masks(a); prov = {}; test = None
    need(wr['sense'] == 'whole-constellation' and wr['sense_reports'] == list(a.sense_pin) and file_sha(a.whole/'answers.npz') == wr['file'], 'KERNEL_WHOLE')
    for d, p in zip(a.kernel, a.kernel_pin):
        r = pinned(d, p, 'KERNEL_SENSE_LISTS_PIN'); need(r['stage'] == 'kernel-sense' and r['masks'] == a.masks_pin and r['store'] == a.store_pin and file_sha(d/'kernel.npz') == r['file'] and (a.limit or not r['smoke']), 'KERNEL_SENSE_LISTS')
        k = np.load(d/'kernel.npz'); test = k['event'] if test is None else test; need(np.array_equal(test, k['event']), 'KERNEL_TEST_EVENTS_DIFFER'); prov.update({s: k for s in r['senses']})
    need(set(prov) <= set(names), 'KERNEL_UNKNOWN_SENSE'); loose = [n for n in names if n not in prov]; ev, st, _, _, (_, htgt, _) = sources(a); off, ids = st['auth_off'], st['auth_ids']
    nh = min(len(f['hold_auth']) for fs in S.values() for f in fs if len(f['hold_auth'])); need(a.limit or nh == len(htgt), 'KERNEL_HELD_OUT_EVENTS'); htgt = htgt[:nh]; z = np.load(a.events/'events.npz'); toff, tids = z['target_offsets'], z['targets']; T = [set(tids[toff[e]:toff[e+1]].tolist()) for e in test]
    gpu_ready(a.output); take_lease('30', 'address-kernel-gate')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); g = lambda v: torch.from_numpy(v).to(device); hc, hx = readings([answers(S[n], n=nh) for n in names], device); sc = stats(hx); HX, HC = g(typed(hx, sc)), g(hc); HT = np.full((nh, WA), -2, dtype=np.int64)
        for j, r in enumerate(htgt): au = ids[off[r]:off[r+1]][:WA]; HT[j, :len(au)] = au
        hv = HC >= 0; m, _, _ = fit(HX, hv, (HC[:, :, None] == g(HT)[:, None, :]).any(2) & hv, list(range(len(names)*FEATS)), SEEDW+2); filed = {n: answers(S[n], test) for n in names}
        lists = lambda n, mask: tuple(prov[n][key(n, mask, p)] for p in PARTS) if n in prov else filed[n]

        def first(mask):  # the model's final first answer when every restricted sense reads only these rows
            cc, cx = readings([lists(n, mask) for n in names], device); return rank(m, g(typed(cx, sc)), g(cc) >= 0, g(cc))[0][:, 0]
        full = first('full'); wf = np.load(a.whole/'answers.npz'); same_as_file = float((wf['auth'][np.searchsorted(wf['event'], test), 0] == full).mean()); need(a.limit or same_as_file >= REPRODUCE, f'KERNEL_WHOLE_NOT_REPRODUCED_{same_as_file:.4f}')
        ans = full >= 0; need(float(ans.mean()) >= MIN_ANSWERED, 'KERNEL_NOTHING_TO_COMPARE'); right = lambda x: float(np.mean([int(v) in t for v, t in zip(x, T)])); recs = []; accepted = None; ok_ = np.array([int(v) in t for v, t in zip(full, T)])
        repro = {n: float((prov[n][key(n, 'full', 'auth')][:, 0] == filed[n][0][:, 0]).mean()) for n in prov}; by = {r['mask']: r for r in mr['masks']}
        for cv in sorted({r['cover'] for r in mr['masks']}, key=lambda c: (c.endswith('counted'), c)):
            nm = {r['role']: r['mask'] for r in mr['masks'] if r['cover'] == cv}; f = {role: first(mk) for role, mk in nm.items()}; same = {role: float((v == full)[ans].mean()) for role, v in f.items()}
            verdict = 'NOT_ACCEPTED' if same['kernel'] < KERNEL_GATE else 'UNDERPOWERED' if same['random'] >= KERNEL_GATE else 'PARTIAL' if loose else 'ACCEPTED'
            recs.append(dict(by[nm['kernel']], first_answer_recall=same['kernel'], authority_rows_first_answer_recall=same['authority'], random_rows_first_answer_recall=same['random'], first_answer_right=dict(whole_store=right(full), **{role: right(v) for role, v in f.items()}), agreement_where_whole_store_is_right_diagnostic_not_the_gate={role: float((v == full)[ok_].mean()) for role, v in f.items()},
                             sense_first_answer_same={n: float((prov[n][key(n, nm['kernel'], 'auth')][:, 0] == prov[n][key(n, 'full', 'auth')][:, 0]).mean()) for n in prov}, verdict=verdict))
            if verdict == 'ACCEPTED' and accepted is None: accepted = recs[-1]
            print(json.dumps(recs[-1]), flush=True)
    finally:
        release_lease()
    rep = dict(schema=SCHEMA, stage='kernel-gate', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, masks=a.masks_pin, sense_lists=list(a.kernel_pin), whole=a.whole_pin, sense_reports=list(a.sense_pin), gate=KERNEL_GATE, test_events=int(len(test)),
               compared_events=int(ans.sum()), senses_restricted=sorted(prov), senses_reading_the_whole_store=loose, whole_store_lists_same_as_sense_files=repro, final_first_answer_same_as_whole_file=same_as_file, accepted=accepted is not None, kernel=accepted, sizes=recs,
               answers_kernel_first=False, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', rep), accepted=rep['accepted'], loose=loose, sizes=[(r['mask'], r['rows'], r['first_answer_recall'], r['authority_rows_first_answer_recall'], r['random_rows_first_answer_recall'], r['verdict']) for r in recs])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('graph', 'build', 'rows', 'bytes', 'gate'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path); p.add_argument('--events-pin'); p.add_argument('--pool', type=Path); p.add_argument('--checkable', type=Path); p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True)
    p.add_argument('--embed', type=Path, action='append'); p.add_argument('--embed-pin', action='append'); p.add_argument('--train', type=Path); p.add_argument('--train-pin'); p.add_argument('--graph', type=Path); p.add_argument('--graph-pin')
    p.add_argument('--masks', type=Path); p.add_argument('--masks-pin'); p.add_argument('--kernel', type=Path, action='append'); p.add_argument('--kernel-pin', action='append'); p.add_argument('--whole', type=Path); p.add_argument('--whole-pin')
    p.add_argument('--sense', type=Path, action='append'); p.add_argument('--sense-pin', action='append'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'KERNEL_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(graph=stage_graph, build=stage_build, rows=stage_rows, bytes=stage_bytes, gate=stage_gate)[a.stage](a)


if __name__ == '__main__':
    main()
