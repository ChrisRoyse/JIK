"""Continuation sense for the address model (#30): a lexical-family sense over the bytes of memory.

Operator, 2026-11-11: a sense is any frozen instrument over an atom's bytes or attested associations, lexical family
included, and search is the model's memory. This sense is the needle lookup:

  the last words of the context are looked up, exactly, in the stored TRAIN documents (word 4-grams, the match then
  extended backwards up to MAXL words, across sentence breaks, never across documents); the answer is the citation that
  the stored bytes hold right after the matched place (rest of that stored sentence plus the next one, first TAIL
  characters). An authority's mass is the sum of squared match lengths of the places that continue with it.

Nothing is trained and no parameter exists. The own document of a held-out TRAIN event is never matched. Its score is
the longest match in words plus the share of the looked-up mass that agrees; the absolute cutoff is calibrated in the run
stage on held-out TRAIN like every other sense's. Found on the development sample (never a query event): the matched token
model's confident answers are citations cut in two by a sentence break.

One stage: reads the store, builds the index in memory, answers held-out TRAIN, development and query events, and writes
continuation.npz. It reports recall only for held-out TRAIN and development; query events are answered, not scored.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from text.constellation_corpus import file_sha, need
from audit.address_model import A, C, HOLD, WA, load_store, pinned, pool_paths, train_events

SCHEMA = 'address-continuation-v1'
WORD = re.compile(r'[A-Za-z0-9]+')
KG, MAXL, CAND, SAMPLE, TAIL, CTXS, SEED = 4, 16, 32, 20000, 240, 3, 20261114
MIX = np.uint64(0x9E3779B97F4A7C15)


def word_hash(w):
    return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), 'little') | 1


def tokens(texts):
    """-> words per text (int32) and every word's 64-bit hash, in order."""
    words = [[m.lower() for m in WORD.findall(t)] for t in texts]; n = np.array([len(w) for w in words], dtype=np.int32)
    flat = np.array([x for w in words for x in w]+[''], dtype=object)[:-1]
    if not len(flat): return n, np.zeros(0, dtype=np.uint64)
    uq, inv = np.unique(flat.astype(str), return_inverse=True); return n, np.array([word_hash(u) for u in uq], dtype=np.uint64)[inv]


def keys(tok):
    """Key of the KG words ending at each place (the first KG-1 places get 0)."""
    k = np.zeros(len(tok), dtype=np.uint64); acc = tok[:len(tok)-KG+1].copy()
    for j in range(1, KG): acc = acc*MIX+tok[j:len(tok)-KG+1+j]
    k[KG-1:] = acc; return k


class Index:
    def __init__(self, corpus, st, pool_of, pool_uids, texts):
        from joblib import Parallel, delayed
        t = time.perf_counter(); P = len(pool_uids); self.text = []
        for g in range(0, P, 1 << 18): self.text.extend(texts.take(pool_uids[g:g+(1 << 18)]))
        parts = Parallel(n_jobs=24)(delayed(tokens)(self.text[g:g+20000]) for g in range(0, P, 20000)); n = np.concatenate([p[0] for p in parts]); ptok = np.concatenate([p[1] for p in parts]); del parts
        poff = np.zeros(P+1, dtype=np.int64); poff[1:] = np.cumsum(n); mapping = corpus.source.mapping; rows, docs = [], []
        for j, d in enumerate(st['docs']):
            row = corpus.rows[d]; r = pool_of[np.asarray(mapping[int(row['start']):int(row['stop'])], dtype=np.int64)]; r = r[r >= 0]; rows.append(r); rows.append(np.array([-1])); docs.append(np.full(len(r)+1, j, dtype=np.int32))
        self.row = np.concatenate(rows); self.doc = np.concatenate(docs); real = self.row >= 0; L = np.where(real, n[np.maximum(self.row, 0)], 1).astype(np.int64)  # a one-word wall after every document
        self.first = np.zeros(len(L)+1, dtype=np.int64); self.first[1:] = np.cumsum(L); N = int(self.first[-1]); self.sent = np.repeat(np.arange(len(L), dtype=np.int32), L)
        src = np.repeat(np.where(real, poff[np.maximum(self.row, 0)], 0)-self.first[:-1], L)+np.arange(N); self.tok = np.where(np.repeat(real, L), ptok[np.clip(src, 0, len(ptok)-1)], np.uint64(0)); del src
        k = keys(self.tok); self.order = np.argsort(k, kind='stable'); self.keys = k[self.order]; self.cache = {}; self.alive = None; self.weight = None  # alive: per stored sentence, set by audit/address_kernel.py; a citation is then read only from a kernel sentence
        self.stats = dict(pool_sentences=P, document_sentences=int(real.sum()), words=N, seconds=round(time.perf_counter()-t))

    def hash(self, w):
        h = self.cache.get(w)
        if h is None: h = self.cache[w] = word_hash(w)
        return h

    def lookup(self, context, own, rng, ids_of):
        """context: the last sentences' texts -> [(authority, mass, longest match, share)] by mass, at most A."""
        from audit.checkable_cohort import citations
        words = [m.lower() for t in context for m in WORD.findall(t)][-MAXL:]
        if len(words) < KG: return []
        nd = np.array([self.hash(w) for w in words], dtype=np.uint64); key = keys(nd)[-1]; lo, hi = np.searchsorted(self.keys, key, 'left'), np.searchsorted(self.keys, key, 'right')
        if hi <= lo: return []
        cand = self.order[lo:hi] if hi-lo <= SAMPLE else self.order[lo+np.sort(rng.choice(hi-lo, SAMPLE, replace=False))]
        ok = (self.tok[cand] == nd[-1]) & (self.tok[cand-KG+1] == nd[-KG])  # a real match, not a key collision
        if own >= 0: ok &= self.doc[self.sent[cand]] != own
        al = self.alive
        if al is not None: ok &= al[self.sent[cand]] | al[self.sent[cand]+1]  # the wall after every document keeps sent+1 in range
        cand = cand[ok]
        if not len(cand): return []
        m = np.full(len(cand), KG, dtype=np.int64); live = np.ones(len(cand), dtype=bool)
        for l in range(KG, len(nd)):
            live &= (cand-l >= 0); live[live] = self.tok[cand[live]-l] == nd[-1-l]; m += live
            if not live.any(): break
        o = np.argsort(-m, kind='stable')[:CAND]; mass, longest = {}, {}; total = 0.
        for p, ml in zip(cand[o].tolist(), m[o].tolist()):
            s = int(self.sent[p]); text = self.text[self.row[s]]; wi = p-int(self.first[s]); end = -1
            for j, mt in enumerate(WORD.finditer(text)):
                if j == wi: end = mt.end(); break
            if end < 0: continue
            nxt = self.text[self.row[s+1]] if self.row[s+1] >= 0 else ''; head = text[end:]
            if al is not None: head = head if al[s] else ' '*len(head); nxt = nxt if al[s+1] else ''  # a sentence outside the kernel is blank; the window keeps its place
            got = dict.fromkeys(x for x in (ids_of.get(c) for c in citations((head+' '+nxt)[:TAIL])) if x is not None); wt = 1. if self.weight is None else max(self.weight[s], self.weight[s+1], 1.); total += ml*ml*wt  # a kernel sentence stands for `weight` stored places
            for a in list(got)[:WA]: mass[a] = mass.get(a, 0.)+ml*ml*wt; longest[a] = max(longest.get(a, 0), ml)
        return [(a, v, longest[a], v/total) for a, v in sorted(mass.items(), key=lambda t: (-t[1], t[0]))[:A]]


def pack(results):
    E = len(results); auth = np.full((E, A), -1, dtype=np.int32); lmass = np.full((E, A), -1e9, dtype=np.float32); best = np.full((E, A), -2., dtype=np.float32)
    for e, r in enumerate(results):
        for j, (a, v, ln, share) in enumerate(r): auth[e, j] = a; lmass[e, j] = math.log(v); best[e, j] = ln+share
    return auth, lmass, best


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True); p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--limit', type=int, default=0); p.add_argument('--fresh', action='store_true', help='answer only the development new events outside the seeded sample')
    a = p.parse_args(); need(not a.output.exists(), 'CONTINUE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    from audit.checkable_cohort import Texts
    from audit.citation_events import REUSE
    from audit.citation_scored import groups
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from claims.process_conditions import write_committed
    from model.legal_complete_answer_plan import SIDES
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'CONTINUE_EVENTS_PIN'); sr, st = load_store(a, a.events_pin); pool, vdir, _ = pool_paths(a.pool); corpus, *_ = prepare(ROOT)
    pool_uids = np.load(vdir/'uids.npy'); P = len(pool_uids); pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(P)
    lines = [c for c in (a.events/'vocabulary.txt').read_text(encoding='utf-8').split('\n') if c]; ids_of = {c: i for i, c in enumerate(lines)}; texts = Texts(REUSE)
    if a.limit: st = dict(st); keep = a.limit*20; st['docs'] = st['docs'][:keep]
    ix = Index(corpus, st, pool_of, pool_uids, texts); print(json.dumps(dict(index=ix.stats)), flush=True)
    order = np.random.default_rng(ORDER_SEED).permutation(np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))); hold_docs = order[-HOLD:]; full = dict(np.load(a.store/'store.npz')); hctx, htgt, hdp = train_events(corpus, full, pool_of, hold_docs)
    z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); G = groups(z); events = np.sort(np.concatenate([G['development_new'], G['query_new'], G['query_repeat']])); toff, tids = z['target_offsets'], z['targets']
    nh = len(htgt)
    if a.fresh: events = groups(z, True)['query_new']; nh = 0
    if a.limit: events = G['development_new'][:a.limit]; nh = a.limit
    rng = np.random.default_rng(SEED); t = time.perf_counter(); res_h = []
    for e in range(nh):
        r = hctx[e]; r = r[r >= 0][-CTXS:]; own = int(hdp[e]) if hdp[e] < len(st['docs']) else -2; res_h.append(ix.lookup([ix.text[x] for x in r], own, rng, ids_of))
    print(json.dumps(dict(held_out_events=nh, seconds=round(time.perf_counter()-t))), flush=True)
    po, ro = cases['prefix_offsets'], cases['reference_offsets']; ctx = []
    for e in events:
        c = int(z['case'][e]); ctx.append(np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]])[-CTXS:])
    cu = np.unique(np.concatenate(ctx)); ct = dict(zip(cu.tolist(), texts.take(cu))); t = time.perf_counter(); res_e = [ix.lookup([ct[int(u)] for u in c_], -1, rng, ids_of) for c_ in ctx]
    print(json.dumps(dict(cohort_events=len(events), seconds=round(time.perf_counter()-t))), flush=True)
    ha, hl, hb = pack(res_h); ea, el, eb = pack(res_e); off, ids = full['auth_off'], full['auth_ids']
    with (a.output/'continuation.npz').open('xb') as f: np.savez(f, hold_auth=ha, hold_lmass=hl, hold_best=hb, event=events, auth=ea, lmass=el, best=eb)

    def read(auth, best, targets):
        ans = auth[:, 0] >= 0; r1 = np.array([ans[i] and int(auth[i, 0]) in targets[i] for i in range(len(auth))]); r10 = np.array([bool(set(auth[i, :10].tolist()) & targets[i]) for i in range(len(auth))])
        by = {str(k): dict(events=int(m.sum()), right=float(r1[m].mean())) for k in range(KG, MAXL+1) for m in [ans & (np.floor(best[:, 0]) == k)] if m.any()}
        return dict(events=int(len(auth)), answered=float(ans.mean()), recall_at_1=float(r1.mean()), recall_at_10=float(r10.mean()), right_when_answering=float(r1[ans].mean()) if ans.any() else None, by_longest_match=by)
    dev = np.isin(events, G['development_new']); held = read(ha, hb, [set(ids[off[htgt[e]]:off[htgt[e]+1]].tolist()) for e in range(nh)]) if nh else None; devr = read(ea[dev], eb[dev], [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]) if dev.any() else None
    report = dict(schema=SCHEMA, stage='continuation', complete=True, smoke=bool(a.limit), fresh=bool(a.fresh), events=a.events_pin, store=a.store_pin, index=ix.stats, constants=dict(words_in_key=KG, longest_match=MAXL, places_read=CAND, places_sampled=SAMPLE, tail_characters=TAIL, context_sentences=CTXS),
                  held_out_train=held, development_new=devr, query_events=dict(answered_not_scored=int((~dev).sum()), answered=float((ea[~dev][:, 0] >= 0).mean()) if (~dev).any() else None), file=file_sha(a.output/'continuation.npz'),
                  trained_parameters=0, seconds=time.perf_counter()-began, code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in ('audit/address_continue.py', 'audit/address_model.py', 'audit/checkable_cohort.py')}, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, held_out_train=held, development_new=devr)), flush=True)


if __name__ == '__main__':
    main()
