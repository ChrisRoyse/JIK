"""Oracle-query ceiling for the #30 next-citation task: is the gap in the senses or in the predictor?

Written 2026-11-11 after citation-head-to-head-v1 (d882eeba...): on new query events the MNLM's recall@1 was
1.36% against 17.95% for the matched token LM and 2.86% for TF-IDF over the same real citing sentences. The
predictor is removed here. The query is a frozen-lens reading itself, taken from the native bank exactly as the
pool's rows were (audit/full_snap_pool.vectors; a multi-window sentence is its window mean, re-normalised), and
the pick is the head-to-head's own: all citing pool rows (no region), distance sum_n w_n ||x_n - q_n||^2 on the
int8 index copy with the snap's weights, citations of the nearest rows at first appearance, ten kept.
Queries, per new query event (the head-to-head's primary population, the same events):
  next       the TRUE next sentence's own six readings: what a perfect predictor of the next constellation would
             pass to the pick. Reported twice: any row, and with the pool row of byte-identical text removed
             (next_excl), so the ceiling is not a copy of the sentence itself. next_excl is the reading of record.
  prev1      the six readings of the last context sentence: the senses' own view of the context, no predictor.
  prev3      per sense, the re-normalised mean of the last three context sentences' readings.
Per sense, for each query: recall@1 with that sense removed from the pick, and with it picking alone.
Lexical counterpart (planted positive for the pool; CPU): TF-IDF as audit/citation_tfidf.py with the true next
sentence as the query, identical-text row removed (tfidf_next_excl). It shows what the pool yields to a perfect
lexical query; the citation string itself is in that query, so it is a ceiling and not a system.
Verdict (fixed before the run; 95% case-cluster intervals, BOOT/BOOT_SEED of the head-to-head; MATCHED = the
matched token LM's chosen answers, TFIDF = the context TF-IDF answers, both from the persisted head-to-head inputs):
  PREDICTOR_IS_THE_GAP  recall@1(next_excl) - recall@1(MATCHED) has lower bound > 0: with the right next
                        constellation the six senses and the real-atom pick beat the token LM, so the predictor
                        (its size, objective, region step) is what loses.
  SENSES_ARE_THE_GAP    that difference has upper bound < 0: even a perfect next-constellation predictor loses on
                        these six senses; the panel lacks a sense that reads authority identity.
  UNRESOLVED            otherwise.
Also read: recall@10(prev1 or prev3) - recall@10(TFIDF), the senses against words on the same context.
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

SCHEMA = 'citation-oracle-v1'
QUERIES, TOP, KEEP, WORDS, CHUNK = ('next', 'next_excl', 'prev1', 'prev3'), 10, 48, 300, 256
CODE = ('audit/citation_oracle.py', 'audit/citation_mnlm.py', 'audit/citation_head_to_head.py', 'audit/citation_scored.py', 'audit/citation_events.py', 'audit/full_snap_pool.py')


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


def readings(reader, roster, uids):
    """uid -> per-sense unit reading (window mean, re-normalised), read as full_snap_pool.vectors reads the pool's rows."""
    from audit.full_snap_pool import SHARD
    uids = np.unique(uids); out = np.empty((len(roster), len(uids), 768), dtype=np.float32); starts = uids//SHARD*SHARD; multi = 0
    for i, name in enumerate(roster):
        for start in np.unique(starts):
            m = starts == start; us = uids[m]; d = reader.descriptor(name, int(start)); off = d['offsets']; lo, hi = off[us-start], off[us-start+1]
            v = np.load(d['root']/'vectors.npy', mmap_mode='r', allow_pickle=False); need(bool((hi > lo).all()), 'CITE_ORACLE_NO_WINDOW')
            block = np.stack([np.asarray(v[a:b], dtype=np.float64).mean(0) for a, b in zip(lo, hi)]); v._mmap.close(); reader.data.native.descriptor_fresh(d)
            if i == 0: multi += int(((hi-lo) > 1).sum())
            out[i, m] = (block/np.linalg.norm(block, axis=1, keepdims=True)).astype(np.float32)
    need(bool(np.isfinite(out).all()), 'CITE_ORACLE_NONFINITE'); return uids, out, multi


def main():
    from audit.checkable_cohort import Texts
    from audit.citation_events import REUSE
    from audit.citation_head_to_head import Clusters
    from audit.citation_mnlm import Citing
    from audit.citation_scored import groups
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--h2h', type=Path, required=True); p.add_argument('--h2h-pin', required=True); p.add_argument('--events', type=Path, required=True)
    p.add_argument('--checkable', type=Path, required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--features', type=Path, required=True)
    p.add_argument('--matched', type=Path, required=True); p.add_argument('--tfidf', type=Path, required=True); p.add_argument('--mnlm', type=Path, required=True)
    p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'CITE_ORACLE_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    h2h = pinned(a.h2h, a.h2h_pin, 'CITE_ORACLE_H2H_PIN'); ev = pinned(a.events, h2h['events'], 'CITE_ORACLE_EVENTS_PIN')
    for n, d in (('matched', a.matched), ('tfidf', a.tfidf), ('mnlm', a.mnlm)): pinned(d, h2h['systems'][n], 'CITE_ORACLE_SYSTEM_PIN')
    fr = pinned(a.features, json.loads((a.mnlm/'report.json').read_bytes())['features'], 'CITE_ORACLE_FEATURES_PIN'); roster = tuple(fr['roster'])
    need(file_sha(a.checkable/'report.json') == ev['checkable'], 'CITE_ORACLE_CHECKABLE')
    z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); pc = np.load(a.events/'pool-citing.npz')
    w = [float(x) for x in np.load(a.features/'features.npz')['weights']]; events = groups(z)['query_new']
    if a.limit: events = events[:a.limit]
    E = len(events); po, ro = cases['prefix_offsets'], cases['reference_offsets']; case = z['case'][events]; index = z['index'][events]; target_uid = z['uid'][events]
    ctx = np.full((E, 3), -1, dtype=np.int64)
    for i in range(E):
        c = int(case[i]); s = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(index[i])]])[-3:]; ctx[i, 3-len(s):] = s
    need(bool((ctx[:, 2] >= 0).all()), 'CITE_ORACLE_EMPTY_CONTEXT')
    # ---- lexical counterpart: TF-IDF with the true next sentence as the query (CPU, before the lease)
    from sklearn.feature_extraction.text import TfidfVectorizer
    pool = json.loads(Path(json.loads((a.pool/'report.json').read_bytes())['pool']['path']).read_bytes())
    row_uids = np.load(Path(pool['vectors']['path'])/'uids.npy')[pc['rows']]; off, ids = pc['offsets'], pc['citations']; texts = Texts(REUSE); t = time.perf_counter()
    rows_text = []
    for k in range(0, len(row_uids), 1 << 18): rows_text.extend(texts.take(row_uids[k:k+(1 << 18)]))
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, dtype=np.float32); XT = vec.fit_transform(rows_text).T.tocsr(); del rows_text
    Q = vec.transform(texts.take(target_uid)).tocsr(); row_of = {int(u): r for r, u in enumerate(row_uids)}; own = np.array([row_of.get(int(u), -1) for u in target_uid])
    lex = np.full((E, TOP), -1, dtype=np.int64)
    for g in range(0, E, CHUNK):
        S = (Q[g:g+CHUNK] @ XT).toarray(); m = own[g:g+CHUNK] >= 0; S[np.flatnonzero(m), own[g:g+CHUNK][m]] = -1.
        part = np.argpartition(-S, KEEP, axis=1)[:, :KEEP]; val = np.take_along_axis(S, part, 1); o = np.argsort(-val, axis=1, kind='stable'); part = np.take_along_axis(part, o, 1); val = np.take_along_axis(val, o, 1)
        for j in range(len(part)):
            got = list(dict.fromkeys(x for r, v in zip(part[j], val[j]) if v > 0 for x in ids[off[r]:off[r+1]].tolist()))[:TOP]; lex[g+j, :len(got)] = got
    lex_seconds = time.perf_counter()-t; del XT, Q
    # ---- frozen readings from the native bank
    t = time.perf_counter(); corpus, *_ = prepare(ROOT); need(tuple(corpus.cache.roster) == roster, 'CITE_ORACLE_ROSTER')
    need_uids = np.unique(np.concatenate([target_uid, ctx[ctx >= 0]])); got_uids, X, multi = readings(corpus.reader, roster, need_uids); at = lambda u: np.searchsorted(got_uids, u)
    read_seconds = time.perf_counter()-t
    gpu_ready(a.output); take_lease('30', 'citation-oracle')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); cp = Citing(a.events, ev, a.pool, roster, device); K = len(roster); R = len(cp.rows)
        need(np.array_equal(cp.uids, row_uids), 'CITE_ORACLE_ROWS')
        # control: a pool row's own reading, read this way, must find itself (distance to its int8 copy is the smallest)
        probe = np.random.default_rng(0).choice(R, 64, replace=False); _, PX, _ = readings(corpus.reader, roster, cp.uids[probe]); order = np.argsort(cp.uids[probe])
        with torch.no_grad(): self_hit = int((cp.distances(0, R, torch.from_numpy(PX).permute(1, 0, 2).to(device), w).sum(0).argmin(1).cpu().numpy() == probe[order]).sum())
        need(self_hit >= 62, f'CITE_ORACLE_SELF_RETRIEVAL_{self_hit}')
        Xn = X[:, at(target_uid)]; X1 = X[:, at(ctx[:, 2])]; X3 = np.zeros_like(X1); cnt = np.zeros(E)
        for j in range(3):
            m = ctx[:, j] >= 0; X3[:, m] += X[:, at(ctx[m, j])]; cnt += m
        X3 /= np.linalg.norm(X3, axis=2, keepdims=True)
        qs = dict(next=Xn, next_excl=Xn, prev1=X1, prev3=X3); top = np.full((len(QUERIES), E, TOP), -1, dtype=np.int64); loso = np.full((len(QUERIES), E, 2*K), -1, dtype=np.int64)
        size = max(1, (1 << 24)//R); t = time.perf_counter()
        with torch.no_grad():
            for v, name in enumerate(QUERIES):
                for g in range(0, E, size):
                    q = torch.from_numpy(qs[name][:, g:g+size]).permute(1, 0, 2).to(device); d = cp.distances(0, R, q, w)
                    if name == 'next_excl':
                        o = own[g:g+size]; m = np.flatnonzero(o >= 0)
                        if len(m): d[:, torch.as_tensor(m, device=device), torch.as_tensor(o[m], device=device)] = float('inf')
                    total = d.sum(0); _, order = torch.topk(total, KEEP, dim=1, largest=False); flat = cp.cites[order].flatten(1).cpu().numpy()
                    for j in range(len(flat)):
                        got = list(dict.fromkeys(x for x in flat[j].tolist() if x >= 0))[:TOP]; top[v, g+j, :len(got)] = got
                    blind = torch.nan_to_num(total[None]-d, nan=float('inf')).argmin(2); alone = d.argmin(2)
                    loso[v, g:g+size, :K] = cp.cites[blind, 0].T.cpu().numpy(); loso[v, g:g+size, K:] = cp.cites[alone, 0].T.cpu().numpy()
                print(json.dumps(dict(query=name, seconds=round(time.perf_counter()-t))), flush=True)
        gpu_seconds = time.perf_counter()-t
    finally:
        release_lease()
    # ---- scoring against the head-to-head's persisted answers
    toff, tids = z['target_offsets'], z['targets']; tmax = int(np.diff(toff).max()); T = np.full((len(z['case']), tmax), -2, dtype=np.int64)
    for j in range(tmax):
        m = np.diff(toff) > j; T[m, j] = tids[toff[:-1][m]+j]
    Te = T[events]; cl = Clusters(case)

    def hits(tp):
        h = (tp[:, :, None] == Te[:, None, :]).any(2) & (tp >= 0); return h[:, 0].astype(float), h.any(1).astype(float)

    def persisted(d, n):
        s = np.load(d/'answers.npz'); variants = [str(x) for x in s['variants']]; v = variants.index(h2h['selection'][n]['chosen'])
        where = np.full(len(z['case']), -1, dtype=np.int64); where[s['event']] = np.arange(len(s['event'])); return hits(s['top'][v][where[events]].astype(np.int64))
    ref = {n: persisted(d, n) for n, d in (('matched', a.matched), ('tfidf', a.tfidf), ('mnlm', a.mnlm))}
    if not a.limit:
        for n in ref: need(abs(ref[n][0].mean()-h2h['results'][n]['r1']['value']) < 1e-12, 'CITE_ORACLE_REFERENCE_NOT_REPRODUCED')
    res = {}; per = {}
    for v, name in enumerate(QUERIES):
        r1, r10 = hits(top[v]); per[name] = (r1, r10); senses = {}
        for i, s in enumerate(roster):
            b = ((loso[v][:, i:i+1] == Te).any(1) & (loso[v][:, i] >= 0)).astype(float); al = ((loso[v][:, K+i:K+i+1] == Te).any(1) & (loso[v][:, K+i] >= 0)).astype(float)
            senses[s] = dict(alone_recall_at_1=cl.mean(al), full_minus_blinded=cl.mean(r1-b))
        res[name] = dict(recall_at_1=cl.mean(r1), recall_at_10=cl.mean(r10), minus_matched_recall_at_1=cl.mean(r1-ref['matched'][0]), minus_matched_recall_at_10=cl.mean(r10-ref['matched'][1]),
                         minus_tfidf_recall_at_1=cl.mean(r1-ref['tfidf'][0]), minus_tfidf_recall_at_10=cl.mean(r10-ref['tfidf'][1]),
                         minus_mnlm_recall_at_1=cl.mean(r1-ref['mnlm'][0]), minus_mnlm_recall_at_10=cl.mean(r10-ref['mnlm'][1]), senses=senses)
    l1, l10 = hits(lex); res['tfidf_next_excl'] = dict(recall_at_1=cl.mean(l1), recall_at_10=cl.mean(l10), minus_next_excl_recall_at_1=cl.mean(l1-per['next_excl'][0]))
    d = res['next_excl']['minus_matched_recall_at_1']['ci']
    verdict = 'SMOKE' if a.limit else 'PREDICTOR_IS_THE_GAP' if d[0] > 0 else 'SENSES_ARE_THE_GAP' if d[1] < 0 else 'UNRESOLVED'
    with (a.output/'answers.npz').open('xb') as f: np.savez(f, event=events, top=top, loso=loso, lexical_next_excl=lex, variants=np.array(QUERIES))
    report = dict(schema=SCHEMA, complete=True, smoke=bool(a.limit), head_to_head=a.h2h_pin, events=h2h['events'], roster=roster, events_done=E, citing_rows=R,
                  multi_window_sentences=multi, sentences_read=int(len(got_uids)), target_text_in_pool=int((own >= 0).sum()),
                  controls=dict(self_retrieval=f'{self_hit}/64 pool rows found by their own native reading'),
                  reference=dict(matched=ref['matched'][0].mean(), tfidf=ref['tfidf'][0].mean(), mnlm=ref['mnlm'][0].mean()), results=res, verdict=verdict,
                  answers=file_sha(a.output/'answers.npz'), seconds=dict(lexical=lex_seconds, read=read_seconds, gpu=gpu_seconds, total=time.perf_counter()-began),
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, verdict=verdict, recall_at_1={k: v['recall_at_1']['value'] for k, v in res.items()},
                          recall_at_10={k: v['recall_at_10']['value'] for k, v in res.items()}, reference=report['reference'])), flush=True)


if __name__ == '__main__':
    main()
