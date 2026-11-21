"""Two follow-up readings of the #30 citation head-to-head (CPU; reads no model). Written 2026-11-12, after
citation-head-to-head-v5 (claim_supported true) and before either reading was made.

stage overlap   How much of each cohort document is also held by ONE stored TRAIN document. A document is its
                words in order (prefix and reference sentences); a shingle is SH consecutive words. Shingles held
                at more than COMMON stored places are boilerplate and are left out of both sides of the share.
                share_one = the largest number of the case's shingles held by a single TRAIN document / the
                case's shingles; share_any = the share held by any TRAIN document. Nothing here reads an answer.
stage score     The scorer's own readings (same calibration rule, same case-cluster resamples, same chosen
                readouts, taken from the pinned head-to-head report) on subsets of the events:
                  all                 every event of the population;
                  share_one < 0.5     near-duplicate documents removed (the reading asked for);
                  share_one < 0.2, share_one < 0.1    stricter cuts, to show the trend, not to pick one;
                  share_one >= 0.5    the removed documents, apart.
                Calibration is fitted as in the scorer, on the whole population, cross-fitted by case fold; a
                subset only chooses which events are summed. Without --fresh the population is the query new
                events and the 'all' row must reproduce the pinned report (STRATA_REPRODUCTION). With --fresh
                the population is the development new events outside the seeded sample, answered by no system
                before 2026-11-12 (audit/citation_scored.py); their documents were seen through the sample.
A subset's claim holds iff H1 holds against both token arms on that subset, as in the scorer.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'citation-strata-v1'
SH, COMMON, CUTS = 8, 2000, (.5, .2, .1)
CODE = ('audit/citation_strata.py', 'audit/citation_head_to_head.py', 'audit/citation_scored.py', 'audit/address_continue.py')


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


def shingles(tok):
    """Key of the SH words starting at each place; places whose window holds a wall (0) are dropped by the caller."""
    from audit.address_continue import MIX
    acc = tok[:len(tok)-SH+1].copy()
    for j in range(1, SH): acc = acc*MIX+tok[j:len(tok)-SH+1+j]
    return acc


def stage_overlap(a):
    import audit.address_continue as ac
    from audit.address_model import pool_paths
    from audit.checkable_cohort import Texts
    from audit.citation_events import REUSE
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'STRATA_EVENTS_PIN'); sr = pinned(a.store, a.store_pin, 'STRATA_STORE_PIN'); need(sr['events'] == a.events_pin, 'STRATA_STORE')
    st = dict(np.load(a.store/'store.npz')); pool, vdir, _ = pool_paths(a.pool); corpus, *_ = prepare(ROOT); pool_uids = np.load(vdir/'uids.npy')
    pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(len(pool_uids)); texts = Texts(REUSE)
    ix = ac.Index(corpus, st, pool_of, pool_uids, texts); tok = ix.tok; wall = np.concatenate([[0], np.cumsum(tok == 0)]); k = shingles(tok); ok = wall[SH:] == wall[:-SH]; place = np.flatnonzero(ok)
    k = k[ok]; o = np.argsort(k, kind='stable'); keys = k[o]; kdoc = ix.doc[ix.sent[place[o]]]; ND = len(st['docs']); del k, o, place
    z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); po, ro = cases['prefix_offsets'], cases['reference_offsets']; cs = np.unique(z['case'])
    n_sh = np.zeros(len(cs), dtype=np.int64); one = np.zeros(len(cs)); anyv = np.zeros(len(cs)); best = np.full(len(cs), -1, dtype=np.int64); common = np.zeros(len(cs), dtype=np.int64)
    for i, c in enumerate(cs):
        u = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c+1]]]); words = [m.lower() for t in texts.take(u) for m in ac.WORD.findall(t)]
        if len(words) < SH: continue
        q = np.unique(shingles(np.array([ix.hash(w) for w in words], dtype=np.uint64))); lo = np.searchsorted(keys, q, 'left'); hi = np.searchsorted(keys, q, 'right'); rare = hi-lo <= COMMON
        common[i] = int((~rare).sum()); q, lo, hi = q[rare], lo[rare], hi[rare]; n_sh[i] = len(q)
        if not len(q): continue
        anyv[i] = float((hi > lo).mean()); n = hi-lo
        if not n.sum(): continue
        idx = np.repeat(lo-np.concatenate([[0], np.cumsum(n)[:-1]]), n)+np.arange(int(n.sum())); pair = np.unique(np.repeat(np.arange(len(q)), n)*ND+kdoc[idx]); cnt = np.bincount(pair % ND, minlength=ND)
        best[i] = int(cnt.argmax()); one[i] = cnt.max()/len(q)
        if (i+1) % 2000 == 0: print(json.dumps(dict(cases=i+1, of=len(cs), seconds=round(time.perf_counter()-began))), flush=True)
    with (a.output/'overlap.npz').open('xb') as f: np.savez(f, case=cs, shingles=n_sh, common=common, share_one=one, share_any=anyv, best_document=st['docs'][np.maximum(best, 0)]*(best >= 0)-(best < 0))
    side = z['side'][cs]; dist = lambda m: dict(cases=int(m.sum()), median=float(np.median(one[m])), mean=float(one[m].mean()), **{f'at_least_{c}': int((one[m] >= c).sum()) for c in CUTS}, share_any_median=float(np.median(anyv[m])))
    report = dict(schema=SCHEMA, stage='overlap', complete=True, events=a.events_pin, store=a.store_pin, shingle_words=SH, common_above=COMMON, stored_documents=ND, stored_words=int(len(tok)),
                  development=dist(side == 1), query=dist(side == 2), file=file_sha(a.output/'overlap.npz'), answers_read=False, seconds=time.perf_counter()-began,
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, development=report['development'], query=report['query'])), flush=True)


def stage_score(a):
    from audit.citation_head_to_head import calibrate, Clusters, score, THRESHOLDS
    from audit.citation_scored import groups
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'STRATA_EVENTS_PIN'); ov = pinned(a.overlap, a.overlap_pin, 'STRATA_OVERLAP_PIN'); h = pinned(a.h2h, a.h2h_pin, 'STRATA_H2H_PIN')
    need(ov['stage'] == 'overlap' and ov['events'] == a.events_pin and file_sha(a.overlap/'overlap.npz') == ov['file'] and h['events'] == a.events_pin, 'STRATA_BINDING')
    z = np.load(a.events/'events.npz'); V = ev['data']['train_universe']; toff, tids = z['target_offsets'], z['targets']; case, fold_e = z['case'], z['fold'][z['case']]
    q = groups(z, a.fresh)['query_new']; o = np.load(a.overlap/'overlap.npz'); w = np.searchsorted(o['case'], case[q]); need(bool((o['case'][w] == case[q]).all()), 'STRATA_CASES'); one = o['share_one'][w]
    tmax = int(np.diff(toff).max()); T = np.full((len(case), tmax), -2, dtype=np.int64)
    for j in range(tmax):
        m = np.diff(toff) > j; T[m, j] = tids[toff[:-1][m]+j]
    per = {}
    for n in ('mnlm', 'small', 'matched', 'tfidf'):
        d = getattr(a, n); r = pinned(d, getattr(a, n+'_pin'), 'STRATA_SYSTEM_PIN'); need(r['events'] == a.events_pin and r['complete'] and not r['smoke'] and bool(r.get('fresh', False)) == bool(a.fresh), 'STRATA_SYSTEM_BINDING')
        need(file_sha(d/'answers.npz') == (r['answers'] if 'answers' in r else r['files']['answers.npz']), 'STRATA_ANSWERS_FILE'); s = np.load(d/'answers.npz'); variants = [str(x) for x in s['variants']]
        v = variants.index(h['selection'][n]['chosen']); where = np.full(len(case), -1, dtype=np.int64); where[s['event']] = np.arange(len(s['event'])); wq = where[q]; need(bool((wq >= 0).all()), 'STRATA_MISSING_EVENTS')
        top = s['top'][v][wq].astype(np.int64); hit = (top[:, :, None] == T[q][:, None, :]).any(2) & (top >= 0); r1 = hit[:, 0]; has = top[:, 0] >= 0; prob = calibrate(s['features'][v][wq].astype(np.float64), r1, fold_e[q], has)
        copied = s['copied'][v][wq] if 'copied' in s.files else np.zeros(len(q), dtype=bool)
        per[n] = dict(r1=r1.astype(float), r10=hit.any(1).astype(float), fab=(has & (top[:, 0] >= V) & ~copied).astype(float), has=has.astype(float), prob=prob, **{f'S_{t}': score(prob, r1, t) for t in THRESHOLDS})
    subsets = dict(all=np.ones(len(q), dtype=bool), **{f'share_one_below_{c}': one < c for c in CUTS}, **{f'share_one_at_least_{CUTS[0]}': one >= CUTS[0]}); out = {}
    for name, m in subsets.items():
        cl = Clusters(case[q][m]); res = {}
        for n in per:
            ans = per[n]['prob'][m] >= .5; right = per[n]['r1'][m] > 0
            res[n] = dict(recall_at_1=cl.mean(per[n]['r1'][m]), recall_at_10=cl.mean(per[n]['r10'][m]), **{k: cl.mean(per[n][k][m]) for k in ('S_0.5', 'S_0.8')},
                          answered_0_5=dict(answered=int(ans.sum()), right=int((ans & right).sum()), precision=float(right[ans].mean()) if ans.any() else None), fabricated_first=int(per[n]['fab'][m].sum()), gave_an_answer=int(per[n]['has'][m].sum()))
        rd = {}
        for arm in ('small', 'matched', 'tfidf'):
            d = {k: cl.mean(per['mnlm'][k][m]-per[arm][k][m]) for k in ('S_0.5', 'S_0.8', 'r1', 'r10')}
            rd[arm] = dict(H1=d['S_0.5']['ci'][0] > 0, H1_delta=d['S_0.5'], S_0_8_delta=d['S_0.8'], H2=d['r1']['ci'][0] > 0, H2_delta=d['r1'], H2b=d['r10']['ci'][0] > 0, H2b_delta=d['r10'])
        out[name] = dict(events=int(m.sum()), cases=int(len(cl.ids)), results=res, readings=rd, claim_holds=bool(rd['small']['H1'] and rd['matched']['H1']))
    if not a.fresh:
        for n in per:
            for mine, theirs in (('recall_at_1', 'r1'), ('recall_at_10', 'r10'), ('S_0.5', 'S_0.5')): need(abs(out['all']['results'][n][mine]['value']-h['results'][n][theirs]['value']) < 1e-12, 'STRATA_REPRODUCTION')
    report = dict(schema=SCHEMA, stage='score', complete=True, fresh=bool(a.fresh), events=a.events_pin, overlap=a.overlap_pin, head_to_head=a.h2h_pin, systems={n: getattr(a, n+'_pin') for n in per},
                  readouts={n: h['selection'][n]['chosen'] for n in per}, population='development new events outside the seeded sample' if a.fresh else 'query new events', reproduces_pinned_report=None if a.fresh else True,
                  subsets=out, semantic_validity_established=False, seconds=time.perf_counter()-began, code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, **{k: dict(events=v['events'], claim=v['claim_holds'], r1={n: round(v['results'][n]['recall_at_1']['value'], 4) for n in per}, S={n: round(v['results'][n]['S_0.5']['value'], 4) for n in per}) for k, v in out.items()})), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--stage', choices=('overlap', 'score'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--fresh', action='store_true')
    for n in ('pool', 'checkable', 'store', 'overlap', 'h2h', 'mnlm', 'small', 'matched', 'tfidf'): p.add_argument(f'--{n}', type=Path)
    for n in ('store', 'overlap', 'h2h', 'mnlm', 'small', 'matched', 'tfidf'): p.add_argument(f'--{n}-pin')
    a = p.parse_args(); need(not a.output.exists(), 'STRATA_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(overlap=stage_overlap, score=stage_score)[a.stage](a)


if __name__ == '__main__':
    main()
