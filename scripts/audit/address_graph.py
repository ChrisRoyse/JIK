"""Association-walk sense for the address model (#30 v6): what the stored documents cite next after the authorities this
document has already cited. CPU; zero trained parameters. Written 2026-11-12, before it answered any query event.

Family: association-graph (AGENTS.md, sense definition of 2026-11-11; Calyx Sextant "graph traversal"). The reading uses
only attested containment in the store, never a text similarity and never a fitted weight:

  trail      the last LAST distinct authorities cited earlier in the event's own document, most recent first
             (cohort events: citations in the earlier sentences' exact text; held-out TRAIN events: the earlier citing rows);
  places     for each trail authority c, the stored citing rows that cite c (own document removed; a seeded sample of
             PLACES when there are more);
  followers  at each place, the other authorities of that row and the authorities of the next FOLLOW citing rows of the
             same stored document;
  standing   of authority b = sum over trail authorities of 2^-age * (share of c's places that b follows).
An event whose document has cited nothing yet gets no answer from this sense. `best` is the first answer's standing (an
absolute reading; its cutoff is calibrated like every sense's). The label's own sentence is never read.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'address-graph-v1'
FOLLOW, LAST, PLACES, SEED, NAME = 4, 8, 256, 20261115, 'association-walk'
CODE = ('audit/address_graph.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/citation_scored.py', 'audit/checkable_cohort.py')


class Walk:
    def __init__(self, st, tgt, dp, total):
        from audit.address_model import WA
        self.dp = dp; self.N = len(tgt); off, ids = st['auth_off'], st['auth_ids']; n = np.diff(off)[tgt]; self.pad = np.full((self.N+1, WA), -1, dtype=np.int64)
        for j in range(WA):
            m = n > j; self.pad[:-1][m, j] = ids[off[tgt[m]]+j]
        self.end = np.searchsorted(dp, dp, 'right'); pos = np.repeat(np.arange(self.N), (self.pad[:-1] >= 0).sum(1)); au = self.pad[:-1][self.pad[:-1] >= 0]; o = np.argsort(au, kind='stable')
        self.a_pos = pos[o]; self.a_off = np.searchsorted(au[o], np.arange(total+1)); self.total = total; self.step = np.arange(FOLLOW+1)[None]; self.w = None  # per place, set by audit/address_kernel.py: the stored places a kernel place stands for

    def answer(self, trail, own, rng):
        """trail: authority ids, most recent first -> [(authority, standing)] by standing, at most A."""
        from audit.address_model import A
        score = {}
        for age, c in enumerate(trail):
            if not 0 <= c < self.total: continue
            p = self.a_pos[self.a_off[c]:self.a_off[c+1]]; p = p[self.dp[p] != own]
            if not len(p): continue
            if len(p) > PLACES: p = p[rng.choice(len(p), PLACES, replace=False)]
            w = p[:, None]+self.step; w = np.where(w < self.end[p][:, None], w, self.N); ids = self.pad[w]; ids[:, 0][ids[:, 0] == c] = -1; ok = ids >= 0
            if not ok.any(): continue
            kk = np.unique((np.arange(len(p))[:, None, None]*(self.total+1)+ids)[ok]); key = kk % (self.total+1)
            if self.w is None: b, n = np.unique(key, return_counts=True); wt = 2.**-age/len(p)
            else: pw = self.w[p]; b, inv = np.unique(key, return_inverse=True); n = np.bincount(inv, weights=pw[kk//(self.total+1)]); wt = 2.**-age/pw.sum()
            for x, k in zip(b.tolist(), n.tolist()): score[x] = score.get(x, 0.)+wt*k
        return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))[:A]


def pack(results):
    from audit.address_model import A
    E = len(results); auth = np.full((E, A), -1, dtype=np.int32); lmass = np.full((E, A), -1e9, dtype=np.float32); best = np.full((E, A), -2., dtype=np.float32)
    for e, r in enumerate(results):
        for j, (a, v) in enumerate(r): auth[e, j] = a; lmass[e, j] = math.log(v); best[e, j] = v
    return auth, lmass, best


def main():
    from audit.address_model import HOLD, TOP, load_store, pinned, pool_paths, train_events
    from audit.address_panel import cohort
    from audit.checkable_cohort import Texts, citations
    from audit.citation_events import REUSE
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from model.legal_complete_answer_plan import SIDES
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True); p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'GRAPH_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    ev = pinned(a.events, a.events_pin, 'GRAPH_EVENTS_PIN'); sr, st = load_store(a, a.events_pin); pool, vdir, _ = pool_paths(a.pool); corpus, *_ = prepare(ROOT); pool_uids = np.load(vdir/'uids.npy'); V = ev['data']['train_universe']; total = V+ev['data']['cohort_only_citations']
    pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(len(pool_uids))
    _, tgt, dp = train_events(corpus, st, pool_of, st['docs']); walk = Walk(st, tgt, dp, total); off, ids = st['auth_off'], st['auth_ids']
    order = np.random.default_rng(ORDER_SEED).permutation(np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))); _, htgt, hdp = train_events(corpus, st, pool_of, order[-HOLD:]); nh = len(htgt) if not a.limit else a.limit
    rng = np.random.default_rng(SEED); t = time.perf_counter(); res_h = []; start = np.maximum.accumulate(np.where(np.r_[True, hdp[1:] != hdp[:-1]], np.arange(len(hdp)), 0))  # first transition of each held-out document's run

    def recent(lists):  # authority lists, most recent first -> the last LAST distinct authorities
        out = []
        for l in lists:
            for x in l:
                if x not in out: out.append(x)
            if len(out) >= LAST: break
        return out[:LAST]
    for e in range(nh): res_h.append(walk.answer(recent(ids[off[r]:off[r+1]].tolist() for r in htgt[start[e]:e][::-1]), int(hdp[e]), rng))
    print(json.dumps(dict(held_out_events=nh, seconds=round(time.perf_counter()-t))), flush=True)
    z, G, events, _ = cohort(a); cases = np.load(a.checkable/'cases.npz'); po, ro = cases['prefix_offsets'], cases['reference_offsets']; texts = Texts(REUSE); toff, tids = z['target_offsets'], z['targets']
    lines = [c for c in (a.events/'vocabulary.txt').read_text(encoding='utf-8').split('\n') if c]; ids_of = {c: i for i, c in enumerate(lines)}; t = time.perf_counter(); res_e = [None]*len(events)
    need_u = np.unique(np.concatenate([np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c+1]]]) for c in np.unique(z['case'][events])])); cited = {}  # every sentence is read once
    for g in range(0, len(need_u), 1 << 18):
        for u_, t_ in zip(need_u[g:g+(1 << 18)].tolist(), texts.take(need_u[g:g+(1 << 18)])):
            got = [x for x in (ids_of.get(s_) for s_ in dict.fromkeys(citations(t_))) if x is not None]
            if got: cited[u_] = got
    print(json.dumps(dict(cohort_sentences_read=len(need_u), citing=len(cited), seconds=round(time.perf_counter()-t))), flush=True)
    for i, e in enumerate(events):
        c = int(z['case'][e]); u = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]]).tolist()
        res_e[i] = walk.answer(recent(cited[x] for x in reversed(u) if x in cited), -1, rng)
    print(json.dumps(dict(cohort_events=len(events), seconds=round(time.perf_counter()-t))), flush=True)
    ha, hl, hb = pack(res_h); ea, el, eb = pack(res_e)
    with (a.output/'answers.npz').open('xb') as f: np.savez(f, hold_auth=ha, hold_lmass=hl, hold_best=hb, event=events, auth=ea, lmass=el, best=eb)

    def read(auth, targets):
        ans = auth[:, 0] >= 0; r1 = np.array([int(x[0]) in t_ for x, t_ in zip(auth, targets)]); r10 = np.array([bool(set(x[:TOP].tolist()) & t_) for x, t_ in zip(auth, targets)])
        return dict(events=int(len(auth)), answered=float(ans.mean()), recall_at_1=float(r1.mean()), recall_at_10=float(r10.mean()), right_when_answering=float(r1[ans].mean()) if ans.any() else None)
    dev = np.isin(events, G['development_new'])
    report = dict(schema=SCHEMA, stage='sense', sense=NAME, answers_file='answers.npz', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, constants=dict(follow=FOLLOW, trail=LAST, places_sampled=PLACES, seed=SEED),
                  stored_citing_places=int(walk.N), held_out_train=read(ha, [set(ids[off[r]:off[r+1]].tolist()) for r in htgt[:nh]]), development_new=read(ea[dev], [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]),
                  cohort_events_answered_not_scored=int((~dev).sum()), file=file_sha(a.output/'answers.npz'), trained_parameters=0, seconds=time.perf_counter()-began,
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, held_out_train=report['held_out_train'], development_new=report['development_new'])), flush=True)


if __name__ == '__main__':
    main()
