"""Scorer of the #30 citation head-to-head: next-citation prediction, answers or refusals (CPU; reads no model).

Written 2026-11-11, before any system is scored. Events, targets and groups: audit/citation_events.py and
audit/citation_scored.py. Systems: the MNLM (audit/citation_mnlm.py, 18 readouts), the small and matched token
LMs (audit/citation_token.py, 2 readouts each), and the TF-IDF reference (audit/citation_tfidf.py).

Unit        one event. A system's answer is a ranked list of at most ten canonical citation strings; an empty
            list is a refusal. right1: the first string is in the event's target set. right10: any of the ten is.
Abstention  the same rule for every system: a logistic regression of right1 on the system's own confidence
            features (standardised), then isotonic regression, both fitted on the events of one fold of cases and
            applied to the other (folds by legal component, as the checkable cohort). The first string is ANSWERED
            iff its calibrated probability is >= t; otherwise the event is refused.
Score       S_t = (right answered - t/(1-t) * wrong answered) / events (Kalai et al. 2025: a wrong answer costs
            t/(1-t), so answering pays only above confidence t). t = 0.5 is primary (a wrong answer costs one right
            one, the cohort head-to-head's S); t = 0.8 is reported.
Selection   each system's readout is chosen on the DEVELOPMENT sample only: highest S_0.5, ties by recall@1, then
            by order. Development events are never read as a result.
Readings (query new events, the chosen readouts; 95% intervals from BOOT case-cluster resamples, seed BOOT_SEED):
  H1  primary, the #30 claim on this task: S_0.5(MNLM) - S_0.5(arm), lower bound > 0 against BOTH token arms.
  H2  recall@1(MNLM) - recall@1(arm), lower bound > 0.   H2b the same for recall@10.
  H3  fabricated first citations (in no TRAIN sentence and not in the event's context) per answer, MNLM - arm,
      upper bound < 0.
Reported: every system with the same numbers (TF-IDF and the frequency prior included, whichever way they land);
answered/right/wrong, precision, AUROC and risk-coverage area of each confidence; log-loss gain over the TRAIN
frequency prior in bits per event (a rank-mixture model fitted on the other fold; a usable-information figure,
not a certified bound) with its permuted-answer control (answers of another event; must read below 0.05 bits,
and its recall@1 is the context-free hit rate); recall by TRAIN frequency of the target (degree control); the
share of events whose target a pool row holds (ceiling); repeat events apart; and the MNLM's pick-side
leave-one-sense-out: recall@1 with one sense's term removed from the pick, and with one sense picking alone.
A sense is USED by this readout iff blinding it lowers recall@1 with a 95% lower bound > 0; NOT_USED iff the
upper bound is < 0.001; otherwise UNRESOLVED.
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

SCHEMA = 'citation-head-to-head-v1'
BOOT, BOOT_SEED, THRESHOLDS, TOP = 2000, 20261112, (.5, .8), 10
CODE = ('audit/citation_head_to_head.py', 'audit/citation_events.py', 'audit/citation_scored.py', 'audit/citation_mnlm.py', 'audit/citation_token.py', 'audit/citation_tfidf.py')


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


def calibrate(feats, label, fold, has):
    """Cross-fitted P(right1) per event; 0 where the system gave no answer."""
    from sklearn.isotonic import IsotonicRegression
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    p = np.zeros(len(label))
    for f in (0, 1):
        fit = has & (fold != f); app = has & (fold == f)
        if not app.any(): continue
        y = label[fit].astype(np.float64)
        if fit.sum() < 50 or y.min() == y.max(): p[app] = y.mean() if fit.any() else 0.; continue
        sc = StandardScaler().fit(feats[fit]); lr = LogisticRegression(C=1., max_iter=2000).fit(sc.transform(feats[fit]), label[fit])
        s_fit = lr.decision_function(sc.transform(feats[fit])); iso = IsotonicRegression(y_min=0., y_max=1., increasing=True, out_of_bounds='clip').fit(s_fit, y)
        p[app] = iso.predict(lr.decision_function(sc.transform(feats[app])))
    return p


class Clusters:
    def __init__(self, case):
        self.ids, self.inv = np.unique(case, return_inverse=True); self.n = np.bincount(self.inv).astype(np.float64)
        self.draws = np.random.default_rng(BOOT_SEED).integers(0, len(self.ids), size=(BOOT, len(self.ids)))

    def mean(self, v):
        s = np.bincount(self.inv, np.asarray(v, dtype=np.float64), minlength=len(self.ids)); boot = s[self.draws].sum(1)/self.n[self.draws].sum(1)
        return dict(value=float(s.sum()/self.n.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])

    def ratio(self, num, den):
        a = np.bincount(self.inv, np.asarray(num, dtype=np.float64), minlength=len(self.ids)); b = np.bincount(self.inv, np.asarray(den, dtype=np.float64), minlength=len(self.ids))
        if b.sum() == 0: return None
        bb = b[self.draws].sum(1); boot = a[self.draws].sum(1)/np.maximum(bb, 1)
        return dict(value=float(a.sum()/b.sum()), ci=[float(np.percentile(boot[bb > 0], 2.5)), float(np.percentile(boot[bb > 0], 97.5))])


def score(p, right, t):
    ans = p >= t; return ans*(right-(t/(1-t))*(~right))


def main():
    from audit.citation_scored import groups
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    for n in ('mnlm', 'small', 'matched', 'tfidf'): p.add_argument(f'--{n}', type=Path, required=True); p.add_argument(f'--{n}-pin', required=True)
    a = p.parse_args(); need(not a.output.exists(), 'CITE_H2H_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    ev = pinned(a.events, a.events_pin, 'CITE_H2H_EVENTS_PIN')
    for n in ('events.npz', 'pool-citing.npz'): need(file_sha(a.events/n) == ev['files'][n], 'CITE_H2H_EVENTS_FILE')
    z = np.load(a.events/'events.npz'); pc = np.load(a.events/'pool-citing.npz'); V = ev['data']['train_universe']; N = V+ev['data']['cohort_only_citations']
    toff, tids = z['target_offsets'], z['targets']; case, fold_e = z['case'], z['fold'][z['case']]; freq = np.zeros(N); freq[:V] = pc['train_occurrences']
    held = np.zeros(N, dtype=bool); held[pc['citations']] = True; G = groups(z)
    reports = {n: pinned(getattr(a, n), getattr(a, n+'_pin'), 'CITE_H2H_SYSTEM_PIN') for n in ('mnlm', 'small', 'matched', 'tfidf')}
    need(reports['mnlm']['stage'] == 'answers' and reports['small']['arm'] == 'small' and reports['matched']['arm'] == 'matched', 'CITE_H2H_ARMS')
    need(all(r['events'] == a.events_pin and r['complete'] and not r['smoke'] for r in reports.values()) or a.output.name.startswith('smoke'), 'CITE_H2H_SYSTEM_BINDING')
    systems = {}
    for n in reports:
        d = getattr(a, n); r = reports[n]; need(file_sha(d/'answers.npz') == (r['answers'] if 'answers' in r else r['files']['answers.npz']), 'CITE_H2H_ANSWERS_FILE')
        s = np.load(d/'answers.npz'); where = np.full(len(case), -1, dtype=np.int64); where[s['event']] = np.arange(len(s['event']))
        systems[n] = dict(top=s['top'], feats=s['features'], where=where, variants=[str(x) for x in s['variants']],
                          copied=s['copied'] if 'copied' in s.files else None, loso=s['loso'] if 'loso' in s.files else None)
    tmax = int(np.diff(toff).max()); T = np.full((len(case), tmax), -2, dtype=np.int64)
    for j in range(tmax):
        m = np.diff(toff) > j; T[m, j] = tids[toff[:-1][m]+j]
    first_target = T[:, 0]

    def view(n, v, events):
        s = systems[n]; w = s['where'][events]; need(bool((w >= 0).all()), f'CITE_H2H_{n.upper()}_MISSING_EVENTS')
        return s['top'][v][w].astype(np.int64), s['feats'][v][w].astype(np.float64), w

    def rights(top, events):
        hit = (top[:, :, None] == T[events][:, None, :]).any(2) & (top >= 0); return hit[:, 0], hit.any(1)

    def summarise(n, v, events, cl, full):
        top, feats, w = view(n, v, events); r1, r10 = rights(top, events); has = top[:, 0] >= 0
        prob = calibrate(feats, r1, fold_e[events], has); out = dict(variant=systems[n]['variants'][v], events=int(len(events)), gave_an_answer=int(has.sum()))
        per = {f'S_{t}': score(prob, r1, t) for t in THRESHOLDS}; per.update(r1=r1.astype(float), r10=r10.astype(float))
        for k, x in per.items(): out[k] = cl.mean(x)
        if not full: return out, per, prob, top
        from sklearn.metrics import roc_auc_score
        for t in THRESHOLDS:
            ans = prob >= t; out[f'answered_{t}'] = dict(answered=int(ans.sum()), right=int((ans & r1).sum()), wrong=int((ans & ~r1).sum()),
                                                         precision=cl.ratio(ans & r1, ans), coverage=float((ans & r1).mean()))
        out['auroc'] = float(roc_auc_score(r1[has], prob[has])) if has.any() and r1[has].min() != r1[has].max() else None
        o = np.argsort(-prob[has], kind='stable'); wrong = (~r1[has][o]).cumsum()/np.arange(1, has.sum()+1); out['risk_coverage_area'] = float(wrong.mean()) if has.any() else None
        outside = has & (top[:, 0] >= V); cp = systems[n]['copied']; copied = cp[v][w] if cp is not None else np.zeros(len(events), dtype=bool)
        fab = outside & ~copied; out['first_citation'] = dict(outside_train=int(outside.sum()), copied_from_context=int((has & copied).sum()), fabricated=int(fab.sum()),
                                                              fabricated_rate=cl.ratio(fab, has))
        per['fab'], per['has'] = fab.astype(float), has.astype(float)
        # log-loss gain over the TRAIN frequency prior, bits per event; rank mixture fitted on the other fold
        y = first_target[events]; q0 = (freq+1.)/(freq.sum()+N)

        def gain(tp):
            e2 = tp == y[:, None]; rk = np.zeros(len(events), dtype=np.int64); rk[e2.any(1)] = e2.argmax(1)[e2.any(1)]+1; g = np.zeros(len(events))
            for f in (0, 1):
                fit, app = fold_e[events] != f, fold_e[events] == f; pi = (np.bincount(rk[fit], minlength=TOP+1)+1.)/(fit.sum()+TOP+1)
                listed = (tp[app] >= 0); mass0 = pi[0]+(pi[1:][None]*~listed).sum(1); own = np.where(rk[app] > 0, pi[rk[app]], 0.)
                g[app] = np.log2(own+mass0*q0[y[app]])-np.log2(q0[y[app]])
            return g
        per['gain'] = gain(top); out['bits_over_frequency_prior'] = cl.mean(per['gain'])
        perm = np.random.default_rng(BOOT_SEED+1).permutation(len(events)); pr1, _ = rights(top[perm], events)
        out['permuted_answer_control'] = dict(bits=cl.mean(gain(top[perm])), recall_at_1=cl.mean(pr1.astype(float)))
        occ = freq[np.maximum(y, 0)]; out['recall_at_1_by_train_frequency'] = {}
        for name, m in (('0', occ == 0), ('1-9', (occ >= 1) & (occ < 10)), ('10-99', (occ >= 10) & (occ < 100)), ('100+', occ >= 100)):
            out['recall_at_1_by_train_frequency'][name] = dict(events=int(m.sum()), recall_at_1=float(r1[m].mean()) if m.any() else None)
        return out, per, prob, top

    # ---- selection on development
    dev = G['development_new']; cl_dev = Clusters(case[dev]); chosen, selection = {}, {}
    for n in systems:
        rows = []
        for v in range(len(systems[n]['variants'])):
            o, *_ = summarise(n, v, dev, cl_dev, False); rows.append(dict(variant=o['variant'], S=o['S_0.5']['value'], recall_at_1=o['r1']['value'], recall_at_10=o['r10']['value']))
        best = max(range(len(rows)), key=lambda i: (rows[i]['S'], rows[i]['recall_at_1'], -i)); chosen[n] = best; selection[n] = dict(chosen=rows[best]['variant'], readouts=rows)
    # ---- results on query new events
    q = G['query_new']; cl = Clusters(case[q]); results, per, tops = {}, {}, {}
    for n in systems: results[n], per[n], _, tops[n] = summarise(n, chosen[n], q, cl, True)
    prior = np.argsort(-freq, kind='stable')[:TOP]; pr1, pr10 = rights(np.tile(prior, (len(q), 1)), q)
    results['frequency_prior'] = dict(recall_at_1=cl.mean(pr1.astype(float)), recall_at_10=cl.mean(pr10.astype(float)), S='0 (its calibrated probability is its base rate; it refuses)')
    readings = {}
    for arm in ('small', 'matched', 'tfidf'):
        d = {k: cl.mean(per['mnlm'][k]-per[arm][k]) for k in ('S_0.5', 'S_0.8', 'r1', 'r10', 'gain')}
        fa, fb = cl.ratio(per['mnlm']['fab'], per['mnlm']['has']), cl.ratio(per[arm]['fab'], per[arm]['has'])
        ai = np.bincount(cl.inv, per['mnlm']['fab'], minlength=len(cl.ids)); ah = np.bincount(cl.inv, per['mnlm']['has'], minlength=len(cl.ids))
        bi = np.bincount(cl.inv, per[arm]['fab'], minlength=len(cl.ids)); bh = np.bincount(cl.inv, per[arm]['has'], minlength=len(cl.ids))
        boot = ai[cl.draws].sum(1)/np.maximum(ah[cl.draws].sum(1), 1)-bi[cl.draws].sum(1)/np.maximum(bh[cl.draws].sum(1), 1)
        h3 = dict(value=(fa['value'] if fa else 0.)-(fb['value'] if fb else 0.), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])
        readings[arm] = dict(H1=d['S_0.5']['ci'][0] > 0, H1_delta=d['S_0.5'], S_0_8_delta=d['S_0.8'], H2=d['r1']['ci'][0] > 0, H2_delta=d['r1'],
                             H2b=d['r10']['ci'][0] > 0, H2b_delta=d['r10'], H3=h3['ci'][1] < 0, H3_delta=h3, bits_delta=d['gain'])
    # ---- pick-side leave-one-sense-out for the chosen MNLM readout
    lo = systems['mnlm']['loso'][chosen['mnlm']][systems['mnlm']['where'][q]].astype(np.int64); K = lo.shape[1]//2; senses = {}
    full1 = per['mnlm']['r1']
    for i in range(K):
        blind = ((lo[:, i:i+1] == T[q]).any(1) & (lo[:, i] >= 0)).astype(float); alone = ((lo[:, K+i:K+i+1] == T[q]).any(1) & (lo[:, K+i] >= 0)).astype(float)
        d = cl.mean(full1-blind); verdict = 'USED' if d['ci'][0] > 0 else 'NOT_USED' if d['ci'][1] < .001 else 'UNRESOLVED'
        senses[str(i)] = dict(blinded_recall_at_1=cl.mean(blind), full_minus_blinded=d, alone_recall_at_1=cl.mean(alone), full_minus_alone=cl.mean(full1-alone), verdict=verdict)
    # ---- repeat events (reported apart) and ceilings
    rep = G['query_repeat']; cl_rep = Clusters(case[rep]); repeat = {}
    for n in systems:
        o, *_ = summarise(n, chosen[n], rep, cl_rep, False); repeat[n] = dict(recall_at_1=o['r1'], recall_at_10=o['r10'], S=o['S_0.5'])
    reach = lambda e: float(np.array([held[np.clip(T[i][T[i] >= 0], 0, N-1)].any() for i in e]).mean())
    claim = bool(readings['small']['H1'] and readings['matched']['H1'])
    report = dict(schema=SCHEMA, complete=True, events=a.events_pin, systems={n: getattr(a, n+'_pin') for n in reports}, boot=BOOT, boot_seed=BOOT_SEED,
                  thresholds=THRESHOLDS, population=dict(query_new=int(len(q)), cases=int(len(cl.ids)), development_new=int(len(dev)), query_repeat=int(len(rep)),
                                                         target_held_by_pool=dict(query_new=reach(q), query_repeat=reach(rep)), outcomes=N),
                  selection=selection, results=results, readings=readings, claim_supported=claim, senses=senses, repeat=repeat,
                  semantic_validity_established=False, note='right = string equality with a citation of the true next sentence; not a judgement of legal correctness',
                  seconds=time.perf_counter()-began, code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, claim_supported=claim, chosen={n: selection[n]['chosen'] for n in selection},
                          recall_at_1={n: results[n]['r1']['value'] for n in systems}, S={n: results[n]['S_0.5']['value'] for n in systems})), flush=True)


if __name__ == '__main__':
    main()
