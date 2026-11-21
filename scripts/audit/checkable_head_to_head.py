"""Predeclared #30 head-to-head on the checkable cohort: MNLM vs from-scratch token LMs, refusals counted (#30 week 4).

Written 2026-11-09 before either system was scored on these checks (the MNLM's region results of
#29 comment 6732380530 are not this measurement). CPU only. Every system answers the same 23,513 cases
(audit/checkable_cohort.py): from a document's first min(2, n-1) sentences, continue the document.

Systems: MNLM = the planned_snap cohort (68db2eb4...) with snapped emission (week-2 S adopted): each
generated atom emits its snap pool atom's exact TRAIN sentence; its confidence is p_3, the model's own
probability of the sampled region (wide-region-confidence-v1, 89bc1a8f...). Token arms (token_baseline.py)
small (params matched) and matched (compute matched); a sentence's confidence is its joint probability.
Trivial arms: refuse-all (scores 0), and the most frequent TRAIN sentence emitted once and answered.

Label (checkable, byte exact): emitted sentence i of a case is right iff its exact text equals one of the
case's reference sentences not already matched by an earlier emitted sentence (greedy, emission order).
Calibration (the same for every system; the threshold is not fitted): isotonic regression of the label on
the system's confidence, fitted on one fold of cases and applied to the other (2 folds by legal component,
checkable cohort). A sentence is answered iff its calibrated probability >= 0.5, the break-even of the
score below. Score per case: S = (right answered - wrong answered) / reference sentences; refusing
everything scores 0. Bootstrap: BOOT case resamples, seed SEED, 95% percentile intervals.

Readings (fixed now):
  H1 primary   S(MNLM) - S(arm) per case, interval lower bound > 0 against BOTH token arms. This is the
               #30 claim on this cohort; it is supported iff H1 holds against both.
  H2           hallucination rate (wrong answered / emitted sentences), MNLM minus arm, upper bound < 0.
  H3           fabricated citations (a citation in an emitted sentence that occurs in no TRAIN sentence,
               no prefix sentence and no reference sentence of the case) per emitted citation, all emitted
               sentences, MNLM minus arm, upper bound < 0.
  Reported: S against refuse-all and the frequent-sentence arm; unguarded S (answer everything); answered,
  precision (correct answering), correct-refusal and coverage rates; AUROC of each confidence with case
  intervals; calibration error on held-out folds; traceability (answered sentences whose exact text is a
  TRAIN sentence); citation outcomes for answered and all emitted sentences.
  MNLM inputs (2026-11-09, recall): --cohort/--confidence/--pool name another planned_snap cohort of the same
  23,513 cases (same model, plan, seeds) with its own pool, e.g. full-snap-pool-v1; pool rows map to uids by
  that pool's uids.npy. Every rule above is unchanged. The defaults are the week-3 inputs.
  Prior (2026-11-11, #30 C1): --prior-cohort/--prior-confidence name the adopted full-pool cohort that this one
  replaces the pick rule of (same model, plan, pool, pack, request, decoding; this cohort carries a pick shift, the
  prior none). The prior is scored by every rule above as its own system; reported: per-case S, hallucination and
  unguarded S of this cohort minus the prior's, with intervals. No reading above changes.
  Region (MNLM, the week-2 follow-up; computed only for the week-2 cohort): the week-2 region score with p_3 calibrated by the same cross-fit
  instead of raw; gate: the raw p_3 >= 0.5 rule reproduces week 2's depth-3 guarded mean (1e-12); reading:
  calibrated minus refuse-all and calibrated minus raw, with intervals.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import pyarrow.parquet as pq
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'checkable-head-to-head-v1'
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
REUSE = ROOT/'legal-input-reuse-v1-20261022'
COHORT = (ROOT/'planned-answer-cohort-full-v1-20261107', '68db2eb417b4e4e92b822237b6bdcd55242bd49d8539cbb76d22e4b1100d9c20')
CONF = (ROOT/'wide-region-confidence-v1-20261109', '89bc1a8f1bb4378d0ee46367a97348b6cc25ff2d3c4475fa19248c7a6002efb5')
WEEK2 = (ROOT/'wide-selective-region-v1-20261109', '48ad835ee303311ccb2b68a9e958c4ffc17f029e5af74abe49a3ccde5227eb9e')
BOOT, SEED, ANSWER, WORKERS = 2000, 20261110, .5, 24
CODE = ('audit/checkable_head_to_head.py', 'audit/checkable_cohort.py', 'audit/token_baseline.py', 'model/token_baseline.py')


def pinned(path, pin, tag):
    need(file_sha(path/'report.json') == pin, tag); return json.loads((path/'report.json').read_bytes())


def mnlm_case(args):
    """Worker: authenticated replay of one correct-mode trace -> snap pool indices and codes."""
    from model.wide_answer_trace import replay
    case_dir, pin = args; need(file_sha(case_dir/'case.json') == pin, 'H2H_CASE_PIN')
    c = json.loads((case_dir/'case.json').read_bytes()); need(c['status'] == 'generated', 'H2H_CASE_STATUS')
    t = c['traces']['correct']; picks, codes = [], []
    for e in replay(case_dir/t['path'], t['pin']):
        if e['kind'] == 'constellation': picks.append(int(e['history']['pool_index'])); codes.append(e['codes'][0].tolist())
    return picks, codes


def labels(uids, reference):
    left = {}
    for u in reference: left[u] = left.get(u, 0)+1
    out = np.zeros(len(uids), dtype=bool)
    for i, u in enumerate(uids):
        if u >= 0 and left.get(u, 0) > 0: left[u] -= 1; out[i] = True
    return out


def crossfit(score, label, fold):
    from sklearn.isotonic import IsotonicRegression
    cal = np.zeros(len(score)); models = {}
    for f in (0, 1):
        fit, use = fold != f, fold == f
        need(fit.any() and use.any(), 'H2H_FOLD_EMPTY')
        m = IsotonicRegression(y_min=0., y_max=1., increasing=True, out_of_bounds='clip').fit(score[fit], label[fit].astype(np.float64))
        cal[use] = m.predict(score[use]); models[str(f)] = dict(fit_sentences=int(fit.sum()), fit_rate=float(label[fit].mean()))
    return cal, models


def boot_counts(n, rng):
    return [np.bincount(rng.integers(n, size=n), minlength=n).astype(np.float64) for _ in range(BOOT)]


def mean_ci(v, draws):
    v = np.asarray(v, dtype=np.float64); n = len(v); m = [float(w@v/n) for w in draws]
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def ratio_ci(num, den, draws):
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64); r = [float((w@num)/(w@den)) for w in draws]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def ratio_diff_ci(n1, d1, n2, d2, draws):
    a = [np.asarray(x, np.float64) for x in (n1, d1, n2, d2)]
    r = [float((w@a[0])/(w@a[1])-(w@a[2])/(w@a[3])) for w in draws]
    return [float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))]


def ece(cal, label, bins=10):
    edges = np.minimum((cal*bins).astype(int), bins-1); e = 0.
    for b in range(bins):
        m = edges == b
        if m.any(): e += m.mean()*abs(cal[m].mean()-label[m].mean())
    return float(e)


def main():
    from audit.checkable_cohort import Texts, citations
    from audit.wide_selective_readout import Ranked
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    p.add_argument('--checkable', type=Path, required=True); p.add_argument('--checkable-pin', required=True)
    for arm in ('small', 'matched'): p.add_argument(f'--{arm}', type=Path, required=True); p.add_argument(f'--{arm}-pin', required=True)
    p.add_argument('--smoke', action='store_true', help='smoke only: token arms may be partial; their missing cases emit nothing')
    p.add_argument('--cohort', type=Path, default=COHORT[0]); p.add_argument('--cohort-pin', default=COHORT[1])
    p.add_argument('--confidence', type=Path, default=CONF[0]); p.add_argument('--confidence-pin', default=CONF[1])
    p.add_argument('--pool', type=Path, help='full-snap-pool-v1 index report dir (default: the checkable cohort pool)'); p.add_argument('--pool-pin')
    p.add_argument('--prior-cohort', help='dir:pin of the full-pool cohort without a pick shift that this one replaces the pick rule of')
    p.add_argument('--prior-confidence', help='dir:pin of the wide-region-confidence report of the prior cohort')
    p.add_argument('--predecessor', help='dir:pin of the adopted full-pool cohort this one replaces the predictor of (a scaled predictor run)')
    a = p.parse_args(); need(not a.output.exists(), 'H2H_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    ck = pinned(a.checkable, a.checkable_pin, 'H2H_CHECKABLE_PIN')
    for n in ('cases.npz', 'pool-uids.npy', 'train-attested.npy', 'citations-train.txt'): need(file_sha(a.checkable/n) == ck['files'][n], 'H2H_CHECKABLE_FILE')
    cases = np.load(a.checkable/'cases.npz'); pool_uids = np.load(a.checkable/'pool-uids.npy'); attested = np.load(a.checkable/'train-attested.npy')
    universe = set((a.checkable/'citations-train.txt').read_text(encoding='utf-8').split('\n')) - {''}
    N = len(cases['ordinal']); fold_case = cases['fold']; ordinal_index = {int(o): i for i, o in enumerate(cases['ordinal'])}
    ref = [cases['reference'][cases['reference_offsets'][i]:cases['reference_offsets'][i+1]].tolist() for i in range(N)]
    pre = [cases['prefix'][cases['prefix_offsets'][i]:cases['prefix_offsets'][i+1]].tolist() for i in range(N)]
    R = np.array([len(r) for r in ref], dtype=np.float64)
    texts = Texts(REUSE); t = time.perf_counter()
    ref_text = texts.take(cases['reference']); pre_text = texts.take(cases['prefix'])
    ref_cites, pre_cites = [], []
    for i in range(N):
        ro, po = cases['reference_offsets'], cases['prefix_offsets']
        ref_cites.append(set(c for x in ref_text[ro[i]:ro[i+1]] for c in citations(x)))
        pre_cites.append(set(c for x in pre_text[po[i]:po[i+1]] for c in citations(x)))
    del ref_text, pre_text; text_s = time.perf_counter()-t
    hashes = np.load(REUSE/'hashes.npy'); by_hash = {h.tobytes(): u for u, h in enumerate(hashes)}; del hashes

    def cite_outcomes(text, i):
        out = [0, 0, 0]  # correct, wrong but attested, fabricated
        for c in citations(text):
            if c in ref_cites[i]: out[0] += 1
            elif c in universe or c in pre_cites[i]: out[1] += 1
            else: out[2] += 1
        return out
    systems = {}
    # ---- MNLM
    cohort = pinned(a.cohort, a.cohort_pin, 'H2H_COHORT_PIN'); conf = pinned(a.confidence, a.confidence_pin, 'H2H_CONF_PIN')
    need(conf['cohort'] == a.cohort_pin and conf['complete'] and not conf['smoke'] and ck['cohort'] == COHORT[1], 'H2H_MNLM_BINDING')
    week2 = a.cohort_pin == COHORT[1]; need(week2 == (a.pool is None) and (a.pool is None) == (a.pool_pin is None), 'H2H_POOL_ARGS')
    if week2: need(cohort['pool'] == ck['pool'], 'H2H_POOL_IS_COHORT_POOL')
    else:
        pr = pinned(a.pool, a.pool_pin, 'H2H_POOL_PIN'); need(pr['schema'] == 'full-snap-pool-v1' and pr['stage'] == 'index'
            and cohort['pool'] == a.pool_pin and cohort['decoding'] == 'planned_snap' and conf['pool_report'] == a.pool_pin, 'H2H_POOL_BINDING')
        m = json.loads(Path(pr['pool']['path']).read_bytes()); need(file_sha(Path(pr['pool']['path'])) == pr['pool']['sha256'], 'H2H_POOL_MANIFEST')
        up = Path(m['vectors']['path'])/'uids.npy'; need(file_sha(up) == m['vectors']['files']['uids.npy'], 'H2H_POOL_UIDS')
        pool_uids = np.load(up); need(bool(attested[pool_uids].all()), 'H2H_POOL_TRAIN')
        old = pinned(*COHORT, 'H2H_WEEK3_COHORT_PIN')
        if a.predecessor is None:
            need(cohort['model'] == old['model'] and cohort['plan'] == old['plan'] and cohort['full'] == old['full'] and cohort['pack'] == old['pack']
                 and cohort['request'] == old['request'], 'H2H_COHORT_SAME_SYSTEM_BUT_POOL')
        else:  # same pack, request, pool and decoding as the full-pool run; only the predictor (and the plan fitted on it) differs
            d, ppin = a.predecessor.rsplit(':', 1); pre = pinned(Path(d), ppin, 'H2H_PREDECESSOR_PIN')
            need(pre['model'] == old['model'] and pre['full'] == old['full'] and pre['pack'] == old['pack'] and pre['request'] == old['request'], 'H2H_PREDECESSOR_IS_FULL_POOL_RUN')
            need(cohort['pack'] == pre['pack'] and cohort['request'] == pre['request'] and cohort['pool'] == pre['pool'] and cohort['decoding'] == pre['decoding']
                 and cohort['full'] != pre['full'] and cohort['model'] != pre['model'] and cohort['plan'] != pre['plan'], 'H2H_COHORT_SAME_SYSTEM_BUT_PREDICTOR')
    need((a.prior_cohort is None) == (a.prior_confidence is None) and (a.prior_cohort is None or not week2), 'H2H_PRIOR_ARGS')

    def mnlm_rows(cdir, cohort, fdir, conf):
        with np.load(fdir/'confidence.npz') as z:
            need(file_sha(fdir/'confidence.npz') == conf['confidence'], 'H2H_CONF_FILE')
            values, gcodes, offsets, ords = z['values'], z['codes'], z['offsets'], z['ordinals']
        where = {int(o): k for k, o in enumerate(ords)}; need(set(where) == set(ordinal_index), 'H2H_MNLM_CASES')
        results = {r['ordinal']: r for r in cohort['results']}
        jobs = [(cdir/'run'/results[int(o)]['path'], results[int(o)]['pin']) for o in cases['ordinal']]
        with ProcessPoolExecutor(WORKERS) as ex: replays = list(ex.map(mnlm_case, jobs, chunksize=64))
        m_rows = dict(case=[], uid=[], score=[], text=[])
        for i, o in enumerate(cases['ordinal']):
            k = where[int(o)]; lo, hi = int(offsets[k]), int(offsets[k+1]); picks, codes = replays[i]
            need(len(picks) == hi-lo and np.array_equal(np.array(codes, dtype=np.int64).reshape(-1, 3), gcodes[lo:hi]), 'H2H_MNLM_ALIGNMENT')
            m_rows['case'] += [i]*len(picks); m_rows['uid'] += pool_uids[picks].tolist(); m_rows['score'] += values[lo:hi, :3].sum(1).tolist()
        m_rows['text'] = texts.take(m_rows['uid']); return m_rows, (values, gcodes, offsets, where)
    t = time.perf_counter(); systems['mnlm'], (values, gcodes, offsets, where) = mnlm_rows(a.cohort, cohort, a.confidence, conf)
    if a.prior_cohort is not None:
        d, ppin = a.prior_cohort.rsplit(':', 1); prior_dir = Path(d); prior = pinned(prior_dir, ppin, 'H2H_PRIOR_PIN')
        fd, fpin = a.prior_confidence.rsplit(':', 1); pconf = pinned(Path(fd), fpin, 'H2H_PRIOR_CONF_PIN')
        need(pconf['cohort'] == ppin and pconf['complete'] and not pconf['smoke'] and pconf['pool_report'] == a.pool_pin, 'H2H_PRIOR_CONF_BINDING')
        need(prior['complete'] and all(prior[k] == cohort[k] for k in ('model', 'plan', 'full', 'pack', 'request', 'pool', 'decoding', 'sample'))
             and prior.get('modes') == cohort.get('modes') and prior.get('shift') is None and cohort.get('shift') is not None, 'H2H_PRIOR_SAME_SYSTEM_BUT_PICK')
        systems['mnlm_prior'], _ = mnlm_rows(prior_dir, prior, Path(fd), pconf)
    replay_s = time.perf_counter()-t
    # ---- token arms
    arm_reports = {}
    for arm in ('small', 'matched'):
        path, pin = getattr(a, arm), getattr(a, f'{arm}_pin'); r = pinned(path, pin, 'H2H_ARM_PIN')
        need(r['stage'] == 'generate' and r['arm'] == arm and r['complete'] and (a.smoke or (not r['smoke'] and r['cases'] == N))
             and r['checkable'] == a.checkable_pin and file_sha(path/'sentences.parquet') == r['sentences_file'], 'H2H_ARM_BINDING')
        arm_reports[arm] = dict(report=pin, train=r['train'], tokens=r['tokens'], sentences=r['sentences'], cut_by_cap=r['cut_by_cap'])
        tb = pq.read_table(path/'sentences.parquet').to_pydict(); rows = dict(case=[], uid=[], score=[], text=[])
        for o, txt, lp in zip(tb['ordinal'], tb['text'], tb['logprob']):
            rows['case'].append(ordinal_index[o]); rows['uid'].append(by_hash.get(hashlib.sha256(txt.encode('utf-8')).digest(), -1))
            rows['score'].append(lp); rows['text'].append(txt)
        need(np.all(np.diff(rows['case']) >= 0), 'H2H_ARM_ORDER'); systems[arm] = rows
    del by_hash
    # ---- labels, calibration, per-case scores
    draws = boot_counts(N, np.random.default_rng(SEED)); out = {}; per_case = {}
    for name, rows in systems.items():
        case = np.array(rows['case'], dtype=np.int64); uid = np.array(rows['uid'], dtype=np.int64); score = np.array(rows['score'], dtype=np.float64)
        need(np.all(np.isfinite(score)), 'H2H_SCORE_NONFINITE')
        bounds = np.searchsorted(case, np.arange(N+1)); lab = np.zeros(len(case), dtype=bool)
        for i in range(N): lab[bounds[i]:bounds[i+1]] = labels(uid[bounds[i]:bounds[i+1]].tolist(), ref[i])
        cal, fits = crossfit(score, lab, fold_case[case]); ans = cal >= ANSWER
        C = np.bincount(case, lab & ans, minlength=N); W = np.bincount(case, ~lab & ans, minlength=N)
        Ca = np.bincount(case, lab, minlength=N); Wa = np.bincount(case, ~lab, minlength=N); E = np.bincount(case, minlength=N).astype(np.float64)
        refused_wrong = np.bincount(case, ~lab & ~ans, minlength=N); refused = np.bincount(case, ~ans, minlength=N)
        trace = np.bincount(case, ans & (uid >= 0) & attested[np.maximum(uid, 0)], minlength=N)
        trace_all = np.bincount(case, (uid >= 0) & attested[np.maximum(uid, 0)], minlength=N)
        co = np.array([cite_outcomes(x, i) for x, i in zip(rows['text'], case)], dtype=np.float64).reshape(-1, 3)
        cite_all = np.stack([np.bincount(case, co[:, j], minlength=N) for j in range(3)], 1)
        cite_ans = np.stack([np.bincount(case, co[:, j]*ans, minlength=N) for j in range(3)], 1)
        S = (C-W)/R; U = (Ca-Wa)/R; per_case[name] = dict(S=S, U=U, W=W, E=E, fab=cite_all[:, 2], cites=cite_all.sum(1))
        ranked = Ranked(score, lab) if 0 < lab.sum() < len(lab) else None
        auroc = ranked() if ranked else None
        auroc_int = None
        if ranked:
            vals = [ranked(w[case]) for w in draws[:500]]; auroc_int = [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]
        out[name] = dict(
            emitted=int(len(case)), answered=int(ans.sum()), right_answered=int(C.sum()), wrong_answered=int(W.sum()), right_emitted=int(Ca.sum()),
            S=float(S.mean()), S_ci=mean_ci(S, draws), unguarded=float(U.mean()), unguarded_ci=mean_ci(U, draws),
            rates=dict(answered=float(ans.mean()), precision=float(C.sum()/max(C.sum()+W.sum(), 1)), precision_ci=ratio_ci(C, C+W, draws) if C.sum()+W.sum() else None,
                       hallucination=float(W.sum()/E.sum()), hallucination_ci=ratio_ci(W, E, draws),
                       correct_refusal=float(refused_wrong.sum()/max(refused.sum(), 1)), coverage=float(C.sum()/R.sum()),
                       unguarded_precision=float(Ca.sum()/E.sum()), unguarded_coverage=float(Ca.sum()/R.sum()),
                       traceable_answered=float(trace.sum()/max(ans.sum(), 1)), traceable_emitted=float(trace_all.sum()/E.sum()),
                       sentences_in_corpus=float((uid >= 0).mean())),
            auroc=auroc, auroc_ci_500=auroc_int, calibration=dict(folds=fits, ece_heldout=ece(cal, lab), max_calibrated=float(cal.max())),
            citations=dict(all=dict(zip(('correct', 'wrong_attested', 'fabricated'), map(int, cite_all.sum(0)))),
                           answered=dict(zip(('correct', 'wrong_attested', 'fabricated'), map(int, cite_ans.sum(0)))),
                           fabricated_rate_all=float(cite_all[:, 2].sum()/max(cite_all.sum(), 1)),
                           fabricated_rate_all_ci=ratio_ci(cite_all[:, 2], cite_all.sum(1), draws) if cite_all.sum() else None,
                           fabricated_rate_answered=float(cite_ans[:, 2].sum()/max(cite_ans.sum(), 1))))
    # ---- trivial arms and readings
    top = ck['data']['most_frequent_train_sentence']['uid']; F = np.array([(1. if top in r else -1.) for r in ref])/R
    readings = {}
    for arm in ('small', 'matched'):
        d = per_case['mnlm']['S']-per_case[arm]['S']; dci = mean_ci(d, draws)
        h2 = ratio_diff_ci(per_case['mnlm']['W'], per_case['mnlm']['E'], per_case[arm]['W'], per_case[arm]['E'], draws)
        has = per_case['mnlm']['cites'].sum() > 0 and per_case[arm]['cites'].sum() > 0
        h3 = ratio_diff_ci(per_case['mnlm']['fab'], per_case['mnlm']['cites'], per_case[arm]['fab'], per_case[arm]['cites'], draws) if has else None
        du = per_case['mnlm']['U']-per_case[arm]['U']
        readings[arm] = dict(H1_delta=float(d.mean()), H1_ci=dci, H1=bool(dci[0] > 0),
                             H2_delta=out['mnlm']['rates']['hallucination']-out[arm]['rates']['hallucination'], H2_ci=h2, H2=bool(h2[1] < 0),
                             H3_delta=(out['mnlm']['citations']['fabricated_rate_all']-out[arm]['citations']['fabricated_rate_all']) if has else None,
                             H3_ci=h3, H3=bool(h3 is not None and h3[1] < 0),
                             unguarded_delta=float(du.mean()), unguarded_delta_ci=mean_ci(du, draws))
    claim = bool(readings['small']['H1'] and readings['matched']['H1'])
    prior_reading = None
    if 'mnlm_prior' in per_case:
        d = per_case['mnlm']['S']-per_case['mnlm_prior']['S']; du = per_case['mnlm']['U']-per_case['mnlm_prior']['U']
        prior_reading = dict(cohort=a.prior_cohort.rsplit(':', 1)[1], confidence=a.prior_confidence.rsplit(':', 1)[1],
                             S_delta=float(d.mean()), S_ci=mean_ci(d, draws),
                             hallucination_delta=out['mnlm']['rates']['hallucination']-out['mnlm_prior']['rates']['hallucination'],
                             hallucination_ci=ratio_diff_ci(per_case['mnlm']['W'], per_case['mnlm']['E'], per_case['mnlm_prior']['W'], per_case['mnlm_prior']['E'], draws),
                             unguarded_delta=float(du.mean()), unguarded_ci=mean_ci(du, draws))
    trivial = dict(refuse_all=0., frequent_sentence=dict(uid=top, S=float(F.mean()), S_ci=mean_ci(F, draws)),
                   mnlm_minus_refuse_all_ci=mean_ci(per_case['mnlm']['S'], draws),
                   mnlm_minus_frequent_ci=mean_ci(per_case['mnlm']['S']-F, draws))
    region = region_calibrated(cases, ref, values, gcodes, offsets, where, fold_case, draws) if week2 else None
    report = dict(schema=SCHEMA, complete=True, smoke=a.smoke, checkable=a.checkable_pin, cohort=a.cohort_pin, confidence=a.confidence_pin, predecessor=a.predecessor.rsplit(':', 1)[1] if a.predecessor else None, arms=arm_reports,
                  pool=None if week2 else dict(report=a.pool_pin, atoms=int(len(pool_uids)), reference_in_pool=float(np.isin(cases['reference'], pool_uids).mean())),
                  systems=out, readings=readings, prior=prior_reading, claim_supported=claim, trivial=trivial, region=region, cases=N, reference_sentences=int(R.sum()),
                  seconds=dict(texts=text_s, replay=replay_s, total=time.perf_counter()-began),
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, semantic_validity_established=False,
                  acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, claim_supported=claim, readings=readings)), flush=True)


def region_calibrated(cases, ref, values, gcodes, offsets, where, fold_case, draws):
    """Week-2 region score (depth 3) with cross-fitted calibration of p_3; reproduces week 2's raw rule first."""
    from audit.legal_complete_answer_consumer import prepare
    import torch
    w2 = pinned(*WEEK2, 'H2H_WEEK2_PIN'); corpus, *_ = prepare(ROOT); cache = corpus.cache
    N = len(ref); score, lab, case, extra = [], [], [], []; E = np.zeros(N); G = np.zeros(N); M = np.zeros(N)
    for i, o in enumerate(cases['ordinal']):
        k = where[int(o)]; lo, hi = int(offsets[k]), int(offsets[k+1]); g = gcodes[lo:hi]; e = len(ref[i]); m = min(e, len(g))
        rc = torch.cat([cache.take(ref[i][j:j+128])[0] for j in range(0, m, 128)]).numpy() if m else np.zeros((0, 3), np.int64)
        ok = np.zeros(len(g), dtype=bool); ok[:m] = (g[:m] == rc[:m, :3]).all(1)
        score.append(values[lo:hi, :3].sum(1)); lab.append(ok); case.append(np.full(len(g), i)); extra.append(np.arange(len(g)) >= m)
        E[i], G[i], M[i] = e, len(g), m
    score, lab, case, extra = map(np.concatenate, (score, lab, case, extra))
    cal, fits = crossfit(score, lab, fold_case[case])
    den = E+G-M

    def guarded(ans):
        sign = np.where(lab, 1., -1.)
        right_wrong = np.bincount(case, sign*ans*~extra, minlength=N); extras = np.bincount(case, ans*extra, minlength=N)
        return (right_wrong-(E-M)-extras)/den
    raw = guarded(np.exp(score) >= ANSWER); calibrated = guarded(cal >= ANSWER); refuse = -(E-M)/den
    need(abs(float(raw.mean())-w2['depths']['3']['guarded_mean']) <= 1e-12, 'H2H_WEEK2_NOT_REPRODUCED')
    return dict(raw_guarded=float(raw.mean()), calibrated_guarded=float(calibrated.mean()), refuse_all=float(refuse.mean()),
                calibrated_answered=float((cal >= ANSWER).mean()), calibration=fits, ece_heldout=ece(cal, lab),
                calibrated_minus_refuse_all=float((calibrated-refuse).mean()), calibrated_minus_refuse_all_ci=mean_ci(calibrated-refuse, draws),
                calibrated_minus_raw=float((calibrated-raw).mean()), calibrated_minus_raw_ci=mean_ci(calibrated-raw, draws),
                raw_minus_refuse_all=float((raw-refuse).mean()), raw_minus_refuse_all_ci=mean_ci(raw-refuse, draws),
                week2_reproduced=True)


if __name__ == '__main__':
    main()
