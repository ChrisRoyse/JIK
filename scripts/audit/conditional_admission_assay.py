"""D2 conditional-information admission assay: discrete G2 and held-out log-loss bounds.

Predeclared 2026-10-31, before any result (MNLM #12; paper 3rd ed. J3 plan (3)+(2)).
Contract constants are unchanged: D2 >= 0.05 bits beyond the panel on a lower
confidence bound, D1 |Spearman| <= 0.6 on the spec pair-cosine readings, D4 >= 5.

Inputs (reused, never re-measured): the method-of-record chunk MaxSim landmark
profiles (504 rows x 24) of six public and eight commissioned frozen
instruments on three fixed A2 questions, plus their 4,096 pair readings.
Public profiles must reproduce the pinned public distance matrices
(Chebyshev, <= 1e-6) and all labels must be identical, else refusal.

Split: one class-stratified split (seed 20261031) into 252 design and 252
evaluation rows. Admission order is chosen on design rows only; certification
uses evaluation rows only, in that fixed order, stopping at the first failure.

Estimator G2 (categorical readings, Calyx conditional_discrete_all_other form):
each instrument's reading is the tertile bin of the first principal component
of its standardized profile, fitted on all rows without labels. Plug-in
I(X;Y|Z) = G2 / (2 n ln 2). Null: 999 permutations of X within Z strata.
Lower bound = observed - 95th percentile of the null.

Estimator NLL (usable information, Xu et al.; continuous readings): per-row
gain log2 q(y|Z,X) - log2 q(y|Z) from 5-fold held-out multinomial logistic
regression (C=1, standardized within fold; empty Z uses the fold class prior),
for 5 seeds. Lower bound = minimum over seeds of the paired-bootstrap (999)
5th percentile of the mean gain.

Estimator gate per question: controls use Z = the first three public
instruments, on evaluation rows. Known-zero (true I(X;Y|Z) = 0): copy,
negated copy, doubled copy, 45-degree rotation of two members, sin(3z) of a
member. Positive: label one-hot + N(0,1) noise; the same with 70 % of labels
replaced at random. An estimator may admit on a question only if every
known-zero lower bound < 0.05 and both positive lower bounds >= 0.05.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np

SEED = 20261031
FLOOR = 0.05
D1 = 0.6
PUBLIC = ('e5-base-v2', 'all-mpnet-base-v2', 'pubmedbert-embeddings', 'finbert-mean', 'specter2-base', 'codebert-mean')
COMMISSIONED = ('cs-natural-history-v1', 'cs-patent-v1', 'cs-regulatory-v1', 'cs-science-v1',
                'cs-legal-v1', 'cs-biomedical-v1', 'cs-finance-v1', 'cs-software-v1')
NAMES = PUBLIC + COMMISSIONED
QUESTIONS = ('biomedical-P1057', 'biomedical-P1995', 'science-P123')
INPUTS = Path('/zfs/archive/mnlm/evidence/fsv/12/commissioned-remaining-20261019/panel-inputs-v1/inputs')
GEOMETRY = Path('/zfs/archive/mnlm/evidence/fsv/12/geometry-20261019/diagnostic-v1')


def need(ok, code):
    if not ok: raise ValueError('MNLM_CONDITIONAL_ADMISSION_' + code)


def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def load(question):
    public = np.load(INPUTS/'public'/(question+'.npz')); geometry = np.load(GEOMETRY/(question+'.npz'))
    labels = public['labels']; profiles = {}; pairs = {}; files = {}
    files['public'] = sha(INPUTS/'public'/(question+'.npz')); files['geometry'] = sha(GEOMETRY/(question+'.npz'))
    for name in PUBLIC:
        x = geometry[name+'__profile'].astype(np.float64)
        d = np.abs(x[:, None, :]-x[None, :, :]).max(-1)
        need(float(np.abs(d-public[name+'__distance']).max()) <= 1e-6, 'PUBLIC_PROFILE_BINDING')
        profiles[name] = x; pairs[name] = public[name+'__pair_readings']
    need(np.array_equal(geometry['labels'], labels), 'LABELS')
    for name in COMMISSIONED:
        path = INPUTS/name/(question+'.npz'); z = np.load(path); files[name] = sha(path)
        need(np.array_equal(z['labels'], labels) and np.array_equal(z['pairs'], public['pairs']), 'CANDIDATE_BINDING')
        x = z['profile'].astype(np.float64)
        d = np.abs(x[:, None, :]-x[None, :, :]).max(-1)
        need(float(np.abs(d-z['distance']).max()) <= 1e-6, 'CANDIDATE_PROFILE_BINDING')
        profiles[name] = x; pairs[name] = z['pair_readings']
    need(all(p.shape == (504, 24) and np.isfinite(p).all() for p in profiles.values()), 'PROFILES')
    return labels.astype(np.int64), profiles, pairs, files


def d1_matrix(pairs):
    from scipy.stats import spearmanr
    return np.abs(spearmanr(np.asarray([pairs[n] for n in NAMES]), axis=1).statistic)


def split(labels):
    rng = np.random.default_rng(SEED); design = []
    for c in np.unique(labels):
        rows = np.flatnonzero(labels == c); rng.shuffle(rows); design.extend(rows[:len(rows)//2])
    design = np.sort(np.asarray(design)); evaluation = np.setdiff1d(np.arange(len(labels)), design)
    return design, evaluation


def tertiles(profile):
    x = (profile-profile.mean(0))/np.where(profile.std(0) > 0, profile.std(0), 1)
    _, _, vt = np.linalg.svd(x, full_matrices=False); score = x@vt[0]
    cut = np.quantile(score, [1/3, 2/3]); return np.digitize(score, cut)


def plugin_cmi(x, y, z):
    """I(X;Y|Z) in bits from counts; z is an integer stratum id."""
    n = len(y); total = 0.
    for s in np.unique(z):
        m = z == s; xs, ys = x[m], y[m]; ns = m.sum()
        joint = np.zeros((xs.max()+1, ys.max()+1)); np.add.at(joint, (xs, ys), 1)
        px = joint.sum(1, keepdims=True); py = joint.sum(0, keepdims=True); nz = joint > 0
        total += (joint[nz]*np.log(joint[nz]*ns/(px@py)[nz])).sum()
    return total/(n*math.log(2))


def g2_bound(x, y, z, seed):
    observed = plugin_cmi(x, y, z); rng = np.random.default_rng(seed); null = np.empty(999)
    strata = [np.flatnonzero(z == s) for s in np.unique(z)]
    for i in range(999):
        xp = x.copy()
        for rows in strata: xp[rows] = x[rng.permutation(rows)]
        null[i] = plugin_cmi(xp, y, z)
    return dict(estimate=observed, lower=observed-float(np.quantile(null, .95)),
                null_mean=float(null.mean()), p=float((1+(null >= observed).sum())/1000))


def stratum(columns, n):
    if not columns: return np.zeros(n, dtype=np.int64)
    return np.ravel_multi_index(tuple(columns), (3,)*len(columns))


def nll_bound(zfeat, xfeat, y, seeds=5):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    classes = np.unique(y); lowers = []; estimates = []
    def logp(train, test, feat):
        if feat is None:
            prior = np.array([(y[train] == c).mean() for c in classes]); return np.log2(prior[y[test]])
        model = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000))
        model.fit(feat[train], y[train]); p = model.predict_proba(feat[test])
        return np.log2(np.clip(p[np.arange(len(test)), np.searchsorted(model.classes_, y[test])], 1e-300, None))
    joint = xfeat if zfeat is None else np.hstack((zfeat, xfeat))
    for seed in range(seeds):
        gain = np.empty(len(y))
        for train, test in StratifiedKFold(5, shuffle=True, random_state=SEED+seed).split(joint, y):
            gain[test] = logp(train, test, joint)-logp(train, test, zfeat)
        rng = np.random.default_rng(SEED+100+seed)
        boot = gain[rng.integers(0, len(y), (999, len(y)))].mean(1)
        estimates.append(float(gain.mean())); lowers.append(float(np.quantile(boot, .05)))
    return dict(estimate=float(np.mean(estimates)), lower=float(min(lowers)), seeds=estimates)


def bound(kind, rows, y, panel, candidate, profiles, bins, seed):
    if kind == 'g2':
        z = stratum([bins[n][rows] for n in panel], len(rows))
        return g2_bound(bins[candidate][rows] if isinstance(candidate, str) else candidate[rows], y[rows], z, seed)
    zfeat = np.hstack([profiles[n][rows] for n in panel]) if panel else None
    xfeat = profiles[candidate][rows] if isinstance(candidate, str) else candidate[rows]
    return nll_bound(zfeat, xfeat, y[rows])


def controls(kind, rows, y, profiles, bins):
    panel = list(PUBLIC[:3]); a, b = profiles[PUBLIC[0]], profiles[PUBLIC[1]]
    rng = np.random.default_rng(SEED+7); n = len(y)
    onehot = np.eye(24)[y]*2.0
    weak_y = np.where(rng.random(n) < .7, rng.integers(0, 6, n), y)
    zero = dict(copy=a.copy(), negated=-a, doubled=2*a, rotated=(a+b)/math.sqrt(2),
                sine=np.sin(3*(a-a.mean(0))/np.where(a.std(0) > 0, a.std(0), 1)))
    positive = dict(strong=onehot+rng.normal(size=(n, 24)), weak=np.eye(24)[weak_y]*2.0+rng.normal(size=(n, 24)))
    out = {}
    for group, items in (('zero', zero), ('positive', positive)):
        for label, value in items.items():
            cand = tertiles(value) if kind == 'g2' else value
            out[group+':'+label] = bound(kind, rows, y, panel, cand, profiles, bins, SEED+11)
    usable = all(v['lower'] < FLOOR for k, v in out.items() if k.startswith('zero:')) \
        and all(v['lower'] >= FLOOR for k, v in out.items() if k.startswith('positive:'))
    return dict(cases=out, usable=usable)


def admit(kind, question):
    began = time.perf_counter()
    y, profiles, pairs, files = load(question); d1 = d1_matrix(pairs); design, evaluation = split(y)
    bins = {n:tertiles(profiles[n]) for n in NAMES}; index = {n:i for i, n in enumerate(NAMES)}
    gate = controls(kind, evaluation, y, profiles, bins)
    panel = []; selection = []
    while True:
        eligible = [c for c in NAMES if c not in panel and all(d1[index[c], index[p]] <= D1 for p in panel)]
        if not eligible: break
        scored = {c:bound(kind, design, y, panel, c, profiles, bins, SEED+len(panel)) for c in eligible}
        best = max(eligible, key=lambda c: (scored[c]['lower'], -index[c]))
        selection.append(dict(panel=list(panel), scores=scored, chosen=best if scored[best]['lower'] >= FLOOR else None))
        if scored[best]['lower'] < FLOOR: break
        panel.append(best)
    certified = []; chain = []
    for step, candidate in enumerate(panel):
        value = bound(kind, evaluation, y, certified, candidate, profiles, bins, SEED+500+step)
        chain.append(dict(candidate=candidate, panel=list(certified), **value))
        if value['lower'] < FLOOR: break
        certified.append(candidate)
    admitted = certified if gate['usable'] else []
    return dict(question=question, estimator=kind, files=files, design_rows=len(design), evaluation_rows=len(evaluation),
                entropy_bits=float(math.log2(len(np.unique(y)))), d1=d1.tolist(), gate=gate, selection=selection,
                design_order=panel, certification=chain, certified_chain=certified, admitted=admitted,
                five_sense_meaning=len(admitted) >= 5, seconds=time.perf_counter()-began)


def job(args): return admit(*args)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); need(not a.output.exists(), 'OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    tasks = [(k, q) for k in ('g2', 'nll') for q in QUESTIONS]
    with ProcessPoolExecutor(6) as pool: results = list(pool.map(job, tasks))
    for r in results:
        (a.output/f"{r['estimator']}-{r['question']}.json").write_text(json.dumps(r, indent=1))
    summary = {f"{r['estimator']}:{r['question']}": dict(usable=r['gate']['usable'], design_order=r['design_order'],
               certified_chain=r['certified_chain'], admitted=r['admitted'], five=r['five_sense_meaning'],
               zero_max=max(v['lower'] for k, v in r['gate']['cases'].items() if k.startswith('zero:')),
               positive_min=min(v['lower'] for k, v in r['gate']['cases'].items() if k.startswith('positive:')))
               for r in results}
    report = dict(complete=True, schema='conditional-admission-assay-v1', code=sha(__file__), floor=FLOOR, d1=D1,
                  summary=summary, files={f"{r['estimator']}-{r['question']}.json": sha(a.output/f"{r['estimator']}-{r['question']}.json")
                                          for r in results}, acceptance='author-checked')
    (a.output/'report.json').write_text(json.dumps(report, indent=1)); print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '4'); main()
