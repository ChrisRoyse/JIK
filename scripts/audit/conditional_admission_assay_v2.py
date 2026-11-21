"""D2 conditional-information admission assay v2: the v1 gate on the whole anchor population.

Predeclared 2026-10-31, before any v2 reading exists (MNLM #12; paper 3rd ed. J3).
Unchanged from conditional_admission_assay.py (v1): D2 floor 0.05 bits on a lower
bound, D1 |Spearman| <= 0.6, D4 >= 5; the NLL estimator; the five known-zero and
two positive controls and the rule that an estimator admits on a question only if
every known-zero lower bound < 0.05 and both positive lower bounds >= 0.05; greedy
order on design rows with D1 enforced, certification on evaluation rows in that
order, stopping at the first failure. No threshold, control or estimator constant
was changed after the v1 result.

Changed, because v1 was underpowered (v1 diagnosis, #12 comment 6549346141):
  population  a2-full-population-v1: every qualifying entity of the three fixed
              questions (5,067 / 1,563 / 2,059 rows), not 504; all 14 instruments
              re-measured on one runtime (aiwonder) and profiled by the method of record
              (audit/full_anchor_profiles.py). D1 uses that run's 4,096 pair readings.
  split       by description-text group (sha256), design iff sha256("20261031|"+group)
              is even, so no identical text crosses the split.
  G2 reading  each instrument's reading is its k-means cell (K=6, the class count, fixed
              before any result; k-means++, n_init=10, seed 20261031) on its standardized
              profile, fitted on all rows without labels. Z is the product of the panel
              members' cells, so a copy of a member is exactly redundant. Plug-in CMI from
              counts (vectorized), null = 999 within-stratum permutations, lower =
              observed - null q95 (as v1).
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.conditional_admission_assay import FLOOR, D1, PUBLIC, NAMES, QUESTIONS, nll_bound, d1_matrix, sha

SEED = 20261031
K = 6
SCHEMA = 'conditional-admission-assay-v2'


def need(ok, code):
    if not ok: raise ValueError('MNLM_CONDITIONAL_ADMISSION_V2_' + code)


def load(profiles, pin, question):
    report = json.loads((profiles/'report.json').read_bytes())
    need(sha(profiles/'report.json') == pin and report['complete'], 'PROFILE_REPORT')
    path = profiles/(question+'.npz'); need(sha(path) == report['files'][question+'.npz'], 'PROFILE_FILE')
    z = np.load(path, allow_pickle=False); y = z['labels'].astype(np.int64)
    profiles_ = {n: z[n+'__profile'].astype(np.float64) for n in NAMES}
    pairs = {n: z[n+'__pair_readings'] for n in NAMES}
    need(all(p.shape == (len(y), 24) and np.isfinite(p).all() for p in profiles_.values()), 'PROFILES')
    return y, profiles_, pairs, z['groups'], dict(profile_report=pin, profile_file=sha(path))


def split(groups):
    design = np.asarray([int(hashlib.sha256(f'{SEED}|{g}'.encode()).hexdigest(), 16) % 2 == 0 for g in groups])
    return np.flatnonzero(design), np.flatnonzero(~design)


def reading(profile):
    from sklearn.cluster import KMeans
    sd = profile.std(0); x = (profile-profile.mean(0))/np.where(sd > 0, sd, 1)
    return KMeans(n_clusters=K, n_init=10, random_state=SEED).fit_predict(x).astype(np.int64)


def stratum(columns, n):
    if not columns: return np.zeros(n, dtype=np.int64)
    return np.unique(np.ravel_multi_index(tuple(columns), (K,)*len(columns)), return_inverse=True)[1]


def plugin_cmi(x, y, z, nx, ny, nz):
    """I(X;Y|Z) in bits from the joint count table, all strata at once."""
    joint = np.bincount((z*nx+x)*ny+y, minlength=nz*nx*ny).reshape(nz, nx, ny).astype(np.float64)
    zx = joint.sum(2, keepdims=True); zy = joint.sum(1, keepdims=True); zz = joint.sum((1, 2), keepdims=True)
    m = joint > 0; ratio = (joint*zz/np.where(zx*zy > 0, zx*zy, 1))[m]
    return float((joint[m]*np.log(ratio)).sum()/(len(y)*math.log(2)))


def g2_bound(x, y, z, seed):
    nx, ny, nz = int(x.max())+1, int(y.max())+1, int(z.max())+1
    observed = plugin_cmi(x, y, z, nx, ny, nz); rng = np.random.default_rng(seed); null = np.empty(999)
    order = np.argsort(z, kind='stable'); bounds = np.flatnonzero(np.diff(z[order]))+1
    blocks = np.split(order, bounds)
    for i in range(999):
        xp = x.copy()
        for rows in blocks: xp[rows] = x[rng.permutation(rows)]
        null[i] = plugin_cmi(xp, y, z, nx, ny, nz)
    return dict(estimate=observed, lower=observed-float(np.quantile(null, .95)),
                null_mean=float(null.mean()), p=float((1+(null >= observed).sum())/1000))


def bound(kind, rows, y, panel, candidate, profiles, cells, seed):
    if kind == 'g2':
        z = stratum([cells[n][rows] for n in panel], len(rows))
        x = cells[candidate][rows] if isinstance(candidate, str) else candidate[rows]
        return g2_bound(x, y[rows], z, seed)
    zfeat = np.hstack([profiles[n][rows] for n in panel]) if panel else None
    xfeat = profiles[candidate][rows] if isinstance(candidate, str) else candidate[rows]
    return nll_bound(zfeat, xfeat, y[rows])


def controls(kind, rows, y, profiles, cells):
    """v1 controls, unchanged; G2 candidates are read with the v2 reading."""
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
            cand = reading(value) if kind == 'g2' else value
            out[group+':'+label] = bound(kind, rows, y, panel, cand, profiles, cells, SEED+11)
    usable = all(v['lower'] < FLOOR for k, v in out.items() if k.startswith('zero:')) \
        and all(v['lower'] >= FLOOR for k, v in out.items() if k.startswith('positive:'))
    return dict(cases=out, usable=usable)


def admit(kind, question, profiles_root, pin):
    began = time.perf_counter()
    y, profiles, pairs, groups, files = load(profiles_root, pin, question)
    d1 = d1_matrix(pairs); design, evaluation = split(groups)
    cells = {n: reading(profiles[n]) for n in NAMES} if kind == 'g2' else {}
    index = {n: i for i, n in enumerate(NAMES)}
    gate = controls(kind, evaluation, y, profiles, cells)
    panel = []; selection = []
    while True:
        eligible = [c for c in NAMES if c not in panel and all(d1[index[c], index[p]] <= D1 for p in panel)]
        if not eligible: break
        scored = {c: bound(kind, design, y, panel, c, profiles, cells, SEED+len(panel)) for c in eligible}
        best = max(eligible, key=lambda c: (scored[c]['lower'], -index[c]))
        selection.append(dict(panel=list(panel), scores=scored, chosen=best if scored[best]['lower'] >= FLOOR else None))
        if scored[best]['lower'] < FLOOR: break
        panel.append(best)
    certified = []; chain = []
    for step, candidate in enumerate(panel):
        value = bound(kind, evaluation, y, certified, candidate, profiles, cells, SEED+500+step)
        chain.append(dict(candidate=candidate, panel=list(certified), **value))
        if value['lower'] < FLOOR: break
        certified.append(candidate)
    admitted = certified if gate['usable'] else []
    counts = np.bincount(y); prior = counts/counts.sum()
    return dict(question=question, estimator=kind, files=files, n=len(y), design_rows=len(design),
                evaluation_rows=len(evaluation), label_entropy_bits=float(-(prior*np.log2(prior)).sum()),
                class_counts=counts.tolist(), d1=d1.tolist(), gate=gate, selection=selection, design_order=panel,
                certification=chain, certified_chain=certified, admitted=admitted,
                five_sense_meaning=len(admitted) >= 5, seconds=time.perf_counter()-began)


def job(args): return admit(*args)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profiles', type=Path, required=True); p.add_argument('--profiles-pin', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); need(not a.output.exists(), 'OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    tasks = [(k, q, a.profiles, a.profiles_pin) for k in ('g2', 'nll') for q in QUESTIONS]
    with ProcessPoolExecutor(6) as pool: results = list(pool.map(job, tasks))
    for r in results:
        (a.output/f"{r['estimator']}-{r['question']}.json").write_text(json.dumps(r, indent=1))
    summary = {f"{r['estimator']}:{r['question']}": dict(n=r['n'], usable=r['gate']['usable'], design_order=r['design_order'],
               certified_chain=r['certified_chain'], admitted=r['admitted'], five=r['five_sense_meaning'],
               zero_max=max(v['lower'] for k, v in r['gate']['cases'].items() if k.startswith('zero:')),
               positive_min=min(v['lower'] for k, v in r['gate']['cases'].items() if k.startswith('positive:')))
               for r in results}
    report = dict(complete=True, schema=SCHEMA, code=sha(__file__), floor=FLOOR, d1=D1, k=K, profiles_pin=a.profiles_pin,
                  summary=summary, files={f"{r['estimator']}-{r['question']}.json": sha(a.output/f"{r['estimator']}-{r['question']}.json")
                                          for r in results}, acceptance='author-checked')
    (a.output/'report.json').write_text(json.dumps(report, indent=1)); print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '4'); main()
