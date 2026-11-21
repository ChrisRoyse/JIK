"""D2 conditional-information admission assay v3: v2's gate with the benchmark-selected estimator.

Predeclared 2026-10-31, before any real v2/v3 reading exists (MNLM #12). The
estimator is the variant chosen by audit/estimator_benchmark.py under its fixed
rule on synthetic data only; its choice.json is pinned by sha256 and read here.
Everything else is v2: the whole-population profiles, the text-group split, D1
from that run's 4,096 pair readings (<= 0.6), the floor (0.05 bits on the lower
bound), the five known-zero and two positive controls on evaluation rows with
Z = the first three public instruments, usability only if every known-zero
lower bound < 0.05 and both positive lower bounds >= 0.05, greedy order on
design rows, certification on evaluation rows in that order stopping at the
first failure, and D4 >= 5 admitted senses. v3 is the decision of record for
this population; v2 runs before it and is reported beside it.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import conditional_estimators as ce
from audit.conditional_admission_assay import FLOOR, D1, PUBLIC, NAMES, QUESTIONS, d1_matrix, sha
from audit.conditional_admission_assay_v2 import load, split, SEED

SCHEMA = 'conditional-admission-assay-v3'


def need(ok, code):
    if not ok: raise ValueError('MNLM_CONDITIONAL_ADMISSION_V3_' + code)


def control_values(y, profiles):
    """The v1/v2 controls, verbatim, over all rows of the question."""
    a, b = profiles[PUBLIC[0]], profiles[PUBLIC[1]]
    rng = np.random.default_rng(SEED+7); n = len(y)
    onehot = np.eye(24)[y]*2.0
    weak_y = np.where(rng.random(n) < .7, rng.integers(0, 6, n), y)
    zero = dict(copy=a.copy(), negated=-a, doubled=2*a, rotated=(a+b)/math.sqrt(2),
                sine=np.sin(3*(a-a.mean(0))/np.where(a.std(0) > 0, a.std(0), 1)))
    positive = dict(strong=onehot+rng.normal(size=(n, 24)), weak=np.eye(24)[weak_y]*2.0+rng.normal(size=(n, 24)))
    return {('zero:'+k): v for k, v in zero.items()} | {('positive:'+k): v for k, v in positive.items()}


def precompute(args):
    key, f, y = args; k = int(y.max())+1; out = {}
    for seed in range(ce.SEEDS):
        for fold, (train, test) in enumerate(ce.folds(y, seed)): out[key, seed, fold] = ce.stage1(f, y, train, test, seed, k)
    return out


class Estimator:
    def __init__(self, variant):
        need(variant in ('c1-min', 'stack-logp-min', 'stack-logp-mean', 'stack-logpp-min', 'stack-logpp-mean'), 'VARIANT')
        self.variant = variant; parts = variant.split('-'); self.how = parts[-1]
        self.basis = parts[1] if parts[0] == 'stack' else None

    def bound(self, rows, y, panel, candidate, features, cache):
        """features: name -> full-row array; candidate: a name or (key, full-row array)."""
        yy = y[rows]
        if self.basis is None:
            z = np.hstack([features[n][rows] for n in panel]) if panel else None
            x = features[candidate][rows] if isinstance(candidate, str) else candidate[1][rows]
            return ce.aggregate(ce.c1_gains(z, x, yy), self.how)
        local = {n: features[n][rows] for n in panel}
        cand = candidate if isinstance(candidate, str) else (candidate[0], candidate[1][rows])
        if isinstance(candidate, str): local[candidate] = features[candidate][rows]
        return ce.aggregate(ce.stacked_gains(local, panel, cand, yy, cache, self.basis), self.how)


def admit(question, est, profiles_root, pin, pool):
    began = time.perf_counter()
    y, profiles, pairs, groups, files = load(profiles_root, pin, question)
    d1 = d1_matrix(pairs); design, evaluation = split(groups); index = {n: i for i, n in enumerate(NAMES)}
    controls = control_values(y, profiles)
    caches = {'design': {}, 'evaluation': {}}
    if est.basis is not None:  # stage-1 readings, once per instrument and row set, in parallel
        jobs = [('design', n, profiles[n][design], y[design]) for n in NAMES] + \
               [('evaluation', n, profiles[n][evaluation], y[evaluation]) for n in NAMES] + \
               [('evaluation', 'control:'+k, v[evaluation], y[evaluation]) for k, v in controls.items()]
        for (rowset, *_), part in zip(jobs, pool.map(precompute, [j[1:] for j in jobs])): caches[rowset].update(part)
    gate = {k: est.bound(evaluation, y, list(PUBLIC[:3]), ('control:'+k, v), profiles, caches['evaluation'])
            for k, v in controls.items()}
    usable = all(v['lower'] < FLOOR for k, v in gate.items() if k.startswith('zero:')) \
        and all(v['lower'] >= FLOOR for k, v in gate.items() if k.startswith('positive:'))
    panel = []; selection = []
    while True:
        eligible = [c for c in NAMES if c not in panel and all(d1[index[c], index[p]] <= D1 for p in panel)]
        if not eligible: break
        scored = {c: est.bound(design, y, panel, c, profiles, caches['design']) for c in eligible}
        best = max(eligible, key=lambda c: (scored[c]['lower'], -index[c]))
        selection.append(dict(panel=list(panel), scores=scored, chosen=best if scored[best]['lower'] >= FLOOR else None))
        if scored[best]['lower'] < FLOOR: break
        panel.append(best)
    certified = []; chain = []
    for candidate in panel:
        value = est.bound(evaluation, y, certified, candidate, profiles, caches['evaluation'])
        chain.append(dict(candidate=candidate, panel=list(certified), **value))
        if value['lower'] < FLOOR: break
        certified.append(candidate)
    admitted = certified if usable else []
    counts = np.bincount(y); prior = counts/counts.sum()
    return dict(question=question, estimator=est.variant, files=files, n=len(y), design_rows=len(design),
                evaluation_rows=len(evaluation), label_entropy_bits=float(-(prior*np.log2(prior)).sum()),
                class_counts=counts.tolist(), d1=d1.tolist(), gate=dict(cases=gate, usable=usable), selection=selection,
                design_order=panel, certification=chain, certified_chain=certified, admitted=admitted,
                five_sense_meaning=len(admitted) >= 5, seconds=time.perf_counter()-began)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profiles', type=Path, required=True); p.add_argument('--profiles-pin', required=True)
    p.add_argument('--choice', type=Path, required=True); p.add_argument('--choice-pin', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); need(not a.output.exists(), 'OUTPUT_EXISTS')
    need(sha(a.choice) == a.choice_pin, 'CHOICE_PIN'); choice = json.loads(a.choice.read_bytes())
    need(choice['choice'] is not None and choice['synthetic_only'] is True
         and choice['estimator_code'] == sha(ce.__file__), 'CHOICE')
    est = Estimator(choice['choice']); a.output.mkdir(parents=True); results = []
    with ProcessPoolExecutor(28) as pool:
        for q in QUESTIONS:
            r = admit(q, est, a.profiles, a.profiles_pin, pool); results.append(r)
            (a.output/f'{q}.json').write_text(json.dumps(r, indent=1))
            print(json.dumps(dict(question=q, usable=r['gate']['usable'], order=r['design_order'],
                                  certified=r['certified_chain'], admitted=r['admitted'], seconds=r['seconds'])), flush=True)
    summary = {r['question']: dict(n=r['n'], usable=r['gate']['usable'], design_order=r['design_order'],
               certified_chain=r['certified_chain'], admitted=r['admitted'], five=r['five_sense_meaning'],
               zero_max=max(v['lower'] for k, v in r['gate']['cases'].items() if k.startswith('zero:')),
               positive_min=min(v['lower'] for k, v in r['gate']['cases'].items() if k.startswith('positive:')))
               for r in results}
    report = dict(complete=True, schema=SCHEMA, code=sha(__file__), estimator=est.variant, choice_pin=a.choice_pin,
                  profiles_pin=a.profiles_pin, floor=FLOOR, d1=D1, summary=summary,
                  files={f"{r['question']}.json": sha(a.output/f"{r['question']}.json") for r in results},
                  acceptance='author-checked')
    (a.output/'report.json').write_text(json.dumps(report, indent=1)); print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1'); main()
