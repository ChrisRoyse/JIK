"""Synthetic benchmark that picks the D2 assay v3 estimator before it touches real data (MNLM #12).

Predeclared 2026-10-31, before this script has run. It reads no real profile,
label or reading. Every case uses the v1 gate's control definitions verbatim
(a, b = the first two panel members; panel = three members of 24 coordinates):
known-zero copy, negated, doubled, rotated, sine; positive strong and weak (70 %
of labels replaced). One extra, reported but never scored: 'gauss', a candidate
whose class means differ (conditionally independent of the panel given y).

Instances: 2 panel regimes x 3 sizes x 3 data seeds = 18.
  regimes  'noise' (panel carries no label information) and 'informative'
           (each member is class mean + N(0,1), means N(0, 0.35^2) per coordinate);
  sizes    the v2 evaluation sizes 781, 1029, 2533, with the questions' class shares.
Variants: c1-min (the v1/v2 estimator), stack-logp-{min,mean}, stack-logpp-{min,mean}
(audit/conditional_estimators.py).

Selection rule, fixed here:
  eligible  a variant whose known-zero lower bound is < 0.05 in every case of every instance;
  score     the median over the 18 instances of the weak-control lower bound;
  choice    the eligible variant with the highest score; ties go to the earlier variant in
            the order above. The choice is written to choice.json; assay v3 must read it.
The floor (0.05), the controls and their constants are the v1 values and are not varied.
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
from audit import conditional_estimators as ce

FLOOR = 0.05
COUNTS = {781: [356, 290, 288, 250, 228, 151], 1029: [619, 508, 369, 328, 119, 116], 2533: [1306, 857, 780, 706, 786, 632]}
VARIANTS = ('c1-min', 'stack-logp-min', 'stack-logp-mean', 'stack-logpp-min', 'stack-logpp-mean')


def instance(regime, n, seed):
    rng = np.random.default_rng(1000*seed+n+(7 if regime == 'informative' else 0)); c = np.asarray(COUNTS[n])
    y = rng.choice(6, size=n, p=c/c.sum())
    if regime == 'noise': z = [rng.normal(size=(n, 24)) for _ in range(3)]
    else: z = [rng.normal(0, .35, (6, 24))[y]+rng.normal(size=(n, 24)) for _ in range(3)]
    a, b = z[0], z[1]
    weak_y = np.where(rng.random(n) < .7, rng.integers(0, 6, n), y)
    controls = dict(copy=a.copy(), negated=-a, doubled=2*a, rotated=(a+b)/math.sqrt(2),
                    sine=np.sin(3*(a-a.mean(0))/np.where(a.std(0) > 0, a.std(0), 1)),
                    strong=np.eye(24)[y]*2.0+rng.normal(size=(n, 24)),
                    weak=np.eye(24)[weak_y]*2.0+rng.normal(size=(n, 24)),
                    gauss=rng.normal(0, .25, (6, 24))[y]+rng.normal(size=(n, 24)))
    return y, {f'z{i}': v for i, v in enumerate(z)}, controls


def run(args):
    regime, n, seed = args; began = time.perf_counter()
    y, panel, controls = instance(regime, n, seed); names = list(panel); cache = {}; out = {}
    zfeat = np.hstack([panel[k] for k in names])
    for label, value in controls.items():
        out[label] = {'c1-min': ce.aggregate(ce.c1_gains(zfeat, value, y), 'min')}
        for basis in ('logp', 'logpp'):
            g = ce.stacked_gains(panel, names, ('control:'+label, value), y, cache, basis)
            for how in ('min', 'mean'): out[label][f'stack-{basis}-{how}'] = ce.aggregate(g, how)
    return dict(regime=regime, n=n, seed=seed, cases=out, seconds=time.perf_counter()-began)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=False)
    jobs = [(r, n, s) for n in (2533, 1029, 781) for r in ('noise', 'informative') for s in range(3)]
    with ProcessPoolExecutor(18) as pool: results = list(pool.map(run, jobs))
    (a.output/'instances.json').write_text(json.dumps(results, indent=1))
    zero = ('copy', 'negated', 'doubled', 'rotated', 'sine'); table = {}
    for v in VARIANTS:
        zmax = max(r['cases'][c][v]['lower'] for r in results for c in zero)
        weak = [r['cases']['weak'][v]['lower'] for r in results]
        table[v] = dict(eligible=zmax < FLOOR, zero_max=zmax, score=float(np.median(weak)),
                        weak_min=min(weak), strong_min=min(r['cases']['strong'][v]['lower'] for r in results),
                        weak_by_instance={f"{r['regime']}-{r['n']}-{r['seed']}": r['cases']['weak'][v]['lower'] for r in results},
                        gauss_by_instance={f"{r['regime']}-{r['n']}-{r['seed']}": r['cases']['gauss'][v]['lower'] for r in results})
    eligible = [v for v in VARIANTS if table[v]['eligible']]
    choice = max(eligible, key=lambda v: (table[v]['score'], -VARIANTS.index(v))) if eligible else None
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    est = hashlib.sha256(Path(ce.__file__).read_bytes()).hexdigest()
    (a.output/'choice.json').write_text(json.dumps(dict(choice=choice, table=table, benchmark_code=code, estimator_code=est,
                                                         acceptance='author-checked', synthetic_only=True), indent=1))
    print(json.dumps(dict(choice=choice, summary={v: {k: t[k] for k in ('eligible', 'zero_max', 'score', 'weak_min', 'strong_min')}
                                                   for v, t in table.items()}), indent=1))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1'); main()
