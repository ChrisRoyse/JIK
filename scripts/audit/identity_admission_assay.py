"""D2 admission assay v4 on a high-entropy identity anchor, with an UNDERPOWERED verdict (#12).

Written 2026-11-08 before any v4 reading exists, under the operator direction of 2026-11-07 ("fix the
yardstick first") and the third edition of the paper (30 Oct 2026): §3.2 (D1 reference form, the
UNDERPOWERED third state) and §3.8 (identity capacity is sound; Fano route; InfoNCE-family bounds).
Why: v1-v3 asked for conditional bits about one 6-class label (H <= 2.58 bits). Strong lenses then
look redundant and the planted strong control was recovered at 0.254/0.635 bits; a gate that cannot
see its own positive control returned "zero admitted" when the truth was "unmeasured".

Anchor: document identity in a2-full-population-v1. Every row with >= 2 chunks and a distinct
text_sha256 is one item; its even-numbered chunks are the query half, its odd-numbered chunks the key
half (never the same text). For each lens, S[i, j] = chunk-window MaxSim (min of mean row max and mean
column max, the profiles' own rule) between query half i and key half j over all N items; the identity
of i is grounded in the source, not produced by any lens. H(identity) = log2 N.
Estimator (fixed): row-standardised similarity z_k; p(j | i) = softmax_j(sum_k w_k z_k[i, j]) over all N
candidates, w fitted by L-BFGS on one fold of queries and scored on the other (2 folds x SEEDS fold
seeds, mean). Per query q_i = log2 N + log2 p(i | i), a lower bound on identity information
(InfoNCE family). The gain of candidate c given panel P is mean_i q_i(P+c) - q_i(P); its 95% interval
is a query bootstrap (BOOT). Fano bits (1-pe) log2 N - H(pe) from top-1 error are reported beside it.
D1 (governing, paper §3.2 reference form): NMI between two lenses' cosine-to-centroid readings
(text.calyx_bits.centroid_scores per window, mean per item; calyx_bits.nmi) <= 0.6 against every
panel member. v3's Spearman of pair readings is reported beside it, never decisive.
Gate (v3's rule, on evaluation queries, Z = the first three public lenses): known-zero candidates
(copy, doubled, negated, 45-degree rotation, sine of a copy, independent noise) must all have lower
bound < 0.05; planted positives z = d * 1[j = i] + N(0, 1) with d = 2 (strong, ~2.9 bits planted) and
d = 0.5 (weak, ~0.18 bits planted) must both have lower bound >= 0.05. Recovery is reported.
Selection: greedy on design queries (best lower bound among D1-eligible lenses, stop below the floor);
certification on evaluation queries in that order, stopping at the first non-admitted lens.
Verdicts per lens: ADMITTED (lower >= 0.05), NOT_ADMITTED (upper < 0.05), UNDERPOWERED (interval
straddles the floor, or the gate is unusable: then every verdict is UNDERPOWERED). D4: five
admitted, else a named gap. Thresholds are the contract's constants and are not tuned.
Cost: S is O(W^2 d) per lens (W windows), computed once per lens in parallel processes and cached
as .npy; every fit memory-maps the cache, so nothing is read twice per process.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
import sys
import time

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.full_anchor_profiles import readings, PUBLIC, COMMISSIONED
from text.calyx_bits import unit, centroid_scores, nmi
from text.window_readings import load_chunks

SCHEMA = 'identity-admission-assay-v4'
FLOOR, D1, FIVE, SEEDS, BOOT, SEED = 0.05, 0.6, 5, 5, 2000, 20261108
POP = Path('/zfs/hot/mnlm/anchors/a2-full-population-v1')
READ = Path('/zfs/hot/mnlm/readings/full-anchor-v1')
NAMES = PUBLIC+COMMISSIONED
CONTROLS = dict(strong=2.0, weak=0.5)


def need(ok, code):
    if not ok: raise ValueError('MNLM_IDENTITY_ADMISSION_' + code)


def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def items(limit):
    """(query chunk lists, key chunk lists, row keys) for every distinct row with >= 2 chunks."""
    pin = sha(POP/'report.json'); records, _ = load_chunks(POP, pin); by_row = {}
    for i, r in enumerate(records): by_row.setdefault((r['family'], r['row']), []).append((r['chunk'], i))
    texts = {}
    for family in sorted({f for f, _ in by_row}):
        for n, line in enumerate((POP/family/'rows.jsonl').read_bytes().splitlines()):
            texts[(family, n)] = json.loads(line)['text_sha256']
    seen = set(); keys = []
    for key in sorted(by_row):
        chunks = [i for _, i in sorted(by_row[key])]
        if len(chunks) < 2 or texts[key] in seen: continue
        seen.add(texts[key]); keys.append(key)
    if limit: keys = [keys[i] for i in sorted(np.random.default_rng(SEED).permutation(len(keys))[:limit])]
    q = [[i for _, i in sorted(by_row[k])][0::2] for k in keys]; c = [[i for _, i in sorted(by_row[k])][1::2] for k in keys]
    return pin, len(records), q, c, keys


def windows(vectors, offsets, chunk_lists):
    rows = [np.vstack([vectors[offsets[x]:offsets[x+1]] for x in chunks]) for chunks in chunk_lists]
    return np.vstack(rows), np.cumsum([0]+[len(r) for r in rows])


def similarity(args):
    """One lens: S (N x N, float32) by blocked matmul and segment reductions; D1 readings."""
    name, inputs, q, c, out = args; t = time.perf_counter(); os.environ['OMP_NUM_THREADS'] = '2'
    a = SimpleNamespace(public=READ/'public', commissioned=READ, population_pin=sha(POP/'report.json'))
    vectors, offsets, identity = readings(name, a); need(len(offsets) == inputs+1, 'READING_INPUTS')
    vectors = unit(vectors.astype(np.float32))
    A, ao = windows(vectors, offsets, q); B, bo = windows(vectors, offsets, c); n = len(q)
    row = np.zeros((n, n), np.float32); col = np.zeros((n, n), np.float32)
    step = 256
    for s in range(0, n, step):
        e = min(n, s+step); block = A[ao[s]:ao[e]]@B.T                       # (wa, WB)
        across = np.maximum.reduceat(block, bo[:-1], axis=1)                  # max over each key's windows
        row[s:e] = np.add.reduceat(across, ao[s:e]-ao[s], axis=0)/np.diff(ao[s:e+1])[:, None]
        down = np.maximum.reduceat(block, ao[s:e]-ao[s], axis=0)               # max over each query's windows
        col[s:e] = (np.add.reduceat(down, bo[:-1], axis=1)/np.diff(bo)[None, :])
    S = np.minimum(row, col); need(np.isfinite(S).all(), 'SIMILARITY')
    np.save(out/f'{name}.npy', S)
    allw = vectors[np.concatenate([np.arange(offsets[x], offsets[x+1]) for chunks in zip(q, c) for part in chunks for x in part])]
    cent = allw.mean(0); cent /= np.linalg.norm(cent)
    reading = np.array([float(np.mean(vectors[np.concatenate([np.arange(offsets[x], offsets[x+1]) for x in qq+cc])]@cent))
                        for qq, cc in zip(q, c)])
    return name, identity, sha(out/f'{name}.npy'), reading, time.perf_counter()-t


def standardise(S):
    m = S.mean(1, keepdims=True); s = S.std(1, keepdims=True)
    return ((S-m)/np.where(s > 0, s, 1)).astype(np.float32)


def control(key, a, b, n):
    rng = np.random.default_rng(SEED+hash_key(key))
    if key == 'zero:copy': return a.copy()
    if key == 'zero:doubled': return standardise(2*a)
    if key == 'zero:negated': return -a
    if key == 'zero:rotated': return standardise((a+b)/math.sqrt(2))
    if key == 'zero:sine': return standardise(np.sin(3*a))
    if key == 'zero:noise': return standardise(rng.standard_normal((n, n), dtype=np.float32))
    d = CONTROLS[key.split(':')[1]]
    return standardise(d*np.eye(n, dtype=np.float32)+rng.standard_normal((n, n), dtype=np.float32))


CONTROL_KEYS = ['zero:'+k for k in ('copy', 'doubled', 'negated', 'rotated', 'sine', 'noise')]+['positive:'+k for k in CONTROLS]


def materialise(cache, names, n):
    """Standardised features and controls, written once; every later read is a memory map."""
    z = cache/'z'; z.mkdir()
    for k in names: np.save(z/f'{k}.npy', standardise(np.load(cache/f'{k}.npy')))
    a, b = np.load(z/'e5-base-v2.npy'), np.load(z/'all-mpnet-base-v2.npy')
    for k in CONTROL_KEYS: np.save(z/(k.replace(':', '-')+'.npy'), control(k, a, b, n))
    return {k: sha(z/(k.replace(':', '-')+'.npy')) for k in list(names)+CONTROL_KEYS}


class Features:
    """Memory-mapped standardised features: shared page cache, no per-call recomputation."""
    def __init__(self, cache, n):
        self.cache, self.n = cache/'z', n

    def __call__(self, key):
        return np.load(self.cache/(key.replace(':', '-')+'.npy'), mmap_mode='r')


def hash_key(key): return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)


def fit_score(F, panel, fit_rows, score_rows):
    """Per-query q (bits) and top-1 hit on score_rows; w fitted on fit_rows."""
    import torch
    torch.set_num_threads(2); n = F.n
    if not panel: return np.zeros(len(score_rows)), np.zeros(len(score_rows), bool)
    X = torch.from_numpy(np.stack([F(k)[fit_rows] for k in panel]))           # (K, r, N)
    y = torch.as_tensor(fit_rows); w = torch.zeros(len(panel), requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=100, line_search_fn='strong_wolfe', tolerance_grad=1e-9, tolerance_change=1e-12)
    def closure():
        opt.zero_grad(); logits = torch.einsum('k,krn->rn', w, X)
        loss = (torch.logsumexp(logits, 1)-logits[torch.arange(len(y)), y]).mean(); loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        Z = torch.einsum('k,krn->rn', w, torch.from_numpy(np.stack([F(k)[score_rows] for k in panel])))
        t = torch.as_tensor(score_rows); lp = Z[torch.arange(len(t)), t]-torch.logsumexp(Z, 1)
        hit = Z.argmax(1) == t
    return (math.log2(n)+lp.numpy()/math.log(2)).astype(np.float64), hit.numpy()


def crossfit(F, panel, rows):
    """Mean over SEEDS fold seeds of out-of-fold q and hits, aligned to rows."""
    q = np.zeros(len(rows)); h = np.zeros(len(rows))
    for seed in range(SEEDS):
        perm = np.random.default_rng(SEED+100+seed).permutation(len(rows)); half = len(rows)//2
        for fit, score in ((perm[:half], perm[half:]), (perm[half:], perm[:half])):
            v, hit = fit_score(F, panel, rows[fit], rows[score]); q[score] += v/SEEDS; h[score] += hit/SEEDS
    return q, h


def fano(acc, n):
    pe = min(max(1-acc, 0.), 1.); hb = 0. if pe in (0., 1.) else -(pe*math.log2(pe)+(1-pe)*math.log2(1-pe))
    return max((1-pe)*math.log2(n)-hb, 0.)


def interval(delta, rng):
    draws = rng.integers(len(delta), size=(BOOT, len(delta)))
    means = delta[draws].mean(1); return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def gain(args):
    cache, n, panel, candidate, rows, base = args; F = Features(cache, n)
    q, h = crossfit(F, panel+[candidate], rows); d = q-base[0]
    lo, hi = interval(d, np.random.default_rng(SEED+7+hash_key(candidate)))
    return candidate, dict(estimate=float(d.mean()), lower=lo, upper=hi, bits=float(q.mean()),
                           fano=fano(float(h.mean()), n), accuracy=float(h.mean()))


def verdict(score, usable):
    if not usable: return 'UNDERPOWERED'
    if score['lower'] >= FLOOR: return 'ADMITTED'
    if score['upper'] < FLOOR: return 'NOT_ADMITTED'
    return 'UNDERPOWERED'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--lenses', default=''); p.add_argument('--workers', type=int, default=14)
    a = p.parse_args(); need(not a.output.exists(), 'OUTPUT_EXISTS'); began = time.perf_counter()
    names = a.lenses.split(',') if a.lenses else list(NAMES); need(set(names) <= set(NAMES) and set(PUBLIC[:3]) <= set(names), 'LENSES')
    pin, inputs, q, c, keys = items(a.limit); n = len(q); cache = a.output/'similarity'; cache.mkdir(parents=True)
    with ProcessPoolExecutor(min(a.workers, len(names))) as pool:
        lens = {r[0]: r[1:] for r in pool.map(similarity, [(nm, inputs, q, c, cache) for nm in names])}
    d1 = {x: {y: nmi(lens[x][2], lens[y][2]) for y in names} for x in names}
    features = materialise(cache, names, n); F = Features(cache, n)
    from scipy.stats import spearmanr
    pairs = np.random.default_rng(SEED).integers(0, n, size=(4096, 2)); pairs = pairs[pairs[:, 0] != pairs[:, 1]]
    spear = {x: {y: float(abs(spearmanr(np.load(cache/f'{x}.npy', mmap_mode='r')[pairs[:, 0], pairs[:, 1]],
                                        np.load(cache/f'{y}.npy', mmap_mode='r')[pairs[:, 0], pairs[:, 1]]).statistic))
                     for y in names} for x in names}
    perm = np.random.default_rng(SEED).permutation(n); design, evaluation = np.sort(perm[:n//2]), np.sort(perm[n//2:])
    result = dict(schema=SCHEMA, population=pin, items=n, entropy_bits=math.log2(n), design=len(design), evaluation=len(evaluation),
                  floor=FLOOR, d1_ceiling=D1, seeds=SEEDS, boot=BOOT, smoke=bool(a.limit) or len(names) != len(NAMES),
                  code=dict(assay=sha(__file__)), instruments={k: v[0] for k, v in lens.items()},
                  similarity={k: v[1] for k, v in lens.items()}, features=features, similarity_seconds={k: v[3] for k, v in lens.items()},
                  d1_nmi=d1, d1_spearman_reported=spear)
    print(json.dumps(dict(items=n, bits=math.log2(n), similarity_seconds=round(time.perf_counter()-began))), flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        def scores(panel, candidates, rows):
            base = crossfit(F, panel, rows)
            return dict(pool.map(gain, [(cache, n, panel, x, rows, base) for x in candidates]))
        Z = list(PUBLIC[:3]); gate = scores(Z, CONTROL_KEYS, evaluation)
        for k, d in CONTROLS.items(): gate['positive:'+k]['planted_bits'] = d*d/(2*math.log(2))
        usable = all(v['lower'] < FLOOR for k, v in gate.items() if k.startswith('zero')) and \
                 all(v['lower'] >= FLOOR for k, v in gate.items() if k.startswith('positive'))
        result['gate'] = dict(cases=gate, usable=usable); print(json.dumps(result['gate']), flush=True)
        result['standalone'] = scores([], names, evaluation)
        panel, selection = [], []
        while True:
            eligible = [x for x in names if x not in panel and all(d1[x][y] <= D1 for y in panel)]
            if not eligible: break
            s = scores(panel, eligible, design); best = max(eligible, key=lambda x: (s[x]['lower'], -names.index(x)))
            selection.append(dict(panel=list(panel), scores=s, best=best)); print(json.dumps(dict(panel=panel, best=best, lower=s[best]['lower'])), flush=True)
            if s[best]['lower'] < FLOOR: break
            panel.append(best)
        chain, admitted = [], []
        for x in panel:
            s = scores(admitted, [x], evaluation)[x]; v = verdict(s, usable); chain.append(dict(candidate=x, panel=list(admitted), verdict=v, **s))
            if v != 'ADMITTED': break
            admitted.append(x)
        final = crossfit(F, admitted, evaluation) if admitted else (np.zeros(len(evaluation)), np.zeros(len(evaluation)))
    result.update(selection=selection, design_order=panel, certification=chain, admitted=admitted,
                  verdict='UNDERPOWERED' if not usable else ('FIVE_SENSES' if len(admitted) >= FIVE else 'SENSORY_GAP'),
                  panel_bits=float(final[0].mean()), panel_fano_bits=fano(float(final[1].mean()), n),
                  complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
    (a.output/'report.json').write_text(json.dumps(result, indent=1)); print(json.dumps(dict(
        verdict=result['verdict'], admitted=admitted, usable=usable, panel_bits=result['panel_bits'], report=sha(a.output/'report.json'))), flush=True)


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '2'); main()
