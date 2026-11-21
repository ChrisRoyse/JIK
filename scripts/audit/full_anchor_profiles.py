"""Method-of-record profiles of all 14 instruments on a2-full-population-v1 (MNLM #12).

Per question and instrument: each row's set is every window vector of its chunks
(unit fp64); the profile is text.calyx_bits.maxsim_profiles (24 landmarks at a
fixed stride over the population's label-blind hash order); D1 pair readings are
MaxSim on 4,096 row pairs drawn once per question (seed 20261031). Nothing is
fitted and no label is read except to be copied into the output.

Inputs are pinned: the population report, the public window publication
(text.window_readings) and eight commissioned measurements with their plans
(senses.commissioned_windows). Every per-lens file hash is checked before use.

Runtime drift (informational, never a gate input): the six public lenses were
first measured on the Windows workstation; the 6,552 calibration500 chunks recur
here with identical text, so their window vectors are compared one to one.
Cost: O(n x 24) set comparisons per question and lens; lenses run in parallel.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"lens"))
from text.calyx_bits import unit, maxsim_profiles, LANDMARKS
from text.window_readings import load_chunks

SEED = 20261031
PAIRS = 4096
PUBLIC = ('e5-base-v2', 'all-mpnet-base-v2', 'pubmedbert-embeddings', 'finbert-mean', 'specter2-base', 'codebert-mean')
COMMISSIONED = ('cs-natural-history-v1', 'cs-patent-v1', 'cs-regulatory-v1', 'cs-science-v1',
                'cs-legal-v1', 'cs-biomedical-v1', 'cs-finance-v1', 'cs-software-v1')


def need(ok, code):
    if not ok: raise ValueError('MNLM_FULL_PROFILES_' + code)


def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def maxsim(a, b):
    s = a@b.T; return min(s.max(1).mean(), s.max(0).mean())


def readings(name, a):
    """(vectors, offsets, identity) for one lens, every file hash checked."""
    if name in PUBLIC:
        top = json.loads((a.public/'report.json').read_bytes())
        need(top['complete'] and top['calibration_report_sha256'] == a.population_pin, 'PUBLIC_REPORT')
        need(sha(a.public/name/'report.json') == top['lenses'][name]['report_sha256'], 'PUBLIC_LENS')
        rep = json.loads((a.public/name/'report.json').read_bytes())
        need(sha(a.public/name/'slots.npz') == rep['files']['slots.npz']['sha256'], 'PUBLIC_SLOTS')
        with np.load(a.public/name/'slots.npz', allow_pickle=False) as z: v, o = z['vectors'], z['offsets']
        return v, o, dict(lens_id=rep['lens_id'], runtime=rep['contract']['runtime'], platform=rep['contract']['platform'])
    plan, meas = a.commissioned/('plan-'+name), a.commissioned/name
    prep = json.loads((plan/'report.json').read_bytes()); rep = json.loads((meas/'report.json').read_bytes())
    need(prep['calibration_report_sha256'] == a.population_pin and rep['plan_report_sha256'] == sha(plan/'report.json')
         and rep['complete'] and prep['name'] == name, 'COMMISSIONED_REPORT')
    need(sha(meas/'vectors.npy') == rep['files']['vectors.npy']['sha256']
         and sha(plan/'offsets.npy') == prep['files']['offsets.npy']['sha256'], 'COMMISSIONED_FILES')
    return np.load(meas/'vectors.npy'), np.load(plan/'offsets.npy'), dict(lens_id=rep['lens_id'], runtime=rep['contract']['runtime'],
                                                                         platform=rep['contract']['platform'])


def one(args):
    name, a, plan = args; started = time.perf_counter()
    vectors, offsets, identity = readings(name, a)
    need(len(offsets) == plan['inputs']+1 and offsets[-1] == len(vectors), 'POPULATION')
    vectors = unit(vectors.astype(np.float64)); out = {}
    for key, q in plan['questions'].items():
        sets = [np.vstack([vectors[offsets[c]:offsets[c+1]] for c in chunks]) for chunks in q['chunks']]
        profile = maxsim_profiles(sets, q['rows'])
        need(profile.shape == (len(sets), LANDMARKS) and np.isfinite(profile).all(), 'PROFILE')
        pair = np.asarray([maxsim(sets[i], sets[j]) for i, j in q['pairs']])
        out[key] = dict(profile=profile, pair_readings=pair)
    return name, identity, out, time.perf_counter()-started


def drift(a, records):
    """Old win32 public windows vs new aiwonder windows on identical calibration500 chunks."""
    # The win32 run read a byte-different calibration report whose measured families' chunks are identical.
    old_records, old_sources = load_chunks(a.calibration500, sha(a.calibration500/'report.json'))
    win32 = json.loads((a.win32/'report.json').read_bytes())['sources']
    need({f: v['chunks_sha256'] for f, v in win32.items()} == {f: v['chunks_sha256'] for f, v in old_sources.items()},
         'WIN32_BINDING')
    new_index = {(r['entity'], r['chunk']): i for i, r in enumerate(records)}
    match = [(i, new_index[(r['entity'], r['chunk'])]) for i, r in enumerate(old_records)
             if (r['entity'], r['chunk']) in new_index and records[new_index[(r['entity'], r['chunk'])]]['text'] == r['text']]
    result = dict(old_inputs=len(old_records), identical_text_inputs=len(match))
    for name in PUBLIC:
        with np.load(a.win32/name/'slots.npz', allow_pickle=False) as z: ov, oo = z['vectors'], z['offsets']
        nv, no, _ = readings(name, a); cos = []; count_mismatch = 0
        for i, j in match:
            x, y = ov[oo[i]:oo[i+1]].astype(np.float64), nv[no[j]:no[j+1]].astype(np.float64)
            if len(x) != len(y): count_mismatch += 1; continue
            cos.extend((unit(x)*unit(y)).sum(1))
        cos = np.asarray(cos)
        result[name] = dict(window_count_mismatch=count_mismatch, windows=len(cos), min_cosine=float(cos.min()),
                            p01_cosine=float(np.quantile(cos, .01)), mean_cosine=float(cos.mean()),
                            win32_report_sha256=sha(a.win32/name/'report.json'))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('population', 'public', 'commissioned', 'calibration500', 'win32', 'output'):
        p.add_argument('--'+arg, type=Path, required=True)
    p.add_argument('--population-pin', required=True)
    a = p.parse_args(); need(not a.output.exists(), 'EXISTS'); started = time.perf_counter()
    records, sources = load_chunks(a.population, a.population_pin)
    by_row = {}
    for i, r in enumerate(records): by_row.setdefault((r['family'], r['row']), []).append(i)
    report = json.loads((a.population/'report.json').read_bytes()); plan = dict(inputs=len(records), questions={})
    labels = {}; meta = {}
    for family, spec in sorted(report['families'].items()):
        anchors = json.loads((a.population/family/'anchors.json').read_bytes())
        rows = [json.loads(l) for l in (a.population/family/'rows.jsonl').read_bytes().splitlines()]
        for prop in spec['ready']:
            key = family+'-'+prop; anchor = anchors[prop]; n = len(anchor['rows'])
            rng = np.random.default_rng(SEED); pairs = []
            while len(pairs) < PAIRS:
                i, j = (int(v) for v in rng.integers(0, n, 2))
                if i != j: pairs.append((i, j))
            plan['questions'][key] = dict(rows=anchor['rows'], chunks=[by_row[(family, r)] for r in anchor['rows']], pairs=pairs)
            labels[key] = np.asarray(anchor['labels'], dtype=np.int64)
            meta[key] = dict(entities=np.asarray([rows[r]['entity'] for r in anchor['rows']]),
                             groups=np.asarray([rows[r]['text_sha256'] for r in anchor['rows']]), pairs=np.asarray(pairs))
    names = PUBLIC+COMMISSIONED
    with ProcessPoolExecutor(min(len(names), 14)) as pool:
        results = list(pool.map(one, [(n, a, plan) for n in names]))
    a.output.mkdir(parents=True); identities = {}; seconds = {}; files = {}
    for key in plan['questions']:
        arrays = dict(labels=labels[key], **meta[key])
        for name, identity, out, s in results:
            arrays[name+'__profile'] = out[key]['profile']; arrays[name+'__pair_readings'] = out[key]['pair_readings']
        np.savez(a.output/(key+'.npz'), **arrays); files[key+'.npz'] = sha(a.output/(key+'.npz'))
    for name, identity, out, s in results: identities[name] = identity; seconds[name] = s
    value = dict(schema='full-anchor-profiles-v1', complete=True, population_report_sha256=a.population_pin, sources=sources,
                 method='chunk-window MaxSim, %d landmarks at fixed stride; %d D1 pairs, seed %d' % (LANDMARKS, PAIRS, SEED),
                 questions={k: dict(n=len(v['rows'])) for k, v in plan['questions'].items()}, instruments=identities,
                 files=files, runtime_drift=drift(a, records), code=sha(__file__), lens_seconds=seconds,
                 wall_seconds=time.perf_counter()-started, scientific_admission=False, acceptance='author-checked')
    (a.output/'report.json').write_text(json.dumps(value, indent=1))
    print(json.dumps(dict(questions=value['questions'], drift=value['runtime_drift']), indent=1))


if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1'); main()
