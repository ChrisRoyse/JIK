"""Pre-run check of model/wide_answer_trace.FullSnapPool on real queries (#30 recall). CPU only; no model is run.

Queries are the composed placements (event slots) and sampled codes persisted in the correct-mode traces of
the planned cohort (68db2eb4...), for a seeded sample of CASES cases; the per-sense variances are the
placement head's own buffers in the cohort's checkpoint. Every snap is brute-forced over its whole prefix
range (GATE = 1) and must pick the same row with the same float64 distance. Reported: candidates in range,
exact distances evaluated (the cost the bound leaves), depth, seconds per snap.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
COHORT = (ROOT/'planned-answer-cohort-full-v1-20261107', '68db2eb417b4e4e92b822237b6bdcd55242bd49d8539cbb76d22e4b1100d9c20')
CASES, SEED = 40, 20261109


def main():
    from model.wide_answer_trace import FullSnapPool, load_pool, replay
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--pool-pin', required=True)
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    a = p.parse_args(); need(not a.output.exists(), 'POOL_CHECK_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    need(file_sha(COHORT[0]/'report.json') == COHORT[1], 'POOL_CHECK_COHORT_PIN'); cohort = json.loads((COHORT[0]/'report.json').read_bytes())
    roster = tuple(json.loads(Path(json.loads((a.pool/'report.json').read_bytes())['pool']['path']).read_bytes())['roster'])
    pool = load_pool(a.pool, a.pool_pin, roster, 'cpu'); need(isinstance(pool, FullSnapPool), 'POOL_CHECK_KIND'); pool.GATE = 1
    from audit.wide_guard_calibration import CONT
    need(file_sha(CONT[0]/'report.json') == CONT[1] and cohort['full'] == CONT[1], 'POOL_CHECK_CHECKPOINT')
    ck = json.loads((CONT[0]/'report.json').read_bytes())['final_checkpoint']; need(file_sha(Path(ck['path'])) == ck['sha256'], 'POOL_CHECK_CHECKPOINT_FILE')
    state = torch.load(ck['path'], map_location='cpu', weights_only=False)['model']
    keys = sorted(k for k in state if '.assembled.' in k and k.split('.')[-1].startswith('variance_'))
    need(len(keys) == len(roster), 'POOL_CHECK_VARIANCES:'+','.join(keys)); variances = {n: state[k] for k in keys for n in [roster[int(k.split('_')[-1])]]}
    results = [r for r in cohort['results'] if r['status'] == 'generated']
    chosen = sorted(map(int, np.random.default_rng(SEED).choice(len(results), size=CASES, replace=False)))
    rows = []; t = time.perf_counter()
    for k in chosen:
        r = results[k]; case = COHORT[0]/'run'/r['path']; need(file_sha(case/'case.json') == r['pin'], 'POOL_CHECK_CASE_PIN')
        c = json.loads((case/'case.json').read_bytes()); tr = c['traces']['correct']
        for e in replay(case/tr['path'], tr['pin']):
            if e['kind'] != 'constellation': continue
            before = dict(pool.stats); tick = time.perf_counter()
            _, depth, row = pool.snap(e['slots'], e['codes'][0], variances)
            rows.append(dict(depth=depth, candidates=pool.stats['candidates']-before['candidates'], exact=pool.stats['exact']-before['exact'],
                             seconds=time.perf_counter()-tick))
    need(pool.stats['brute_force_checks'] == pool.stats['snaps'] == len(rows) > 0, 'POOL_CHECK_COVERAGE')
    cand = np.array([x['candidates'] for x in rows]); ex = np.array([x['exact'] for x in rows]); sec = np.array([x['seconds'] for x in rows])
    report = dict(schema='full-snap-pool-check-v1', complete=True, pool=a.pool_pin, cohort=COHORT[1], cases=CASES, seed=SEED, snaps=len(rows),
                  brute_force_agreement=len(rows), depth={str(d): int(sum(x['depth'] == d for x in rows)) for d in (1, 2, 3)},
                  candidates=dict(mean=float(cand.mean()), p99=float(np.percentile(cand, 99)), max=int(cand.max())),
                  exact=dict(mean=float(ex.mean()), p99=float(np.percentile(ex, 99)), max=int(ex.max()), fraction=float(ex.sum()/cand.sum())),
                  seconds_per_snap_cpu_including_brute_force=dict(mean=float(sec.mean()), p99=float(np.percentile(sec, 99))),
                  code=file_sha(Path(__file__)), seconds=time.perf_counter()-began, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(report=pin, **{k: report[k] for k in ('snaps', 'depth', 'candidates', 'exact')})), flush=True)


if __name__ == '__main__':
    main()
