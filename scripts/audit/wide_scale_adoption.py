"""Predeclared adoption test of a scaled wide predictor against the deployed one (#30, comment 6751003973 step 2).

Written 2026-11-10 while the candidate (w512-l8 at 1e-4, three epochs) was at update 2,000 of 274,620: no
evaluation of it existed. Both models are scored by audit/wide_exact_eval.py on the same 1,000 DEVELOPMENT
documents of heldout-teacher-forced-v1 with the same pool and seeds. The candidate is adopted iff its
exact-next-sentence rate is higher than the deployed model's and the paired 95% lower bound of the difference
(document-cluster bootstrap, BOOT resamples, BOOT_SEED) is > 0. The region reading (all three sampled codes
right) is reported beside it and decides nothing. Controls: the deployed evaluation paired with itself must
give exactly 0 [0, 0]; a candidate evaluation whose model pin is not --candidate's is refused.
CPU only; reads persisted rows; every input is pinned.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from audit.wide_scale_decision import BOOT, BOOT_SEED, READINGS, load, paired, rate
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--deployed', required=True, help='dir:pin of the deployed model exact eval'); p.add_argument('--evaluation', required=True, help='dir:pin of the candidate exact eval')
    p.add_argument('--candidate', required=True, help='pin of the candidate training report')
    a = p.parse_args(); need(not a.output.exists(), 'SCALE_ADOPTION_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    split = lambda s: (Path(s.rsplit(':', 1)[0]), s.rsplit(':', 1)[1])
    dep, dep_docs, dep_rows = load(*split(a.deployed)); new, new_docs, new_rows = load(*split(a.evaluation))
    need(new['full'] == a.candidate and new['full'] != dep['full'], 'SCALE_ADOPTION_CANDIDATE')
    need(np.array_equal(dep_docs, new_docs) and len(new_docs) == 1000 and new['pool'] == dep['pool'] and new['heldout'] == dep['heldout'] and new['seed'] == dep['seed']
         and [len(x) for x in new_rows] == [len(x) for x in dep_rows], 'SCALE_ADOPTION_PAIRING')
    k = np.random.default_rng(BOOT_SEED).integers(0, len(dep_docs), size=(BOOT, len(dep_docs)))
    readings = {n: dict(deployed=rate(dep_rows, f), candidate=rate(new_rows, f), difference=paired(new_rows, dep_rows, f, k), control=paired(dep_rows, dep_rows, f, k))
                for n, f in READINGS.items()}
    need(all(r['control']['delta'] == 0 and r['control']['ci'] == [0., 0.] for r in readings.values()), 'SCALE_ADOPTION_CONTROL')
    e = readings['exact']; adopted = bool(e['candidate'] > e['deployed'] and e['difference']['ci'][0] > 0)
    out = dict(schema='wide-scale-adoption-v1', candidate=a.candidate, deployed=dep['full'], evaluations=dict(candidate=split(a.evaluation)[1], deployed=split(a.deployed)[1]),
               documents=len(dep_docs), transitions=int(sum(len(r) for r in dep_rows)), boot=BOOT, boot_seed=BOOT_SEED, readings=readings,
               rule='adopted iff exact rate higher and paired 95% lower bound > 0', adopted=adopted, code=file_sha(Path(__file__)), complete=True, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', out)
    print(json.dumps(dict(report=pin, adopted=adopted, exact=e)), flush=True)


if __name__ == '__main__':
    main()
