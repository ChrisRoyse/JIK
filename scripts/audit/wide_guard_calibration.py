"""Predeclared per-slot snap-agreement guard for the wide predictor: calibration on TRAIN atoms (#29).

Written 2026-11-08 after length-separated-readout-planned-full-v1 (report 3d5f2b6b...) and before
any guard value was computed. In planned_snap decoding each generated atom is the model's composed
slots (one per lens), and the atom fed back into the history is the nearest real TRAIN atom of the
sampled region (model/wide_answer_trace.SnapPool). That real atom's slots are the frozen lenses'
own measurements of a real text. The guard asks, per lens: does the real meaning the output landed
on measure as what the model composed? Agreement a_k = model/complete_answer_scores.native_similarity
(the readout's similarity, unchanged) between the composed slot k and the snapped atom's slot k.
A slot passes iff a_k >= tau_k; an atom is accepted iff every slot passes; otherwise it is refused.
There is no surface renderer in this line, so this is not the text round-trip guard of #25; it is
the same per-slot rule applied to the meaning the output actually landed on.
Calibration (this script, CPU only, TRAIN only): for the answer atoms of DOCS seeded TRAIN documents
outside the snap pool's documents, the TRUE atom is snapped with its TRUE region code by the
generation rule (SnapPool.snap, the continued model's placement variances read from its pinned
checkpoint), and a_k is measured between the true slots and the snapped atom's slots. tau_k is the
QUANTILE-th percentile (numpy linear) of a_k: the fixed lower-10th-percentile rule of the #25 guard
diagnostics. Nothing is fitted to any evaluation case, reference or score. The snap of the true atom
is never the atom itself (its document is outside the pool).
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from audit.legal_complete_answer_consumer import prepare
from claims.process_conditions import write_committed
from model.complete_answer_scores import native_similarity
from model.legal_complete_answer_plan import SIDES
from model.wide_answer_trace import SnapPool
from text.constellation_corpus import file_sha, need

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
POOL = ROOT/'wide-snap-pool-v1-20261104'
CONT = (ROOT/'wide-continue-training-v1-20261105', 'f8fa782ea43519030e0bfc4c635031edfdfe0ef4162e44b0f1c3a021d06ad713')
DOCS, SEED, QUANTILE = 2000, 20261108, 10.
SCHEMA = 'wide-guard-calibration-v1'


def variances(path, pin, roster):
    """The continued model's per-lens placement variances, in roster order, from its pinned checkpoint."""
    need(file_sha(path) == pin, 'GUARD_CHECKPOINT_PIN')
    state = torch.load(path, map_location='cpu', weights_only=True)['model']
    order = [k.split('.')[1] for k in state if k.startswith('projectors.') and k.endswith('.center')]
    need(tuple(order) == tuple(roster), 'GUARD_ROSTER_ORDER')
    out = {n: state[f'placement.assembled.variance_{i}'] for i, n in enumerate(roster)}
    need(all(v.shape == () and float(v) > 0 for v in out.values()), 'GUARD_VARIANCES')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--pool-pin', required=True, help='sha256 of wide-snap-pool-v1 pool.pt (the planned cohort used it)')
    p.add_argument('--docs', type=int, default=DOCS, help='smoke only when different from DOCS')
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    a = p.parse_args(); need(not a.output.exists(), 'GUARD_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    torch.set_num_threads(32)
    need(file_sha(CONT[0]/'report.json') == CONT[1], 'GUARD_CONTINUED_PIN')
    cont = json.loads((CONT[0]/'report.json').read_bytes()); ck = cont['final_checkpoint']
    pool_report = json.loads((POOL/'report.json').read_bytes())
    need(pool_report['pool']['sha256'] == a.pool_pin, 'GUARD_POOL_REPORT')
    roster = tuple(pool_report['roster'])
    pool = SnapPool(Path(pool_report['pool']['path']), a.pool_pin, roster, 'cpu')
    var = variances(Path(ck['path']), ck['sha256'], roster)
    corpus, *_ = prepare(ROOT)
    train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); excluded = set(pool_report['pool_documents'])
    order = [int(d) for d in np.random.default_rng(SEED).permutation(train) if int(d) not in excluded][:a.docs]
    need(len(order) == a.docs, 'GUARD_TRAIN_DOCUMENTS')
    rows = []; depths = {}; t = time.perf_counter()
    for k, d in enumerate(order):
        item, _, _ = corpus.example(d, fitting=False); need(item['side'] == 'train', 'GUARD_TRAIN_SIDE')
        for j, frame in enumerate(item['answers']):
            snapped, depth, best = pool.snap(frame, item['codes'][j], var)
            rows.append([native_similarity(frame[n], snapped[n]) for n in roster]); depths[depth] = depths.get(depth, 0)+1
        if (k+1) % 200 == 0 or k+1 == len(order):
            print(json.dumps(dict(documents=k+1, atoms=len(rows), seconds=round(time.perf_counter()-t))), flush=True)
    A = np.array(rows, dtype=np.float64); need(A.ndim == 2 and A.shape[1] == len(roster) and np.isfinite(A).all(), 'GUARD_AGREEMENT')
    np.save(a.output/'agreement.npy', A)
    tau = {n: float(np.percentile(A[:, i], QUANTILE)) for i, n in enumerate(roster)}
    passed = A >= np.array([tau[n] for n in roster])[None]
    result = dict(schema=SCHEMA, complete=True, smoke=a.docs != DOCS, continued=CONT[1], checkpoint=ck['sha256'],
                  pool=a.pool_pin, roster=list(roster), variances={n: float(v) for n, v in var.items()},
                  documents=len(order), first=order[:5], seed=SEED, pool_documents_excluded=len(excluded), atoms=len(A),
                  snap_depths={str(k): v for k, v in sorted(depths.items())}, quantile=QUANTILE, tau=tau,
                  agreement={n: dict(mean=float(A[:, i].mean()), p10=tau[n], median=float(np.median(A[:, i])),
                                     p90=float(np.percentile(A[:, i], 90))) for i, n in enumerate(roster)},
                  calibration_slot_pass={n: float(passed[:, i].mean()) for i, n in enumerate(roster)},
                  calibration_all_slot_accept=float(passed.all(1).mean()),
                  agreement_file=file_sha(a.output/'agreement.npy'),
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                        ('audit/wide_guard_calibration.py', 'model/wide_answer_trace.py', 'model/complete_answer_scores.py')},
                  seconds=time.perf_counter()-began, gpu_used=False, acceptance='author-checked', train_only=True)
    need(not torch.cuda.is_initialized(), 'GUARD_CUDA_USED')
    pin = write_committed(a.output/'report.json', result)
    print(json.dumps(dict(complete=True, report=pin, tau=tau, all_slot_accept=result['calibration_all_slot_accept'])), flush=True)


if __name__ == '__main__':
    main()
