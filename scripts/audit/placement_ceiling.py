"""Predeclared placement-ceiling diagnostic for the wide answer predictor (#29).

Written 2026-11-04 before any number below was computed. wide-capacity-pilot-v2 measured that
native placement barely uses context (best correct-vs-shuffled gap 0.015 of ~1.23 energy).
Placement emits the frozen region centroid plus a learned residual; this asks whether the
residual adds anything beyond the region, and how much any placement could add. On the first
EVAL DEVELOPMENT documents of heldout-teacher-forced-v1, teacher-forced through w128-full, at
every answer transition whose target has one window per sense (the snap pool's shape), with
the TRUE region code, the same energy score (alpha=1, the training loss) is computed for:
  model          the placement, 4 noise samples (the training estimator)
  shuffled       the same, hidden state from the previous document at the same index
  centroid       the frozen region reconstruction alone (point mass)
  region_pool    4 random real TRAIN atoms from the true region (deepest non-empty prefix of
                 the snap pool, wide-snap-pool-v1): a context-free empirical region model
  nearest_pool   the real TRAIN atom nearest the target in that region (point mass): a
                 retrieval ceiling that reads the target, never a decoder
Reported per rule: mean energy and, per pair of rules, the fraction of transitions where the
first is lower. Not a gate. CUDA only, under the GPU lease.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.legal_complete_answer_consumer import prepare
from audit.wide_capacity_pilot import ARMS, HELDOUT, PIPE, ROOT, SEED
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.native_device_transport import transfer
from model.native_stochastic_placement import energy_loss
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from model.wide_answer_trace import SnapPool
from text.constellation_corpus import file_sha, need

ARM = next(a for a in ARMS if a['name'] == 'w128-l2')
RULES = ('model', 'shuffled', 'centroid', 'region_pool', 'nearest_pool')
SAMPLES, NOISE_SEED = 4, 20261108


def region(pool, code):
    for depth in range(len(code), 0, -1):
        index = (pool.codes[:, :depth] == code[None, :depth]).all(1).nonzero()[:, 0]
        if len(index): return index, depth
    raise ValueError('PLACEMENT_CEILING_EMPTY_REGION')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--full', type=Path, required=True)
    p.add_argument('--full-pin', required=True); p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--pool-pin', required=True); p.add_argument('--eval', type=int, default=300)
    a = p.parse_args(); need(not a.output.exists(), 'PLACEMENT_CEILING_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(HELDOUT[0]/'report.json') == HELDOUT[1] and file_sha(a.full/'report.json') == a.full_pin
         and file_sha(a.pool/'report.json') == a.pool_pin, 'PLACEMENT_CEILING_PINS')
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes()); full = json.loads((a.full/'report.json').read_bytes())
    pool_ref = json.loads((a.pool/'report.json').read_bytes())['pool']
    gpu_ready(a.output); take_lease('29', 'placement-ceiling'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = full['final_checkpoint']; need(file_sha(Path(ck['path'])) == ck['sha256'], 'PLACEMENT_CEILING_CHECKPOINT')
        model = WideAnswerModel(target, target_pin=target_pin, width=ARM['width'], heads=ARM['heads'], layers=ARM['layers'],
                                seed=SEED).to(device)
        model.load_state_dict(torch.load(ck['path'], map_location='cpu', weights_only=False)['model'], strict=True)
        model.eval().requires_grad_(False); placement = model.placement['assembled']; variances = placement.variances()
        pool = SnapPool(Path(pool_ref['path']), pool_ref['sha256'], target.roster, device); roster = tuple(target.roster)
        corpus, *_ = prepare(ROOT); gen = torch.Generator(device=device).manual_seed(NOISE_SEED)
        energies = {r: [] for r in RULES}; depths = []; skipped = 0; previous = None
        for d in heldout['documents']['development'][:a.eval]:
            item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'PLACEMENT_CEILING_SIDE')
            frames = transfer((*item['context'], *item['answers']), device); c, n_ans = len(item['context']), len(item['answers'])
            codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
            stream = bind_concat(model.stream(), model.request_projection, request); state = None; hs = []
            with torch.no_grad():
                for position, frame in enumerate(frames):
                    hidden, state = stream.step((frame,), context='ceiling', offset=position, state=state, detach_history=True)
                    if position < c-1: continue
                    index = position-(c-1); hs.append(hidden)
                    if index == n_ans: continue
                    y = frames[position+1]
                    if any(len(y[n]) != 1 for n in roster): skipped += 1; continue
                    code = codes[index:index+1]; cnt = {n: x[index:index+1] for n, x in counts.items()}
                    noise = torch.randn(1, SAMPLES, placement.noise_width, generator=gen, device=device)
                    e = lambda s, emp=False: float(energy_loss([s], [y], variances, empirical=emp)['loss'])
                    energies['model'].append(e(placement(hidden, code, cnt, noise, target=target)[0]))
                    other = previous[min(index, len(previous)-1)] if previous else None
                    energies['shuffled'].append(e(placement(other, code, cnt, noise, target=target)[0]) if other is not None else None)
                    rows = [{n: 1 for n in roster}]; base = target.reconstruct(target.values(code), rows)[0]
                    energies['centroid'].append(e({n: base[n][None].expand(2, -1, -1) for n in roster}, True))
                    idx, depth = region(pool, codes[index]); depths.append(depth)
                    pick = idx[torch.randint(len(idx), (SAMPLES,), generator=gen, device=device)]
                    energies['region_pool'].append(e({n: pool.x[n][pick][:, None] for n in roster}))
                    dist = sum(((pool.x[n][idx]-y[n])**2).sum(1)/(768*float(variances[n])) for n in roster)
                    best = idx[dist.argmin()]
                    energies['nearest_pool'].append(e({n: pool.x[n][best][None, None].expand(2, -1, -1) for n in roster}, True))
            previous = hs
        keep = [i for i, v in enumerate(energies['shuffled']) if v is not None]
        mean = {r: float(np.mean([v for v in energies[r] if v is not None])) for r in RULES}
        same = {r: float(np.mean([energies[r][i] for i in keep])) for r in RULES}
        lower = {f'{x}<{y}': float(np.mean([energies[x][i] < energies[y][i] for i in keep]))
                 for x in RULES for y in RULES if x != y}
        result = dict(schema='placement-ceiling-v1', full=a.full_pin, pool=a.pool_pin, heldout=HELDOUT[1], rules=RULES,
                      documents=heldout['documents']['development'][:a.eval], transitions=len(energies['model']),
                      skipped_multiwindow=skipped, region_depth=dict(zip(*np.unique(depths, return_counts=True))) if depths else {},
                      mean=mean, mean_rows_with_shuffled=same, rows_with_shuffled=len(keep), fraction_lower=lower,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/placement_ceiling.py', 'model/wide_answer_trace.py', 'model/native_stochastic_placement.py')},
                      complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        result['region_depth'] = {str(int(k)): int(v) for k, v in result['region_depth'].items()}
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, mean=mean)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
