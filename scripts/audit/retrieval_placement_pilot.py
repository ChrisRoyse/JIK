"""Predeclared retrieval-placement pilot: a context-weighted sampler over real atoms of the region (#29).

Written 2026-11-05 after placement-ceiling-v1 (report ceb08018...) and before this pilot was
trained or evaluated. That diagnostic measured, on 38,500 held-out DEVELOPMENT transitions with
the true region, that 4 uniform random real TRAIN atoms of the region (energy 1.1859) beat the
learned placement of w128-full (1.2167, lower on 58%), whose context use is small (shuffled
1.2380). This pilot asks whether weighting the region's real atoms by context beats uniform.

Candidates: atoms of the snap pool (wide-snap-pool-v1) in the deepest non-empty prefix of the
region code; a region larger than CAP keeps a subset fixed by its code (seeded, so every visit
sees the same candidates). Scorer: per sense, a query from the frozen w128-full hidden state of
that sense's lane and a key from the atom's normalised reading; logit = mean over senses of
<q, k>/sqrt(KEY). Query weights start at zero, so the untrained scorer is the uniform sampler.
Loss: the exact expected alpha=1 energy score of the categorical distribution (per-sense lanes
plus the joint typed-product term, the definition in model/native_stochastic_placement
.energy_loss), which is proper and differentiable in the weights. Training: TRAIN documents
outside the pool's documents (so no atom is its own candidate), seeded order, teacher forced
through frozen w128-full with the true region code, one document per AdamW step.
Gates (fail closed):
  0 exactness: on doc 5796 (3,210 atoms) for 64 transitions, the exact score of the uniform
    distribution over 8 candidates equals energy_loss(empirical=True) of those 8 atoms within 1e-9.
  1 untrained scorer: on the same transitions its exact score equals the uniform one exactly;
    and the cached collapsed form (one [K,K] matrix per region) equals the reference form on the
    full candidate sets within 1e-9.
  3 memory: one full update on doc 5796 (every transition) runs on a throwaway copy.
  2 reproduction: placement-ceiling-v1's loop, rerun here on its documents with its generator,
    reproduces that report's five means within 1e-6 relative before any new rule is read.
Evaluation on placement-ceiling-v1's 300 DEVELOPMENT documents and transitions: exact expected
energy of the uniform sampler (region_pool_exact), of retrieval, and of retrieval given another
document's hidden state (shuffled); a 4-draw retrieval estimate comparable to that report's
rules; mean normalised entropy of the weights. Predeclared reading: retrieval beats the uniform
region sampler iff its exact mean energy is lower; it uses context iff it is lower than its
shuffled control. Not a gate. CUDA only, under the GPU lease.
"""
import argparse
import copy
import json
import math
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from torch import nn
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.legal_complete_answer_consumer import prepare
from audit.placement_ceiling import RULES as CEILING_RULES, SAMPLES, NOISE_SEED, region
from audit.wide_capacity_pilot import ARMS, HELDOUT, PIPE, ROOT, SEED, WINDOW, hiddens
from audit.wide_decoding_check import SNAPPED, wide
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.native_stochastic_placement import energy_loss
from model.task_answer_training import extension
from model.wide_answer_trace import SnapPool
from text.constellation_corpus import file_sha, need

CEILING = (ROOT/'placement-ceiling-v1-20261104', 'ceb080186bc60db0bc3baa2e66e44eff0cf93cbc1c2a4f342548403e020135e9')
BASE = (ROOT/'wide-full-training-v1-20261104', 'e598b7e88b7d2733ae5d29cce3909c1c35457dbd83016f44f59ccd520a3541c1')
POOL = (ROOT/'wide-snap-pool-v1-20261104', '942f5a77d2bb53eb0ca327b748c2ebf70008d40ec500a6d69c47a72d1229f907')
CAP, KEY, LR, DECAY, CLIP, ORDER_SEED, DRAW_SEED, DOCS = 1024, 64, 1e-3, .01, 1., 20261111, 20261112, 8000
ARM = next(a for a in ARMS if a['name'] == 'w128-l2')


class Candidates:
    """Region -> fixed candidate indices into the pool, with cached pairwise distances (constants)."""
    def __init__(self, pool, variances, roster):
        self.pool, self.roster = pool, roster
        self.scale = {n: math.sqrt(768*float(variances[n])) for n in roster}; self.cache = {}; self.truncated = 0

    def __call__(self, code):
        idx, depth = region(self.pool, code); key = (depth, *map(int, code[:depth]))
        if key not in self.cache:
            if len(idx) > CAP:
                g = torch.Generator().manual_seed(int.from_bytes(json.dumps(key).encode(), 'little') % (1 << 62))
                idx = idx[torch.randperm(len(idx), generator=g)[:CAP].sort().values.to(idx.device)]; self.truncated += 1
            self.cache[key] = (idx, depth, collapse_pairs(self.pairwise(idx)))
        return self.cache[key]

    def pairwise(self, idx):
        return torch.stack([torch.cdist(self.pool.x[n][idx].double(), self.pool.x[n][idx].double(),
                                        compute_mode='donot_use_mm_for_euclid_dist')/self.scale[n] for n in self.roster])

    def target(self, idx, y):
        return torch.stack([torch.linalg.vector_norm(self.pool.x[n][idx].double()-y[n][0].double()[None], dim=1)/self.scale[n]
                            for n in self.roster])


def exact_full(p, d, D):
    """Exact expected alpha=1 energy score of categorical p over candidates: d [L,K], D [L,K,K] (reference form)."""
    p = p.double(); D = D.double(); L = len(d)
    lanes = d@p-.5*torch.einsum('j,ljk,k->l', p, D, p)
    dj = torch.linalg.vector_norm(d, dim=0)/math.sqrt(L); Dj = torch.linalg.vector_norm(D, dim=0)/math.sqrt(L)
    return lanes.mean()+dj@p-.5*p@Dj@p


def collapse_target(d):
    """Lane mean plus joint term of the target distances: the linear coefficient of the score."""
    return d.mean(0)+torch.linalg.vector_norm(d, dim=0)/math.sqrt(len(d))


def collapse_pairs(D):
    """The same for pairwise distances: one [K,K] float64 matrix per region, cached (a constant)."""
    return (D.mean(0)+torch.linalg.vector_norm(D, dim=0)/math.sqrt(len(D))).double()


def score(p, c, Q):
    """exact_full rearranged: c.p - p.Q.p/2. Saves only K-vectors and a reference to the cached Q."""
    p = p.double(); return c@p-.5*p@(Q@p)


def update(scorer, opt, rows, cands, roster, device, chunk=64):
    """One AdamW step on a document: mean exact score over its transitions, backward in chunks (same gradient)."""
    valid = [(h, code, y) for h, code, y in rows if all(len(y[n]) == 1 for n in roster)]
    if not valid: return None
    opt.zero_grad(set_to_none=True); total = 0.; uniform = []
    for g in range(0, len(valid), chunk):
        part = 0.
        for h, code, y in valid[g:g+chunk]:
            idx, _, Q = cands(code); c = collapse_target(cands.target(idx, y))
            part = part+score(scorer.logits(h, idx).softmax(0), c, Q)
            with torch.no_grad(): uniform.append(float(score(torch.full((len(idx),), 1/len(idx), device=device), c, Q)))
        part = part/len(valid); need(bool(torch.isfinite(part)), 'RETRIEVAL_NONFINITE'); part.backward(); total += float(part)
    norm = torch.nn.utils.clip_grad_norm_(scorer.parameters(), CLIP); opt.step()
    return total, float(np.mean(uniform)), float(norm), len(valid)


class Retrieval(nn.Module):
    def __init__(self, target, pool, roster, width):
        super().__init__(); self.roster = roster; torch.manual_seed(SEED+11)
        self.query = nn.ModuleDict({n: nn.Linear(width, KEY) for n in roster})
        self.key = nn.ModuleDict({n: nn.Linear(768, KEY) for n in roster})
        with torch.no_grad():
            for q in self.query.values(): q.weight.zero_(); q.bias.zero_()
        self.z = {n: ((pool.x[n]-getattr(target, 'center_'+str(i)))/getattr(target, 'variance_'+str(i)).sqrt()).detach()
                  for i, n in enumerate(roster)}

    def logits(self, hidden, idx):
        """hidden [1, L, width] of the frozen model; idx candidate pool indices."""
        return torch.stack([(self.key[n](self.z[n][idx])@self.query[n](hidden[0, i]))/math.sqrt(KEY)
                            for i, n in enumerate(self.roster)]).mean(0)


def transitions(model, item, request, device):
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    h = hiddens(model, frames, request, WINDOW)
    codes = item['codes'].to(device)
    return [(h[p:p+1], codes[p-(c-1)], frames[p+1]) for p in range(c-1, c-1+a)], frames


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--docs', type=int, default=DOCS)
    p.add_argument('--eval', type=int, default=300)
    a = p.parse_args(); need(not a.output.exists(), 'RETRIEVAL_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(CEILING[0]/'report.json') == CEILING[1] and file_sha(BASE[0]/'report.json') == BASE[1]
         and file_sha(POOL[0]/'report.json') == POOL[1] and file_sha(SNAPPED[0]/'report.json') == SNAPPED[1]
         and file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'RETRIEVAL_PINS')
    ceiling = json.loads((CEILING[0]/'report.json').read_bytes()); base = json.loads((BASE[0]/'report.json').read_bytes())
    pool_ref = json.loads((POOL[0]/'report.json').read_bytes())['pool']; snapped = json.loads((SNAPPED[0]/'report.json').read_bytes())
    need(ceiling['full'] == BASE[1] and ceiling['pool'] == POOL[1] and ceiling['heldout'] == HELDOUT[1], 'RETRIEVAL_CEILING_INPUTS')
    gpu_ready(a.output); take_lease('29', 'retrieval-placement-pilot'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = base['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        placement = model.placement['assembled']; variances = placement.variances(); roster = tuple(target.roster)
        pool = SnapPool(Path(pool_ref['path']), pool_ref['sha256'], roster, device); corpus, *_ = prepare(ROOT)
        cands = Candidates(pool, variances, roster); scorer = Retrieval(target, pool, roster, ARM['width']).to(device)
        result = dict(schema='retrieval-placement-pilot-v1', ceiling=CEILING[1], base=BASE[1], pool=POOL[1], cap=CAP, key=KEY,
                      lr=LR, decay=DECAY, clip=CLIP, order_seed=ORDER_SEED, draw_seed=DRAW_SEED, documents_trained=a.docs,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/retrieval_placement_pilot.py', 'audit/placement_ceiling.py', 'model/native_stochastic_placement.py')})
        # Gates 0 and 1 on the largest TRAIN document.
        item, request, _ = corpus.example(5796, fitting=True); need(len(item['context'])+len(item['answers']) == 3210, 'RETRIEVAL_GATE_DOC')
        rows, _ = transitions(model, item, request, device); gap0 = gap1 = gapc = 0.; checked = 0
        with torch.no_grad():
            for h, code, y in rows:
                if checked == 64: break
                if any(len(y[n]) != 1 for n in roster): continue
                idx, _, Q = cands(code)
                if len(idx) < 8: continue
                sub = torch.arange(8, device=device); i8 = idx[sub]
                d8 = cands.target(i8, y); D8 = torch.stack([torch.cdist(pool.x[n][i8].double(), pool.x[n][i8].double(),
                                                            compute_mode='donot_use_mm_for_euclid_dist')/cands.scale[n] for n in roster])
                u = torch.full((8,), 1/8, dtype=torch.float64, device=device)
                ref = float(energy_loss([{n: pool.x[n][i8][:, None].double() for n in roster}], [y], variances, empirical=True)['loss'])
                gap0 = max(gap0, abs(float(exact_full(u, d8, D8))-ref),
                           abs(float(score(u, collapse_target(d8), collapse_pairs(D8)))-ref))
                full_u = torch.full((len(idx),), 1/len(idx), device=device); dfull = cands.target(idx, y)  # float32, as the softmax
                c = collapse_target(dfull); w = scorer.logits(h, idx).softmax(0)
                gapc = max(gapc, abs(float(score(w, c, Q))-float(exact_full(w, dfull, cands.pairwise(idx)))))
                gap1 = max(gap1, abs(float(score(w, c, Q))-float(score(full_u, c, Q))))
                checked += 1
        result['gate0'] = dict(document=5796, transitions=checked, max_abs=gap0, cached_collapsed_vs_full=gapc, tolerance=1e-9)
        result['gate1'] = dict(document=5796, transitions=checked, max_abs=gap1)
        print(json.dumps(dict(gate0=result['gate0'], gate1=result['gate1'])), flush=True)
        need(checked == 64 and gap0 <= 1e-9 and gapc <= 1e-9, 'RETRIEVAL_GATE0_EXACT_SCORE')
        need(gap1 <= 1e-12, 'RETRIEVAL_GATE1_UNTRAINED_NOT_UNIFORM')
        # Gate 3: one full update on doc 5796 (every transition) on a throwaway copy fits in memory.
        probe = copy.deepcopy(scorer); torch.cuda.reset_peak_memory_stats()
        out = update(probe, torch.optim.AdamW(probe.parameters(), lr=LR, weight_decay=DECAY), rows, cands, roster, device)
        result['gate3'] = dict(document=5796, transitions=out[3], loss=out[0], peak_cuda_bytes=torch.cuda.max_memory_allocated())
        print(json.dumps(dict(gate3=result['gate3'])), flush=True); del probe
        need(out[3] >= 3000, 'RETRIEVAL_GATE3_DOCUMENT')
        # Training.
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); excluded = set(snapped['pool_documents'])
        order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train) if int(d) not in excluded][:a.docs]
        opt = torch.optim.AdamW(scorer.parameters(), lr=LR, weight_decay=DECAY); log = []; t = time.perf_counter()
        with (a.output/'train.jsonl').open('w') as f:
            for step, d in enumerate(order):
                item, request, _ = corpus.example(d, fitting=True); rows, _ = transitions(model, item, request, device)
                out = update(scorer, opt, rows, cands, roster, device)
                if out is None: continue
                log.append(out[:3])
                if (step+1) % 500 == 0 or step+1 == len(order):
                    row = dict(step=step+1, seconds=round(time.perf_counter()-t), loss=float(np.mean([x[0] for x in log])),
                               uniform=float(np.mean([x[1] for x in log])), grad_norm=float(np.mean([x[2] for x in log])))
                    f.write(json.dumps(row)+'\n'); f.flush(); print(json.dumps(row), flush=True); log = []
        torch.save({k: v.cpu() for k, v in scorer.state_dict().items()}, a.output/'scorer.pt')
        result['scorer'] = file_sha(a.output/'scorer.pt'); result['train_seconds'] = time.perf_counter()-t
        result['train_documents'] = dict(count=len(order), first=order[:5], pool_documents_excluded=len(excluded))
        # Evaluation: the placement-ceiling-v1 loop verbatim (gate 2), then the new rules on a separate generator.
        heldout = json.loads((HELDOUT[0]/'report.json').read_bytes()); docs = heldout['documents']['development'][:a.eval]
        need(docs == ceiling['documents'], 'RETRIEVAL_EVAL_DOCUMENTS')
        gen = torch.Generator(device=device).manual_seed(NOISE_SEED); draw = torch.Generator(device=device).manual_seed(DRAW_SEED)
        energies = {r: [] for r in CEILING_RULES}; new = {r: [] for r in ('region_pool_exact', 'retrieval_exact',
                    'retrieval_shuffled_exact', 'retrieval_sampled4', 'entropy_ratio')}
        skipped = 0; previous = None; scorer.eval()
        for d in docs:
            item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'RETRIEVAL_SIDE')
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
                    rows_ = [{n: 1 for n in roster}]; base_ = target.reconstruct(target.values(code), rows_)[0]
                    energies['centroid'].append(e({n: base_[n][None].expand(2, -1, -1) for n in roster}, True))
                    idx, depth = region(pool, codes[index])
                    pick = idx[torch.randint(len(idx), (SAMPLES,), generator=gen, device=device)]
                    energies['region_pool'].append(e({n: pool.x[n][pick][:, None] for n in roster}))
                    dist = sum(((pool.x[n][idx]-y[n])**2).sum(1)/(768*float(variances[n])) for n in roster)
                    best = idx[dist.argmin()]
                    energies['nearest_pool'].append(e({n: pool.x[n][best][None, None].expand(2, -1, -1) for n in roster}, True))
                    # New rules (separate generator; nothing above depends on them).
                    cidx, _, Q = cands(codes[index]); cc = collapse_target(cands.target(cidx, y))
                    w = scorer.logits(hidden, cidx).softmax(0)
                    new['region_pool_exact'].append(float(score(torch.full((len(cidx),), 1/len(cidx), device=device), cc, Q)))
                    new['retrieval_exact'].append(float(score(w, cc, Q)))
                    new['retrieval_shuffled_exact'].append(float(score(scorer.logits(other, cidx).softmax(0), cc, Q))
                                                           if other is not None else None)
                    take = cidx[torch.multinomial(w, SAMPLES, replacement=True, generator=draw)]
                    new['retrieval_sampled4'].append(e({n: pool.x[n][take][:, None] for n in roster}))
                    new['entropy_ratio'].append(float(-(w*w.clamp_min(1e-30).log()).sum()/math.log(len(cidx))) if len(cidx) > 1 else 1.)
            previous = hs
        mean = {r: float(np.mean([v for v in energies[r] if v is not None])) for r in CEILING_RULES}
        reproduced = {r: abs(mean[r]-ceiling['mean'][r])/abs(ceiling['mean'][r]) for r in CEILING_RULES}
        result['gate2'] = dict(reproduced_relative=reproduced, tolerance=1e-6, transitions=len(energies['model']),
                               ceiling_transitions=ceiling['transitions'])
        print(json.dumps(dict(gate2=result['gate2'])), flush=True)
        need(len(energies['model']) == ceiling['transitions'] and max(reproduced.values()) <= 1e-6, 'RETRIEVAL_GATE2_CEILING_NOT_REPRODUCED')
        keep = [i for i, v in enumerate(new['retrieval_shuffled_exact']) if v is not None]
        nm = {r: float(np.mean([v for v in new[r] if v is not None])) for r in new}
        lower = lambda x, y, rows: float(np.mean([x[i] < y[i] for i in rows]))
        allrows = range(len(new['retrieval_exact']))
        result.update(evaluation=dict(
            transitions=len(new['retrieval_exact']), skipped_multiwindow=skipped, ceiling_mean=mean, mean=nm,
            retrieval_lower_than_uniform=lower(new['retrieval_exact'], new['region_pool_exact'], allrows),
            retrieval_lower_than_shuffled=lower(new['retrieval_exact'], new['retrieval_shuffled_exact'], keep),
            retrieval_sampled4_lower_than_model=lower(new['retrieval_sampled4'], energies['model'], allrows),
            retrieval_sampled4_lower_than_region_pool=lower(new['retrieval_sampled4'], energies['region_pool'], allrows),
            mean_rows_with_shuffled={r: float(np.mean([new[r][i] for i in keep])) for r in
                                     ('retrieval_exact', 'retrieval_shuffled_exact', 'region_pool_exact')},
            truncated_regions=cands.truncated, cached_regions=len(cands.cache)),
            reading=dict(retrieval_beats_uniform=nm['retrieval_exact'] < nm['region_pool_exact'],
                         retrieval_uses_context=float(np.mean([new['retrieval_exact'][i] for i in keep]))
                         < float(np.mean([new['retrieval_shuffled_exact'][i] for i in keep]))),
            documents=docs, complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, **result['evaluation'])), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
