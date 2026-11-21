"""In-region pick scorer C1 over the full snap pool, as predeclared on #30 (comment 6780747928).

Written 2026-11-10 after wide-scale-adoption-v1 (79d0900b...) kept w128-l2-e3 deployed and the region probe
(wide-region-probe-reference-v1, 1f3ade9e...) measured pick headroom 17.3x against region 1.41x.
Predictor: the deployed w128-l2-e3 (CONT), frozen. Today's pick (model/wide_answer_trace.FullSnapPool.snap):
the pool row nearest to one placement sample q (window mean), d(x) = sum_n w_n ||x_n - q_n||^2, w_n = 1/(768 var_n),
inside the deepest non-empty prefix of the region code.
C1: score(x) = -d(x) + sum_n 2 w_n <A_n h_n, x_n>, h_n the predictor's lane n (width 128), A_n 128 -> 768 per lens,
no bias, zero at initialisation. Expanding the square, score(x) = -sum_n w_n ||x_n - (q_n + A_n h_n)||^2 + a term
that does not depend on x: C1 ranks rows exactly as the snap does for the shifted query q_n + A_n h_n. So the
pick is made by FullSnapPool.snap itself (exact float64 distances, certified bounds, brute-force gate, lowest row
on ties) given the sample shifted by A_n h_n; with A = 0 the sample is passed unchanged and the pick is today's.
Typed per lens: one query shift per sense, scores summed with the snap's own weights.
Training (true region given): TRAIN documents of a seeded permutation (not the evaluation documents, which are
DEVELOPMENT), each answer transition whose true next uid is a pool row of the true leaf. Softmax cross-entropy of
logits -d'(x)/tau over every row of the leaf, d' with the shifted query on the GPU int8 copy of the rows (s * q8),
log tau learned (it cannot change a ranking). Rows whose uid occurs in the same TRAIN document, other than the
target, are removed from the candidates (DEVELOPMENT documents are not in the pool, so no document-identity
shortcut exists there). One pass over the transitions, batches of one leaf, seeded batch order, AdamW.
Evaluation: audit/wide_exact_eval.py's teacher-forced pass on the same 1,000 DEVELOPMENT documents, seeds and pool;
per transition the untrained (identity) and trained picks under the sampled region, both under the oracle region,
and the trained pick with h from another document (shuffled: the previous document of the list, the first takes
the last; transition index clipped).
Controls (fail closed or reported as predeclared):
  identity    untrained columns equal wide-exact-eval-1000-reference-v1 rows (f25b53c0...) exactly and the oracle
              column equals wide-region-probe-reference-v1's oracle column exactly; otherwise refused.
  shuffled    paired delta (shuffled - today) with 95% lower bound > 0 means the gain does not need context:
              UNDERPOWERED, no decision.
  leakage     the pool report is train_only; every evaluation document is DEVELOPMENT; no training batch offers a
              removed row (counted, must be 0) and no target is removed.
Decision: C1 replaces the snap iff its sampled-region exact rate is higher than today's and the paired 95% lower
bound is > 0 (document-cluster bootstrap, BOOT, BOOT_SEED of wide_exact_eval). The oracle-region rate is reported.
Cost (issue #5, measured census): N = 5,023,079 rows in 2,087 leaves (median 1,424, p99 13,670, max 38,235); a
training batch reads its leaf once (6 x R x 768 int8 on the GPU, the index the snap already loads) and costs
6 x B x R x 768 multiply-adds; features (h, q) are computed once per transition and held on the host in float16.
The largest leaf is stepped first (time and peak memory recorded). CUDA only, under the GPU lease.
"""
import argparse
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
from audit.wide_exact_eval import BOOT, BOOT_SEED, FULL_POOL, SEED, reference_uids
from model.concat_prefix_stream import bind_concat
from model.native_device_transport import transfer
from text.constellation_corpus import file_sha, need

CONT = (Path('/zfs/archive/mnlm/evidence/fsv/29/wide-continue-training-v1-20261105'),
        'f8fa782ea43519030e0bfc4c635031edfdfe0ef4162e44b0f1c3a021d06ad713')
BASELINE = (Path('/zfs/archive/mnlm/evidence/fsv/30/wide-exact-eval-1000-reference-v1-20261109'),
            'f25b53c0252c05f85eb379338fc6fa873c4a641a0e4f34a21bf0c1eba709653c')
PROBE = (Path('/zfs/archive/mnlm/evidence/fsv/30/wide-region-probe-reference-v1-20261110'),
         '1f3ade9e')  # prefix; the full pin is checked against the CLI value
DOCS, ORDER_SEED, BATCH, LR, DECAY, CLIP, WINDOW = 24000, 20261113, 256, 1e-3, .01, 1., 64
COLUMNS = ('exact', 'reachable', 'region1', 'region2', 'region3', 'depth', 'oracle_exact',
           'c1_exact', 'c1_depth', 'c1_oracle_exact', 'shuffled_exact')


class Shift(nn.Module):
    """A_n: lane n of the predictor state (width) -> a shift of sense n's query (768). Zero at initialisation."""
    def __init__(self, roster, width):
        super().__init__(); self.roster = tuple(roster)
        self.a = nn.ParameterDict({n: nn.Parameter(torch.zeros(768, width)) for n in roster})
        self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, h):  # h (b, lanes, width) -> {n: (b, 768)}
        return {n: h[:, i]@self.a[n].T for i, n in enumerate(self.roster)}

    def zero(self):
        return all(bool((p == 0).all()) for p in self.a.values())


def features(model, item, request, uids, row_of, pool_codes, target, device, gen):
    """Per kept transition: (h lanes, q per sense, row, leaf lo, leaf hi) under the TRUE region code."""
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    codes = torch.as_tensor(np.asarray(item['codes']), dtype=torch.int64, device=device)
    counts = {n: torch.as_tensor(np.asarray(x), dtype=torch.int64, device=device) for n, x in item['counts'].items()}
    placement = model.placement['assembled']; stream = bind_concat(model.stream(), model.request_projection, request)
    state, hs = None, []
    for start in range(0, len(frames)-1, WINDOW):
        h, state = stream.step(tuple(frames[start:min(start+WINDOW, len(frames)-1)]), context='pick', offset=start, state=state, detach_history=True)
        hs.append(h)
    hidden = torch.cat(hs)[c-1:]; need(len(hidden) == a and len(uids) == a, 'PICK_FEATURE_ROWS')
    rows = row_of[np.asarray(uids, dtype=np.int64)]; same = (pool_codes[torch.from_numpy(np.maximum(rows, 0))] == codes.cpu()).all(1).numpy()
    keep = [i for i in range(a) if rows[i] >= 0 and same[i]]
    if not keep: return None, a
    out_h, out_q = [], []
    for g in range(0, len(keep), 64):
        idx = torch.tensor(keep[g:g+64], device=device)
        noise = torch.randn(len(idx), 1, placement.noise_width, generator=gen, device=device)
        sample = placement(hidden[idx], codes[idx], {n: x[idx] for n, x in counts.items()}, noise, target=target)
        out_h.append(hidden[idx].half().cpu()); out_q.append(torch.stack([torch.stack([s[n][0].mean(0) for n in model.roster]) for s in sample]).half().cpu())
    return dict(h=torch.cat(out_h), q=torch.cat(out_q), rows=torch.as_tensor(rows[keep], dtype=torch.int64)), a


def leaf_logits(shift, pool, norms, w, lo, hi, h, q):
    """-d'(x)/tau for every row of [lo, hi) and each transition: (B, R)."""
    delta = shift(h); d = 0.
    for i, n in enumerate(shift.roster):
        x = pool.q8[i][lo:hi].float()*pool.scale[i][lo:hi].float()[:, None]; qq = q[:, i]+delta[n]
        d = d+w[i]*(norms[i][lo:hi][None]-2*qq@x.T+(qq*qq).sum(1, keepdim=True))
    return -d/shift.log_tau.exp()


def train(shift, pool, feats, doc_rows, w, device, output):
    """One pass; batches of one leaf; returns the log. feats: h, q, rows, doc (per transition)."""
    K = len(shift.roster); norms = []
    for i in range(K):
        norms.append(torch.cat([((pool.q8[i][a:a+(1 << 16)].float()*pool.scale[i][a:a+(1 << 16)].float()[:, None])**2).sum(1)
                                for a in range(0, len(pool.key), 1 << 16)]))
    leaf = np.searchsorted(pool.key, pool.key[feats['rows'].numpy()], 'left'); end = np.searchsorted(pool.key, pool.key[feats['rows'].numpy()], 'right')
    batches = []
    for lo in np.unique(leaf):
        members = np.flatnonzero(leaf == lo)
        for g in range(0, len(members), BATCH): batches.append(members[g:g+BATCH])
    rng = np.random.default_rng(ORDER_SEED); order = rng.permutation(len(batches))
    biggest = int(np.argmax([end[b[0]]-leaf[b[0]] for b in batches])); order = np.concatenate([[biggest], order[order != biggest]])
    opt = torch.optim.AdamW(shift.parameters(), lr=LR, weight_decay=DECAY); log, offered, removed_targets = [], 0, 0
    first = None; total, seen, t0 = 0., 0, time.perf_counter()
    for step, b in enumerate(order):
        idx = batches[b]; lo, hi = int(leaf[idx[0]]), int(end[idx[0]])
        if step == 0: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = time.perf_counter()
        h = feats['h'][idx].to(device).float(); q = feats['q'][idx].to(device).float(); target = feats['rows'][idx].to(device)-lo
        logits = leaf_logits(shift, pool, norms, w, lo, hi, h, q)
        mask = torch.zeros_like(logits, dtype=torch.bool)
        for j, t in enumerate(idx):
            r = doc_rows[int(feats['doc'][t])]; r = r[(r >= lo) & (r < hi)]-lo
            r = r[r != int(target[j])]; mask[j, torch.as_tensor(r, device=device)] = True
        removed_targets += int(mask[torch.arange(len(idx), device=device), target].sum()); offered += int(mask.sum())
        logits = logits.masked_fill(mask, -math.inf)
        loss = nn.functional.cross_entropy(logits, target); need(bool(torch.isfinite(loss)), 'PICK_TRAIN_NONFINITE')
        opt.zero_grad(set_to_none=True); loss.backward(); norm = torch.nn.utils.clip_grad_norm_(shift.parameters(), CLIP); opt.step()
        total += float(loss)*len(idx); seen += len(idx)
        if step == 0:
            torch.cuda.synchronize(); first = dict(rows=hi-lo, batch=len(idx), seconds=time.perf_counter()-ts,
                                                   peak_gib=torch.cuda.max_memory_allocated()/2**30, loss=float(loss))
            print(json.dumps(dict(largest_leaf=first)), flush=True)
        if (step+1) % 500 == 0 or step+1 == len(order):
            row = dict(step=step+1, of=len(order), transitions=seen, mean_ce=total/seen, grad_norm=float(norm), tau=float(shift.log_tau.exp()),
                       seconds=time.perf_counter()-t0); log.append(row); print(json.dumps(row), flush=True); total, seen = 0., 0
    need(removed_targets == 0, 'PICK_TRAIN_LEAKAGE')
    torch.save(shift.state_dict(), output/'shift.pt')
    return dict(log=log, largest_leaf=first, batches=len(batches), same_document_rows_removed=offered, removed_targets=removed_targets)


def evaluate_document(model, shift, untrained, item, request, uids, other_h, pool, members, target, device):
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    need(len(uids) == a, 'PICK_EVAL_UIDS'); codes = torch.as_tensor(np.asarray(item['codes']), dtype=torch.int64, device=device)
    placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
    noise_rng = torch.Generator(device=device).manual_seed(SEED+item['document'])
    choice = torch.Generator(device=device).manual_seed(SEED+item['document']+7919)
    stream = bind_concat(model.stream(), model.request_projection, request); state = None
    out = np.zeros((a, len(COLUMNS)), dtype=np.int64); hs = []

    def pick(hidden, code, counts, noise, scorer, context):
        """The snap of the placement sample shifted by scorer(context); a zero scorer adds exact zeros."""
        sample = placement(hidden, code, counts, noise, target=target)[0]; delta = scorer(context)
        s = {n: sample[n][0].detach()+delta[n][0][None] for n in model.roster}
        _, depth, row = pool.snap(s, code[0], variances); return int(pool.uids[row]), depth
    with torch.no_grad():
        for position, frame in enumerate(frames[:-1]):
            hidden, state = stream.step((frame,), context='exact', offset=position, state=state, detach_history=True)
            if position < c-1: continue
            i = position-(c-1); uid = int(uids[i]); hs.append(hidden)
            f = model.forecast(hidden, generator=choice)
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device); got = f['codes'][0]
            u0, d0 = pick(hidden, f['codes'], f['counts'], noise, untrained, hidden)
            o0, _ = pick(hidden, codes[i][None], f['counts'], noise, untrained, hidden)
            u1, d1 = pick(hidden, f['codes'], f['counts'], noise, shift, hidden)
            o1, _ = pick(hidden, codes[i][None], f['counts'], noise, shift, hidden)
            us, _ = pick(hidden, f['codes'], f['counts'], noise, shift, other_h[min(i, len(other_h)-1)])
            out[i] = (int(u0 == uid), int(uid in members), *(int(got[l] == codes[i, l]) for l in range(3)), d0,
                      int(o0 == uid), int(u1 == uid), d1, int(o1 == uid), int(us == uid))
    return out, hs


def paired(rows, a, b):
    n = np.array([len(r) for r in rows]); ha = np.array([r[:, a].sum() for r in rows]); hb = np.array([r[:, b].sum() for r in rows])
    k = np.random.default_rng(BOOT_SEED).integers(0, len(n), size=(BOOT, len(n))); boot = (ha[k].sum(1)-hb[k].sum(1))/n[k].sum(1)
    return dict(delta=float((ha.sum()-hb.sum())/n.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                hits=[int(ha.sum()), int(hb.sum())])


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import HELDOUT, PIPE, ROOT
    from audit.wide_decoding_check import wide
    from audit.wide_scale_training import documents
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.legal_complete_answer_plan import SIDES
    from model.task_answer_training import extension
    from model.wide_answer_trace import load_pool
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--probe-pin', required=True)
    p.add_argument('--docs', type=int, default=DOCS); p.add_argument('--eval', type=int, default=1000)
    p.add_argument('--smoke', action='store_true', help='identity control only on --eval documents; no decision')
    a = p.parse_args(); need(not a.output.exists(), 'PICK_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(CONT[0]/'report.json') == CONT[1] and file_sha(BASELINE[0]/'report.json') == BASELINE[1]
         and a.probe_pin.startswith(PROBE[1]) and file_sha(PROBE[0]/'report.json') == a.probe_pin
         and file_sha(HELDOUT[0]/'report.json') == HELDOUT[1] and file_sha(FULL_POOL[0]/'report.json') == FULL_POOL[1], 'PICK_PINS')
    base = json.loads((BASELINE[0]/'report.json').read_bytes()); probe = json.loads((PROBE[0]/'report.json').read_bytes())
    need(base['full'] == CONT[1] and probe['full'] == CONT[1] and base['pool'] == probe['pool'] == FULL_POOL[1]
         and file_sha(BASELINE[0]/'rows.npz') == base['rows'] and file_sha(PROBE[0]/'rows.npz') == probe['rows'], 'PICK_BASELINE_SOURCES')
    need(json.loads((FULL_POOL[0]/'report.json').read_bytes()).get('train_only') is True, 'PICK_POOL_TRAIN_ONLY')
    with np.load(BASELINE[0]/'rows.npz') as z: b_docs, b_off, b_rows = z['documents'], z['offsets'], z['rows']
    with np.load(PROBE[0]/'rows.npz') as z: p_off, p_rows, p_cols = z['offsets'], z['rows'], list(z['columns'])
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes()); dev = heldout['documents']['development'][:a.eval]
    need(list(b_docs[:len(dev)]) == list(dev), 'PICK_BASELINE_DOCUMENTS')
    full = json.loads((CONT[0]/'report.json').read_bytes()); ck = full['final_checkpoint']
    gpu_ready(a.output); take_lease('30', 'pick-scorer'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device); model.eval().requires_grad_(False)
        roster = tuple(model.roster); width = model.config['width']
        corpus, *_ = prepare(ROOT); pool = load_pool(FULL_POOL[0], FULL_POOL[1], target.roster, device); pool.load_index()
        need(all(SIDES[int(corpus.rows['side'][d])] == 'development' for d in dev), 'PICK_EVAL_SIDE')
        members = set(map(int, pool.uids)); row_of = np.full(int(max(pool.uids.max(), corpus.source.mapping.max()))+1, -1, dtype=np.int64)
        row_of[pool.uids] = np.arange(len(pool.uids)); pool_codes = pool.codes.cpu()
        variances = model.placement['assembled'].variances(); w = [1./(768*float(variances[n])) for n in roster]
        shift = Shift(roster, width).to(device); untrained = Shift(roster, width).to(device).requires_grad_(False)
        report = dict(schema='pick-scorer-v1', full=CONT[1], baseline=BASELINE[1], probe=a.probe_pin, pool=FULL_POOL[1], heldout=HELDOUT[1],
                      seed=SEED, docs=a.docs, order_seed=ORDER_SEED, batch=BATCH, lr=LR, decay=DECAY, clip=CLIP, smoke=a.smoke, columns=COLUMNS)
        if not a.smoke:
            train_side = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
            order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train_side)[:a.docs]]
            gen = torch.Generator(device=device).manual_seed(ORDER_SEED+1); H, Q, R, D, kept, seen = [], [], [], [], 0, 0; doc_rows = {}
            t = time.perf_counter()
            with torch.no_grad():
                for k, (d, (item, request, _)) in enumerate(zip(order, documents(corpus, order, 8))):
                    row = corpus.rows[d]; lo, hi = int(row['start']), int(row['stop'])
                    r = row_of[np.asarray(corpus.source.mapping[lo:hi], dtype=np.int64)]; doc_rows[k] = np.unique(r[r >= 0])
                    f, n = features(model, item, request, reference_uids(corpus, d), row_of, pool_codes, target, device, gen); seen += n
                    if f is None: continue
                    H.append(f['h']); Q.append(f['q']); R.append(f['rows']); D.append(torch.full((len(f['rows']),), k)); kept += len(f['rows'])
                    if (k+1) % 2000 == 0: print(json.dumps(dict(features=k+1, transitions=seen, kept=kept, seconds=time.perf_counter()-t)), flush=True)
            feats = dict(h=torch.cat(H), q=torch.cat(Q), rows=torch.cat(R), doc=torch.cat(D)); del H, Q, R, D
            report['features'] = dict(documents=len(order), transitions=seen, kept=kept, seconds=time.perf_counter()-t,
                                      order=__import__('hashlib').sha256(json.dumps(order).encode()).hexdigest())
            need(not set(order) & set(dev), 'PICK_TRAIN_EVAL_OVERLAP')
            report['training'] = train(shift, pool, feats, doc_rows, w, device, a.output); del feats
            report['shift'] = file_sha(a.output/'shift.pt')
        shift.eval().requires_grad_(False); need(untrained.zero() and (a.smoke or not shift.zero()), 'PICK_SHIFT_STATE')
        rows, t = [], time.perf_counter()

        def load(d):
            return corpus.example(d, fitting=False)
        last_item, last_request, _ = load(dev[-1])
        hidden_last = []
        with torch.no_grad():
            stream = bind_concat(model.stream(), model.request_projection, last_request); state = None
            frames = transfer((*last_item['context'], *last_item['answers']), device)
            for position, frame in enumerate(frames[:-1]):
                h, state = stream.step((frame,), context='exact', offset=position, state=state, detach_history=True)
                if position >= len(last_item['context'])-1: hidden_last.append(h)
        other = hidden_last
        for k, d in enumerate(dev):
            item, request, _ = load(d)
            r, hs = evaluate_document(model, shift, untrained, item, request, reference_uids(corpus, d), other, pool, members, target, device)
            rows.append(r); other = hs
            need(np.array_equal(r[:, :6], b_rows[b_off[k]:b_off[k+1]]), 'PICK_IDENTITY_SAMPLED')
            need(np.array_equal(r[:, 6], p_rows[p_off[k]:p_off[k+1], p_cols.index('oracle_exact')]), 'PICK_IDENTITY_ORACLE')
            if (k+1) % 100 == 0: print(json.dumps(dict(evaluated=k+1, seconds=time.perf_counter()-t)), flush=True)
        with (a.output/'rows.npz').open('xb') as f:
            np.savez(f, documents=np.array(dev, dtype=np.int64), offsets=np.cumsum([0]+[len(r) for r in rows]), rows=np.concatenate(rows), columns=np.array(COLUMNS))
        allr = np.concatenate(rows); C = {c: i for i, c in enumerate(COLUMNS)}
        out = dict(transitions=len(allr), identity=dict(sampled_rows_equal=True, oracle_column_equal=True),
                   hits={c: int(allr[:, C[c]].sum()) for c in ('exact', 'oracle_exact', 'c1_exact', 'c1_oracle_exact', 'shuffled_exact')},
                   c1_against_today=paired(rows, C['c1_exact'], C['exact']), shuffled_against_today=paired(rows, C['shuffled_exact'], C['exact']),
                   c1_oracle_against_today_oracle=paired(rows, C['c1_oracle_exact'], C['oracle_exact']))
        if a.smoke: verdict = 'SMOKE'
        elif out['shuffled_against_today']['ci'][0] > 0: verdict = 'UNDERPOWERED'
        elif out['c1_against_today']['delta'] > 0 and out['c1_against_today']['ci'][0] > 0: verdict = 'C1_REPLACES_SNAP'
        else: verdict = 'SNAP_KEPT'
        report.update(readings=out, verdict=verdict, rows=file_sha(a.output/'rows.npz'), pool_stats=pool.stats,
                      seconds=dict(evaluate=time.perf_counter()-t, total=time.perf_counter()-began),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in (
                          'audit/pick_scorer.py', 'audit/wide_exact_eval.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py')},
                      complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(complete=True, report=pin, verdict=verdict, **out)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
