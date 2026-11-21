"""Where the exact-next-sentence rate is lost: region choice against in-region pick, on one pass (#30).

Written 2026-11-10 after the scaling decision (wide-scale-decision-v1, 4d63b76d...) and before any of these
readings existed. What had been read (five models, 1,000 DEVELOPMENT documents, 65,643 transitions): the
snap never leaves the sampled region (depth 3 in all but a handful), so no exact hit has a wrong region
code at any level; for the deployed w128-l2-e3, reachable 24.8%, all three sampled codes right given
reachable 12.0%, exact given both 25.7%. The decoding rule (codes sampled at temperature 1) was fixed on
2026-11-04 for generated length, not for exactness. This probe measures, under the same teacher forcing,
documents, pool and seeds as audit/wide_exact_eval.py, what a different region decision could reach,
without building one:
  sampled  the evaluator's own decision; must reproduce the pinned evaluation's rows exactly (identity control)
  greedy   the region codes are the per-level argmax (the head's own generator=None path); the window counts,
           the placement noise and the snap are the sampled decision's
  oracle   the TRUE region codes are given to the placement and the snap: the exact rate if the region
           choice were perfect, i.e. the in-region pick alone
  beam     position of the true leaf among the BEAM most probable leaves of the autoregressive region head
           (beam search of width BEAM over the three levels; -1 if absent), and the true leaf's log-probability
The choice generator and the noise generator are consumed only by the sampled decision, in the evaluator's
order, so the sampled rows are the evaluator's. Structural control: an oracle hit on an unreachable
transition is impossible and fails the run.
Predeclared use (nothing here is a gate on the checkable claim, and no threshold is fitted):
  region headroom = oracle exact rate / best of (sampled, greedy) exact rate
  pick headroom   = reachable rate / oracle exact rate
  The next training lever is aimed at the factor with the larger headroom. Greedy becomes a candidate
  decoding rule only if its paired 95% lower bound against sampled is > 0 (document-cluster bootstrap,
  BOOT resamples, BOOT_SEED), and even then it must pass the free-running length check that chose sampled
  before it enters the cohort. Beam coverage at 1, 2, 4, 8, 16 among reachable transitions is reported: it
  bounds what a search over candidate regions could recover.
CUDA only, under the GPU lease.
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
from audit.wide_exact_eval import BOOT, BOOT_SEED, FULL_POOL, SEED, reference_uids
from model.concat_prefix_stream import bind_concat
from model.native_device_transport import transfer
from text.constellation_corpus import file_sha, need

BEAM = 16
COLUMNS = ('exact', 'reachable', 'region1', 'region2', 'region3', 'depth', 'greedy_exact', 'greedy1', 'greedy2', 'greedy3',
           'oracle_exact', 'oracle_depth', 'beam_position', 'true_logp_micro')


def beam(head, hidden, true):
    """(position of the true leaf in the BEAM best leaves or -1, log P(true leaf)). One context row."""
    state = head.initial(hidden.flatten(1)); previous = head.start.expand(1, -1); score = torch.zeros(1, dtype=torch.float64, device=hidden.device)
    paths = torch.zeros(1, 0, dtype=torch.int64, device=hidden.device); t_state, t_prev, t_logp = state, previous, 0.
    for level, output in enumerate(head.outputs):
        state = head.cell(previous, state); logp = output(state).double().log_softmax(-1)
        total = (score[:, None]+logp).flatten(); top = torch.topk(total, min(BEAM, len(total)))
        parent, token = top.indices // logp.shape[1], top.indices % logp.shape[1]
        paths = torch.cat((paths[parent], token[:, None]), 1); score, state = top.values, state[parent]
        t_state = head.cell(t_prev, t_state); t_logp += float(output(t_state).double().log_softmax(-1)[0, true[level]])
        if level+1 < len(head.outputs): previous = head.embeddings[level](token); t_prev = head.embeddings[level](true[level:level+1])
    hit = (paths == true[None]).all(1).nonzero()
    return (int(hit[0, 0]) if len(hit) else -1), t_logp


def document(model, item, request, uids, pool, members, target, device):
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    need(len(uids) == a, 'REGION_PROBE_UIDS'); codes = torch.as_tensor(np.asarray(item['codes']), dtype=torch.int64, device=device)
    placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
    noise_rng = torch.Generator(device=device).manual_seed(SEED+item['document'])
    choice = torch.Generator(device=device).manual_seed(SEED+item['document']+7919)
    stream = bind_concat(model.stream(), model.request_projection, request); state = None
    out = np.zeros((a, len(COLUMNS)), dtype=np.int64)

    def snapped(hidden, code, counts, noise):
        sample = placement(hidden, code, counts, noise, target=target)[0]
        _, depth, row = pool.snap({n: sample[n][0].detach() for n in model.roster}, code[0], variances)
        return int(pool.uids[row]), depth
    with torch.no_grad():
        for position, frame in enumerate(frames[:-1]):
            hidden, state = stream.step((frame,), context='exact', offset=position, state=state, detach_history=True)
            if position < c-1: continue
            i = position-(c-1); true = codes[i]; uid = int(uids[i]); reach = uid in members
            f = model.forecast(hidden, generator=choice)
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            s_uid, s_depth = snapped(hidden, f['codes'], f['counts'], noise); got = f['codes'][0]
            _, g = model.region(hidden); g_uid = s_uid if bool((g[0] == got).all()) else snapped(hidden, g, f['counts'], noise)[0]
            o_uid, o_depth = (s_uid, s_depth) if bool((true == got).all()) else snapped(hidden, true[None], f['counts'], noise)
            need(reach or o_uid != uid, 'REGION_PROBE_ORACLE_UNREACHABLE_HIT')
            where, logp = beam(model.region, hidden, true)
            out[i] = (int(s_uid == uid), int(reach), *(int(got[l] == true[l]) for l in range(3)), s_depth, int(g_uid == uid),
                      *(int(g[0, l] == true[l]) for l in range(3)), int(o_uid == uid), o_depth, where, int(round(logp*1e6)))
    return out


def paired(rows, a, b):
    n = np.array([len(r) for r in rows]); ha = np.array([r[:, a].sum() for r in rows]); hb = np.array([r[:, b].sum() for r in rows])
    k = np.random.default_rng(BOOT_SEED).integers(0, len(n), size=(BOOT, len(n))); boot = (ha[k].sum(1)-hb[k].sum(1))/n[k].sum(1)
    return dict(delta=float((ha.sum()-hb.sum())/n.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))], hits=[int(ha.sum()), int(hb.sum())])


def summary(rows):
    r = np.concatenate(rows); n = len(r); C = {k: i for i, k in enumerate(COLUMNS)}; reach = r[:, C['reachable']] == 1
    rate = lambda k: float(r[:, C[k]].sum()/n); position = r[:, C['beam_position']]
    out = dict(documents=len(rows), transitions=n, reachable_rate=float(reach.mean()),
               exact={k: dict(hits=int(r[:, C[c]].sum()), rate=rate(c)) for k, c in (('sampled', 'exact'), ('greedy', 'greedy_exact'), ('oracle', 'oracle_exact'))},
               region_all_levels=dict(sampled=float((r[:, 2:5] == 1).all(1).mean()), greedy=float((r[:, 7:10] == 1).all(1).mean()),
                                      sampled_given_reachable=float((r[reach, 2:5] == 1).all(1).mean()), greedy_given_reachable=float((r[reach, 7:10] == 1).all(1).mean())),
               region_per_level=dict(sampled=[float(r[:, 2+l].mean()) for l in range(3)], greedy=[float(r[:, 7+l].mean()) for l in range(3)]),
               oracle_exact_given_reachable=float(r[reach, C['oracle_exact']].mean()),
               beam_coverage_given_reachable={str(k): float(((position[reach] >= 0) & (position[reach] < k)).mean()) for k in (1, 2, 4, 8, 16)},
               beam_coverage={str(k): float(((position >= 0) & (position < k)).mean()) for k in (1, 2, 4, 8, 16)},
               true_leaf_nats=dict(mean=float(-r[:, C['true_logp_micro']].mean()/1e6), mean_reachable=float(-r[reach, C['true_logp_micro']].mean()/1e6)),
               oracle_depth=np.bincount(r[:, C['oracle_depth']], minlength=4).tolist(),
               greedy_against_sampled=paired(rows, C['greedy_exact'], C['exact']), oracle_against_sampled=paired(rows, C['oracle_exact'], C['exact']))
    best = max(out['exact']['sampled']['rate'], out['exact']['greedy']['rate']); o = out['exact']['oracle']['rate']
    out['headroom'] = dict(region=o/best if best else None, pick=out['reachable_rate']/o if o else None)
    out['aim'] = None if not (best and o) else 'region' if out['headroom']['region'] > out['headroom']['pick'] else 'pick'
    return out


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import HELDOUT, PIPE, ROOT
    from audit.wide_decoding_check import wide
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.task_answer_training import extension
    from model.wide_answer_trace import load_pool
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--full', type=Path, required=True)
    p.add_argument('--full-pin', required=True); p.add_argument('--eval', type=int, default=1000)
    p.add_argument('--identity', help='dir:pin of the wide-exact-eval-v1 run of the same model whose rows the sampled columns must equal')
    a = p.parse_args(); need(not a.output.exists(), 'REGION_PROBE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(a.full/'report.json') == a.full_pin and file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'REGION_PROBE_PINS')
    full = json.loads((a.full/'report.json').read_bytes()); ck = full['final_checkpoint']
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes()); docs = heldout['documents']['development'][:a.eval]
    identity = None
    if a.identity:
        d, pin = a.identity.rsplit(':', 1); d = Path(d); need(file_sha(d/'report.json') == pin, 'REGION_PROBE_IDENTITY_PIN')
        r = json.loads((d/'report.json').read_bytes())
        need(r['schema'] == 'wide-exact-eval-v1' and r['full'] == a.full_pin and r['pool'] == FULL_POOL[1] and r['seed'] == SEED
             and file_sha(d/'rows.npz') == r['rows'], 'REGION_PROBE_IDENTITY_SOURCE')
        with np.load(d/'rows.npz') as z: identity = (pin, z['documents'], z['offsets'], z['rows'])
        need(list(identity[1][:len(docs)]) == list(docs), 'REGION_PROBE_IDENTITY_DOCUMENTS')
    gpu_ready(a.output); take_lease('30', 'wide-region-probe'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device); model.eval()
        corpus, *_ = prepare(ROOT); pool = load_pool(FULL_POOL[0], FULL_POOL[1], target.roster, device)
        members = set(map(int, pool.uids)); rows = []; t = time.perf_counter()
        for d in docs:
            item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'REGION_PROBE_SIDE')
            rows.append(document(model, item, request, reference_uids(corpus, d), pool, members, target, device))
        secs = time.perf_counter()-t; same = None
        if identity:
            off = identity[2]; same = all(np.array_equal(rows[i][:, :6], identity[3][off[i]:off[i+1]]) for i in range(len(docs)))
            need(same, 'REGION_PROBE_IDENTITY_SAMPLED_ROWS_DIFFER')
        with (a.output/'rows.npz').open('xb') as f:
            np.savez(f, documents=np.array(docs, dtype=np.int64), offsets=np.cumsum([0]+[len(r) for r in rows]), rows=np.concatenate(rows), columns=np.array(COLUMNS))
        report = dict(schema='wide-region-probe-v1', full=a.full_pin, checkpoint=ck['sha256'], arm=model.config, pool=FULL_POOL[1], heldout=HELDOUT[1],
                      seed=SEED, beam=BEAM, boot=BOOT, boot_seed=BOOT_SEED, columns=COLUMNS, rows=file_sha(a.output/'rows.npz'),
                      identity=dict(evaluation=identity[0], sampled_rows_equal=same) if identity else None, summary=summary(rows),
                      pool_stats=pool.stats, seconds=dict(evaluate=secs, total=time.perf_counter()-began),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in (
                          'audit/wide_region_probe.py', 'audit/wide_exact_eval.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py',
                          'model/native_residual_codebook.py')}, complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(complete=True, report=pin, **report['summary'])), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
