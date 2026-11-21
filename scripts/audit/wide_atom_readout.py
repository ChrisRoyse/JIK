"""Predeclared guarded readout and placement decomposition of a planned_snap cohort (#29).

Written 2026-11-08 after length-separated-readout-planned-full-v1 (report 3d5f2b6b...) and before
any value below was computed. CPU only, no model is loaded; correct mode only. For every case the
trajectory is replayed (authenticated, every stop decision re-derived) before its reference is read.
Per generated atom j (composed slots y_k, snapped pool atom p, recorded in the event):
  guard      a_jk = native_similarity(y_k, p_k), the calibration's measure (audit/wide_guard_calibration.py,
             pinned report); slot k passes iff a_jk >= tau_k; the atom is accepted iff all slots pass.
Per matched position j (j < min(generated, reference)), per lens, similarity to the reference atom of:
  composed   y (the scored output; must equal the persisted score file exactly),
  snapped    p, the real atom the output landed on,
  region     the pool atom of the snapped region (same code prefix at the snap's depth) nearest to
             the reference by the snap metric sum_k |x_k-ref_k|^2/(768 var_k) (ref_k: window mean),
  pool       the pool atom nearest to the reference by that metric over the whole pool.
Predeclared readings (fixed now):
  G1 guard informative: on matched positions, mean composed similarity of accepted atoms minus refused
     atoms > 0, on >= 4 of 6 lenses.
  G2 guarded full output: per case, accepted atoms keep their score, a refused atom scores 0 (an
     abstention: neither credit nor the -1 of a wrong or missing atom), missing atoms -1, accepted
     extra atoms -1, refused extra atoms 0, over (reference + extra) positions as before; the case
     mean minus the unguarded full-output mean > 0 on >= 4 of 6 lenses.
  The guard is adopted iff G1 and G2. Thresholds come only from the calibration report.
  P1 where similarity is lost (atom means over matched positions): 'placement' iff region - composed
     exceeds pool - region on >= 4 of 6 lenses, else 'region'.
  P2 snapped better: snapped - composed > 0 on >= 4 of 6 lenses (a candidate for a later predeclared
     run; nothing is adopted from it here).
Boundaries: composed similarity recomputed equals the score file on every matched atom; on the first
SNAPCHECK cases the generation snap is re-run on the CPU and must give the event's (depth, pool atom)
on >= 99.9% of atoms; a negative control pairs each of those atoms with a seeded random pool atom.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.legal_answer_cohort_scores import References  # hides CUDA for this process
import numpy as np
import torch
from audit.legal_answer_public_pack import authenticate
from audit.complete_answer_evaluation import ROOT
from audit.wide_guard_calibration import CONT, POOL, variances
from claims.process_conditions import write_committed
from model.complete_answer_scores import native_similarity
from model.legal_answer_public_pack import PublicPack
from model.wide_answer_trace import SnapPool, replay
from text.constellation_corpus import file_sha, need

SCHEMA = 'wide-atom-readout-v1'
SNAPCHECK, CHUNK, NEED = 300, 256, 4
CODE = ('audit/wide_atom_readout.py', 'audit/wide_guard_calibration.py', 'model/wide_answer_trace.py',
        'model/complete_answer_scores.py', 'audit/legal_answer_cohort_scores.py')


class Nearest:
    """Pool atoms nearest to reference window means by the snap metric, over the pool and inside a region."""
    def __init__(self, pool, var, roster):
        self.pool, self.roster = pool, roster; self.scale = {n: 768.*float(var[n]) for n in roster}
        self.sq = {n: (pool.x[n].double()**2).sum(1).float() for n in roster}

    def __call__(self, refs, codes, depths):
        out_pool, out_region = [], []
        for s in range(0, len(refs), CHUNK):
            part = refs[s:s+CHUNK]; d = 0.
            for n in self.roster:
                y = torch.stack([f[n].double().mean(0).float() for f in part])
                d = d+(self.sq[n][None]-2.*(y@self.pool.x[n].T)+(y**2).sum(1, keepdim=True))/self.scale[n]
            out_pool += d.argmin(1).tolist()
            for i in range(len(part)):
                j = s+i; k = depths[j]; mask = (self.pool.codes[:, :k] == codes[j][None, :k]).all(1)
                need(bool(mask.any()), 'ATOM_READOUT_EMPTY_REGION')
                out_region.append(int(torch.where(mask, d[i], torch.full_like(d[i], float('inf'))).argmin()))
        return out_pool, out_region


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('cohort', 'scores', 'calibration', 'output'): p.add_argument('--'+n, type=Path, required=True)
    for n in ('cohort-pin', 'scores-pin', 'calibration-pin'): p.add_argument('--'+n, required=True)
    p.add_argument('--limit', type=int, default=0, help='smoke only: first N cases')
    p.add_argument('--ordinals', default='', help='smoke only: also these case ordinals (comma separated)')
    a = p.parse_args(); need(not a.output.exists(), 'ATOM_READOUT_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    began = time.perf_counter(); torch.set_num_threads(32)
    need(file_sha(a.cohort/'report.json') == a.cohort_pin and file_sha(a.scores/'report.json') == a.scores_pin
         and file_sha(a.calibration/'report.json') == a.calibration_pin, 'ATOM_READOUT_PINS')
    cohort = json.loads((a.cohort/'report.json').read_bytes()); scores = json.loads((a.scores/'report.json').read_bytes())
    cal = json.loads((a.calibration/'report.json').read_bytes())
    need(cohort['complete'] and cohort['decoding'] == 'planned_snap' and cohort['full'] == CONT[1], 'ATOM_READOUT_COHORT')
    need(scores['complete'] and scores['all_cases_accounted'] and scores['cohort'] == a.cohort_pin, 'ATOM_READOUT_SCORES')
    need(cal['schema'] == 'wide-guard-calibration-v1' and cal['complete'] and cal['continued'] == CONT[1], 'ATOM_READOUT_CALIBRATION')
    smoke = bool(a.limit or a.ordinals) or cal['smoke']
    pool_report = json.loads((POOL/'report.json').read_bytes()); roster = tuple(cal['roster'])
    need(pool_report['pool']['sha256'] == cal['pool'], 'ATOM_READOUT_POOL')
    pool = SnapPool(Path(pool_report['pool']['path']), cal['pool'], roster, 'cpu')
    cont = json.loads((CONT[0]/'report.json').read_bytes()); ck = cont['final_checkpoint']
    var = variances(Path(ck['path']), ck['sha256'], roster)
    need({n: float(v) for n, v in var.items()} == cal['variances'], 'ATOM_READOUT_VARIANCES')
    tau = np.array([cal['tau'][n] for n in roster]); nearest = Nearest(pool, var, roster)
    pack = PublicPack(cohort['pack']['path'], cohort['pack']['pin']); need(tuple(pack.roster) == roster, 'ATOM_READOUT_ROSTER')
    by_ordinal = {c['ordinal']: c for c in pack.cases}
    source, rows, data, continuation, reader = authenticate(ROOT)
    need(pack.report['binding']['source'] == source.binding, 'ATOM_READOUT_SOURCE_AUTHORITY')
    refs = References(source, data, reader, pack, a.output)
    results = [r for r in cohort['results'] if r['status'] == 'generated']
    if smoke and (a.limit or a.ordinals):
        extra = {int(x) for x in a.ordinals.split(',') if x}
        results = [r for i, r in enumerate(results) if i < a.limit or r['ordinal'] in extra]
    identity = dict(schema=SCHEMA, cohort=a.cohort_pin, scores=a.scores_pin, calibration=a.calibration_pin, pool=cal['pool'],
                    tau=cal['tau'], smoke=smoke, code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE})
    write_committed(a.output/'binding.json', identity)
    K = len(roster); z = lambda: np.zeros(K)
    g = dict(atoms=0, matched=0, extra=0, accepted=0, accepted_matched=0, accepted_extra=0, slot_pass=z(), slot_pass_matched=z(),
             slot_pass_extra=z(), agreement=z(), acc_sum=z(), ref_sum=z())
    sums = {k: z() for k in ('composed', 'snapped', 'region', 'pool')}; case_means = {k: [] for k in sums}
    g2 = []; snap = dict(atoms=0, equal=0, control=z(), real=z()); rng = np.random.default_rng(20261108); depths = {}
    files = hashlib.sha256(); t = time.perf_counter()
    for k, result in enumerate(results):
        row = by_ordinal[result['ordinal']]; case_dir = a.cohort/'run'/result['path']
        need(file_sha(case_dir/'case.json') == result['pin'], 'ATOM_READOUT_CASE_PIN')
        c = json.loads((case_dir/'case.json').read_bytes()); trace = c['traces']['correct']
        payload = json.loads((a.scores/f"case-{row['ordinal']:06d}.json").read_bytes())
        need(payload['cohort_case'] == result['pin'], 'ATOM_READOUT_SCORE_CASE')
        metrics = next(x['metrics'] for x in payload['arms'] if x['mode'] == 'correct')
        events = [e for e in replay(case_dir/trace['path'], trace['pin']) if e['kind'] == 'constellation']
        need(len(events) == metrics['generated_atoms'], 'ATOM_READOUT_GENERATED')
        private = refs(row['ordinal'], pack.load(row['public'])); future = private['future']
        E, G = len(future), len(events); m = min(E, G); need(E == metrics['expected_atoms'], 'ATOM_READOUT_EXPECTED')
        picks = [e['history']['pool_index'] for e in events]; dep = [e['history']['depth'] for e in events]
        codes = [e['codes'][0] for e in events]
        guard = np.array([[native_similarity(e['slots'][n], pool.x[n][q:q+1]) for n in roster] for e, q in zip(events, picks)]
                         ).reshape(G, K)
        ok = guard >= tau[None]; acc = ok.all(1)
        composed = np.array([[native_similarity(events[j]['slots'][n], future[j][n]) for n in roster] for j in range(m)]).reshape(m, K)
        need(all(composed[j, i] == metrics['per_slot'][n][j] for j in range(m) for i, n in enumerate(roster)), 'ATOM_READOUT_COMPOSED')
        snapped = np.array([[native_similarity(pool.x[n][picks[j]:picks[j]+1], future[j][n]) for n in roster]
                            for j in range(m)]).reshape(m, K)
        o_pool, o_region = nearest(future[:m], codes[:m], dep[:m]) if m else ([], [])
        region = np.array([[native_similarity(pool.x[n][o:o+1], future[j][n]) for n in roster] for j, o in enumerate(o_region)]).reshape(m, K)
        whole = np.array([[native_similarity(pool.x[n][o:o+1], future[j][n]) for n in roster] for j, o in enumerate(o_pool)]).reshape(m, K)
        if k < SNAPCHECK:
            for j, e in enumerate(events):
                _, d, q = pool.snap(e['slots'], codes[j], var); snap['atoms'] += 1; snap['equal'] += int(d == dep[j] and q == picks[j])
                r = int(rng.integers(len(pool.codes))); snap['real'] += guard[j]
                snap['control'] += [native_similarity(e['slots'][n], pool.x[n][r:r+1]) for n in roster]
        buffer = io.BytesIO()
        np.savez(buffer, guard=guard, picks=np.array(picks), depths=np.array(dep), composed=composed, snapped=snapped,
                 region=region, pool=whole, region_picks=np.array(o_region, dtype=np.int64), pool_picks=np.array(o_pool, dtype=np.int64))
        raw = buffer.getvalue(); dest = a.output/f"case-{row['ordinal']:06d}.npz"
        with dest.open('xb') as f: f.write(raw)
        files.update(f"{dest.name}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        # aggregates
        for d in dep: depths[d] = depths.get(d, 0)+1
        g['atoms'] += G; g['matched'] += m; g['extra'] += G-m; g['accepted'] += int(acc.sum())
        g['accepted_matched'] += int(acc[:m].sum()); g['accepted_extra'] += int(acc[m:].sum())
        g['slot_pass'] += ok.sum(0); g['slot_pass_matched'] += ok[:m].sum(0); g['slot_pass_extra'] += ok[m:].sum(0)
        g['agreement'] += guard.sum(0); g['acc_sum'] += composed[acc[:m]].sum(0); g['ref_sum'] += composed[~acc[:m]].sum(0)
        for name, v in (('composed', composed), ('snapped', snapped), ('region', region), ('pool', whole)):
            sums[name] += v.sum(0)
            if m: case_means[name].append(v.mean(0))
        unguarded = np.array([metrics['full_output_mean'][n] for n in roster])
        need(np.allclose(unguarded, (np.concatenate([composed.sum(0)[None], -np.ones((1, K))*(E-m)]).sum(0)-(G-m))/(E+G-m),
                         rtol=0, atol=1e-12), 'ATOM_READOUT_FULL_OUTPUT')
        guarded = (np.where(acc[:m, None], composed, 0.).sum(0)-(E-m)-acc[m:].sum())/(E+G-m)
        g2.append(guarded-unguarded)
        if (k+1) % 500 == 0 or k+1 == len(results):
            print(json.dumps(dict(done=k+1, of=len(results), atoms=g['atoms'], seconds=round(time.perf_counter()-t))), flush=True)
    need(snap['atoms'] > 0 and snap['equal']/snap['atoms'] >= .999, 'ATOM_READOUT_SNAP_NOT_REPRODUCED')
    acc_n = g['accepted_matched']; ref_n = g['matched']-acc_n
    g1 = {n: (g['acc_sum'][i]/acc_n if acc_n else None, g['ref_sum'][i]/ref_n if ref_n else None) for i, n in enumerate(roster)}
    g1_delta = {n: (x-y if x is not None and y is not None else None) for n, (x, y) in g1.items()}
    D = np.array(g2)
    g2_out = {n: dict(case_mean_delta=float(D[:, i].mean()), positive=int((D[:, i] > 0).sum()), negative=int((D[:, i] < 0).sum()),
                      tie=int((D[:, i] == 0).sum())) for i, n in enumerate(roster)}
    G1 = sum(1 for v in g1_delta.values() if v is not None and v > 0) >= NEED
    G2 = sum(1 for v in g2_out.values() if v['case_mean_delta'] > 0) >= NEED
    atom = {k: {n: float(v[i]/g['matched']) for i, n in enumerate(roster)} for k, v in sums.items()}
    case = {k: {n: float(np.mean([x[i] for x in v])) for i, n in enumerate(roster)} for k, v in case_means.items()}
    gap = {n: dict(placement=atom['region'][n]-atom['composed'][n], region=atom['pool'][n]-atom['region'][n],
                   snap_gain=atom['snapped'][n]-atom['composed'][n]) for n in roster}
    P1 = 'placement' if sum(1 for v in gap.values() if v['placement'] > v['region']) >= NEED else 'region'
    P2 = sum(1 for v in gap.values() if v['snap_gain'] > 0) >= NEED
    report = dict(identity, complete=True, cases=len(results), case_files=files.hexdigest(),
                  guard=dict(atoms=g['atoms'], matched=g['matched'], extra=g['extra'], accepted=g['accepted'],
                             accept_rate=g['accepted']/g['atoms'], accept_rate_matched=g['accepted_matched']/max(g['matched'], 1),
                             accept_rate_extra=g['accepted_extra']/max(g['extra'], 1),
                             slot_pass={n: float(g['slot_pass'][i]/g['atoms']) for i, n in enumerate(roster)},
                             slot_pass_matched={n: float(g['slot_pass_matched'][i]/max(g['matched'], 1)) for i, n in enumerate(roster)},
                             slot_pass_extra={n: float(g['slot_pass_extra'][i]/max(g['extra'], 1)) for i, n in enumerate(roster)},
                             agreement_mean={n: float(g['agreement'][i]/g['atoms']) for i, n in enumerate(roster)},
                             G1={n: dict(accepted=x, refused=y, delta=g1_delta[n]) for n, (x, y) in g1.items()},
                             G2=g2_out, G1_met=G1, G2_met=G2, adopted=G1 and G2),
                  placement=dict(atom_mean=atom, case_mean=case, gaps=gap, P1=P1, P2_snapped_better=P2,
                                 snap_depths={str(k): v for k, v in sorted(depths.items())}),
                  boundaries=dict(composed_equal_score_file=True, full_output_recomputed=True,
                                  snap=dict(atoms=snap['atoms'], equal=snap['equal'],
                                            guard_agreement_mean={n: float(snap['real'][i]/snap['atoms']) for i, n in enumerate(roster)},
                                            random_pool_atom_agreement_mean={n: float(snap['control'][i]/snap['atoms'])
                                                                             for i, n in enumerate(roster)})),
                  reference_reads=len(refs.calls), seconds=time.perf_counter()-began, gpu_used=False,
                  acceptance='author-checked', semantic_validity_established=False)
    reader.close(); source.close(); rows._mmap.close(); continuation.fresh(); pack.close()
    pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, guard_adopted=G1 and G2, P1=P1, P2=P2)), flush=True)


if __name__ == '__main__':
    main()
