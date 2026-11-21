"""Predeclared week-2 readings of the planned cohort: snapped emission, admitted-lens guard, region abstention (#29, #30).

Written 2026-11-08 after wide-atom-readout-v1 (report 5a59f4ed...) and wide-order-probe-v2 (0b830c5a...), and
before any value below was computed. CPU only, correct mode, the 23,513-case planned cohort. Bootstrap:
BOOT case resamples, seed SEED, 95% percentile intervals over cases. NEED = 4 of 6 lenses.

--part lens (inputs: the readout's per-case files, authenticated against its report):
  S  snapped emission. Per case and lens, the full-output mean with the snapped real atom's similarity
     in place of the composed one (same positions, same -1 for missing and extra), minus the composed
     full-output mean. Adopted iff the interval lies above 0 on >= NEED lenses.
  A  admitted-lens guard. The v1 guard rule with the roster cut to the two lenses the identity assay
     admitted (all-mpnet-base-v2, specter2-base), each at its unchanged calibration tau: accept iff
     both slots pass. G1 and G2 exactly as wide_atom_readout.py (scored on all six lenses). Adopted iff
     both. Two lenses are below the five-lens floor, so this is a roster diagnostic, never an assertion.
--part region (adds wide_region_confidence.py output and the reference atoms' frozen codes, read from
  the pinned exhaustive code cache only after the case's confidences are authenticated):
  p_d(j)  the model's probability of generated atom j's sampled code prefix of depth d (product of the
          per-level conditionals of the replayed generation). Matched position j is correct at depth d
          iff its code prefix equals the reference atom's. Primary depth: 3 (the full region).
  Refusal-adjusted score per case (correct +1, wrong -1, abstained 0, missing -1, extra answered -1,
  extra abstained 0, over reference + extra positions). An atom is answered iff p_3 >= 0.5: the break-
  even point of that score for a calibrated probability, fixed by the rule, not fitted.
  R1 informative: AUROC of p_3 for correctness, interval lower bound > 0.5.
  R2 abstention gain: guarded minus answer-everything score, interval lower bound > 0.
  R2c beyond chance: guarded minus a seeded random abstention of the same number of atoms per case,
      interval lower bound > 0 (refusing more is not credited unless it refuses the right atoms).
  Region abstention is adopted iff R1, R2 and R2c. Depths 1 and 2 are reported by the same rules.
  Reported only: correctness, refusal and hallucination rates (the #30 head-to-head metrics); region
  accuracy beside the most-frequent-pool-code baseline; a globally shuffled-confidence AUROC
  (known-null control); answered-vs-abstained composed similarity per lens; snapped emission under the
  region abstention scored as G2.
Gates: readout case-file hash chain equals its report; every per-case composed full-output mean equals
the score file (1e-12); generated counts agree across the readout, the confidences and the cohort; the
reference uid count equals the score file's expected atoms.
"""
import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'wide-selective-readout-v1'
BOOT, SEED, NEED, ADMITTED, DEPTH, ANSWER = 2000, 20261109, 4, ('all-mpnet-base-v2', 'specter2-base'), 3, .5
CODE = ('audit/wide_selective_readout.py', 'audit/wide_region_confidence.py', 'audit/wide_atom_readout.py')


def ci(values, rng):
    v = np.asarray(values, dtype=np.float64); draws = rng.integers(len(v), size=(BOOT, len(v)))
    means = v[draws].mean(1); return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


class Ranked:
    """AUROC = P(score_pos > score_neg) + 1/2 P(tie) under atom weights; sorted and tie-grouped once."""
    def __init__(self, score, label):
        order = np.argsort(score, kind='stable'); self.order = order
        _, self.group = np.unique(score[order], return_inverse=True); self.y = label[order].astype(np.float64)

    def __call__(self, weights=None):
        w = np.ones(len(self.y)) if weights is None else weights[self.order]
        pos = np.bincount(self.group, w*self.y); neg = np.bincount(self.group, w*(1-self.y)); below = np.cumsum(neg)-neg
        wp, wn = pos.sum(), neg.sum(); need(wp > 0 and wn > 0, 'SELECTIVE_AUROC_ONE_CLASS')
        return float((pos*(below+.5*neg)).sum()/(wp*wn))


def auroc_ci(ranked, case, n_cases, rng):
    out = []
    for _ in range(BOOT):
        counts = np.bincount(rng.integers(n_cases, size=n_cases), minlength=n_cases)
        out.append(ranked(counts[case].astype(np.float64)))
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def readout_cases(readout, report, cohort, scores, roster, only=None):
    """Yield (ordinal, readout arrays, score metrics); every per-case file is authenticated against the report
    (a smoke, only = a subset of ordinals, cannot complete that chain and is recorded as a smoke)."""
    files = hashlib.sha256(); results = [r for r in cohort['results'] if r['status'] == 'generated']
    if only is not None: results = [r for r in results if r['ordinal'] in only]
    for result in results:
        name = f"case-{result['ordinal']:06d}.npz"; raw = (readout/name).read_bytes()
        files.update(f"{name}:{hashlib.sha256(raw).hexdigest()}\n".encode())
        arrays = dict(np.load(io.BytesIO(raw), allow_pickle=False))
        payload = json.loads((scores/f"case-{result['ordinal']:06d}.json").read_bytes())
        need(payload['cohort_case'] == result['pin'], 'SELECTIVE_SCORE_CASE')
        metrics = next(x['metrics'] for x in payload['arms'] if x['mode'] == 'correct')
        yield result['ordinal'], arrays, metrics
    need(only is not None or files.hexdigest() == report['case_files'], 'SELECTIVE_READOUT_CASE_FILES')


def full_output(sim, E, G):
    m = min(E, G); return (sim[:m].sum(0)-(E-m)-(G-m))/(E+G-m)


def lens_part(readout, report, cohort, scores, roster, tau):
    K = len(roster); idx = [roster.index(n) for n in ADMITTED]; t = tau[idx]
    dS, g2 = [], []; acc_sum = np.zeros(K); ref_sum = np.zeros(K); acc_n = ref_n = 0; atoms = accepted = 0
    acc_m = acc_x = matched = extra = 0
    for ordinal, x, metrics in readout_cases(readout, report, cohort, scores, roster):
        E, G = metrics['expected_atoms'], metrics['generated_atoms']; m = min(E, G)
        need(x['guard'].shape == (G, K) and x['composed'].shape == (m, K) and x['snapped'].shape == (m, K), 'SELECTIVE_SHAPES')
        composed = full_output(x['composed'], E, G)
        need(np.allclose(composed, [metrics['full_output_mean'][n] for n in roster], rtol=0, atol=1e-12), 'SELECTIVE_FULL_OUTPUT')
        dS.append(full_output(x['snapped'], E, G)-composed)
        acc = (x['guard'][:, idx] >= t[None]).all(1)
        acc_sum += x['composed'][acc[:m]].sum(0); ref_sum += x['composed'][~acc[:m]].sum(0)
        acc_n += int(acc[:m].sum()); ref_n += int((~acc[:m]).sum()); atoms += G; accepted += int(acc.sum())
        acc_m += int(acc[:m].sum()); acc_x += int(acc[m:].sum()); matched += m; extra += G-m
        guarded = (np.where(acc[:m, None], x['composed'], 0.).sum(0)-(E-m)-acc[m:].sum())/(E+G-m)
        g2.append(guarded-composed)
    rng = np.random.default_rng(SEED); dS = np.array(dS); g2 = np.array(g2)
    S = {n: dict(delta=float(dS[:, i].mean()), ci=ci(dS[:, i], rng)) for i, n in enumerate(roster)}
    S_met = bool(sum(v['ci'][0] > 0 for v in S.values()) >= NEED)
    G1 = {n: dict(accepted=float(acc_sum[i]/acc_n) if acc_n else None, refused=float(ref_sum[i]/ref_n) if ref_n else None) for i, n in enumerate(roster)}
    for v in G1.values(): v['delta'] = None if None in (v['accepted'], v['refused']) else v['accepted']-v['refused']
    G2 = {n: dict(case_mean_delta=float(g2[:, i].mean()), ci=ci(g2[:, i], rng)) for i, n in enumerate(roster)}
    g1_met = bool(sum(v['delta'] is not None and v['delta'] > 0 for v in G1.values()) >= NEED)
    g2_met = bool(sum(v['case_mean_delta'] > 0 for v in G2.values()) >= NEED)
    return dict(cases=len(dS), snapped_emission=dict(per_lens=S, adopted=S_met),
                admitted_guard=dict(roster=list(ADMITTED), tau={n: float(tau[i]) for n, i in zip(ADMITTED, idx)},
                                    accept_rate=accepted/atoms, accept_rate_matched=acc_m/max(matched, 1),
                                    accept_rate_extra=acc_x/max(extra, 1), G1=G1, G2=G2, G1_met=g1_met, G2_met=g2_met,
                                    adopted=g1_met and g2_met, below_five_lens_floor=True))


def region_part(readout, report, cohort, scores, roster, conf, root, smoke):
    from audit.legal_answer_public_pack import authenticate
    from audit.legal_complete_answer_consumer import prepare
    from model.legal_answer_public_pack import PublicPack
    import torch
    values, codes = conf['values'], conf['codes']; offsets = conf['offsets']; where = {int(o): i for i, o in enumerate(conf['ordinals'])}
    source, rows, data, continuation, reader = authenticate(root); corpus, *_ = prepare(root); cache = corpus.cache
    need(corpus.data.native.pin == source.binding['native_bank'] == data.native.pin, 'SELECTIVE_CODE_CACHE_SPACE')
    pack = PublicPack(cohort['pack']['path'], cohort['pack']['pin']); need(pack.report['binding']['source'] == source.binding, 'SELECTIVE_SOURCE')
    K = len(roster); per = {d: dict(score=[], label=[], case=[], guarded=[], unguarded=[], random=[], answered=0, atoms=0,
                                    correct_answered=0, wrong_answered=0, extra_answered=0, matched=0, extra=0, missing=0,
                                    refused=0, ans_sim=np.zeros(K), abs_sim=np.zeros(K), ans_n=0, abs_n=0, combined=[])
           for d in (1, 2, 3)}
    rng_r = np.random.default_rng(SEED+1); refcodes_all = []; n_case = 0
    for ordinal, x, metrics in readout_cases(readout, report, cohort, scores, roster, set(where) if smoke else None):
        E, G = metrics['expected_atoms'], metrics['generated_atoms']; m = min(E, G); i = where[ordinal]
        lo, hi = int(offsets[i]), int(offsets[i+1]); need(hi-lo == G == len(x['guard']), 'SELECTIVE_GENERATED_COUNT')
        logp = values[lo:hi, :3]; gen = codes[lo:hi]
        row = pack.rows[ordinal]; doc = int(row['document']); a, b = map(int, source.documents[doc]); n = int(row['observed'])
        need(np.array_equal(source.mapping[a:a+n], row['uids'][:n]), 'SELECTIVE_REFERENCE_BOUNDARY')
        uids = source.mapping[a+n:b].tolist(); need(len(uids) == E, 'SELECTIVE_REFERENCE_COUNT')
        ref = torch.cat([cache.take(uids[k:k+128])[0] for k in range(0, len(uids), 128)]).numpy()
        refcodes_all.append(ref[:m])
        for d in (1, 2, 3):
            r = per[d]; p = np.exp(logp[:, :d].sum(1)); ans = p >= ANSWER
            ok = (gen[:m, :d] == ref[:m, :d]).all(1)
            r['score'].append(p[:m]); r['label'].append(ok); r['case'].append(np.full(m, n_case))
            sign = np.where(ok, 1., -1.)
            un = (sign.sum()-(E-m)-(G-m))/(E+G-m)
            gu = ((sign*ans[:m]).sum()-(E-m)-ans[m:].sum())/(E+G-m)
            k_abs = int((~ans).sum()); mask = np.ones(G, bool)
            if k_abs: mask[rng_r.choice(G, size=k_abs, replace=False)] = False
            ra = ((sign*mask[:m]).sum()-(E-m)-mask[m:].sum())/(E+G-m)
            r['guarded'].append(gu); r['unguarded'].append(un); r['random'].append(ra)
            r['answered'] += int(ans.sum()); r['atoms'] += G; r['refused'] += k_abs
            r['correct_answered'] += int((ok & ans[:m]).sum()); r['wrong_answered'] += int((~ok & ans[:m]).sum())
            r['extra_answered'] += int(ans[m:].sum()); r['matched'] += m; r['extra'] += G-m; r['missing'] += E-m
            r['ans_sim'] += x['composed'][ans[:m]].sum(0); r['abs_sim'] += x['composed'][~ans[:m]].sum(0)
            r['ans_n'] += int(ans[:m].sum()); r['abs_n'] += int((~ans[:m]).sum())
            comb = (np.where(ans[:m, None], x['snapped'], 0.).sum(0)-(E-m)-ans[m:].sum())/(E+G-m)
            r['combined'].append(comb-full_output(x['composed'], E, G))
        n_case += 1
    rng = np.random.default_rng(SEED+2); out = {}
    pool_report = json.loads((root/'wide-snap-pool-v1-20261104/report.json').read_bytes())
    pool_codes = torch.load(pool_report['pool']['path'], map_location='cpu', weights_only=True)['codes'].numpy()
    need(file_sha(Path(pool_report['pool']['path'])) == pool_report['pool']['sha256'], 'SELECTIVE_POOL_PIN')
    refs = np.concatenate(refcodes_all)
    for d, r in per.items():
        score = np.concatenate(r['score']); label = np.concatenate(r['label']); case = np.concatenate(r['case'])
        tuples, counts = np.unique(pool_codes[:, :d], axis=0, return_counts=True); top = tuples[counts.argmax()]
        dg = np.array(r['guarded'])-np.array(r['unguarded']); dr = np.array(r['guarded'])-np.array(r['random'])
        ranked = Ranked(score, label); A = ranked(); Aci = auroc_ci(ranked, case, n_case, rng); Gci = ci(dg, rng); Rci = ci(dr, rng)
        comb = np.array(r['combined'])
        out[str(d)] = dict(
            accuracy_matched=float(label.mean()), majority_pool_code_accuracy=float((refs[:, :d] == top[None]).all(1).mean()),
            auroc=A, auroc_ci=Aci, R1=bool(Aci[0] > .5),
            guarded_minus_unguarded=float(dg.mean()), guarded_minus_unguarded_ci=Gci, R2=bool(Gci[0] > 0),
            guarded_minus_random=float(dr.mean()), guarded_minus_random_ci=Rci, R2c=bool(Rci[0] > 0),
            unguarded_mean=float(np.mean(r['unguarded'])), guarded_mean=float(np.mean(r['guarded'])),
            random_mean=float(np.mean(r['random'])),
            rates=dict(answered=r['answered']/r['atoms'], refused=r['refused']/r['atoms'],
                       correctness=r['correct_answered']/max(r['matched']+r['missing'], 1),
                       hallucination=(r['wrong_answered']+r['extra_answered'])/r['atoms'],
                       matched=r['matched'], extra=r['extra'], missing=r['missing']),
            answered_vs_abstained_composed={n: dict(answered=float(r['ans_sim'][i]/r['ans_n']) if r['ans_n'] else None,
                                                    abstained=float(r['abs_sim'][i]/r['abs_n']) if r['abs_n'] else None)
                                            for i, n in enumerate(roster)},
            snapped_with_abstention_minus_composed={n: float(comb[:, i].mean()) for i, n in enumerate(roster)})
        out[str(d)]['adopted'] = bool(out[str(d)]['R1'] and out[str(d)]['R2'] and out[str(d)]['R2c'])
    score = np.concatenate(per[DEPTH]['score']); lab = np.concatenate(per[DEPTH]['label'])
    out['shuffled_confidence_auroc'] = Ranked(np.random.default_rng(SEED+3).permutation(score), lab)()
    reader.close(); source.close(); rows._mmap.close(); continuation.fresh(); pack.close()
    if hasattr(corpus, 'close'): corpus.close()
    return dict(cases=n_case, primary_depth=DEPTH, answer_threshold=ANSWER, depths=out, adopted=out[str(DEPTH)]['adopted'],
                reference_code_reads=n_case)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--part', choices=('lens', 'region'), required=True)
    for n in ('readout', 'output'): p.add_argument('--'+n, type=Path, required=True)
    p.add_argument('--readout-pin', required=True); p.add_argument('--confidence', type=Path); p.add_argument('--confidence-pin')
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    a = p.parse_args(); need(not a.output.exists(), 'SELECTIVE_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    need(file_sha(a.readout/'report.json') == a.readout_pin, 'SELECTIVE_READOUT_PIN')
    report = json.loads((a.readout/'report.json').read_bytes()); need(report['complete'] and not report['smoke'], 'SELECTIVE_READOUT')
    binding = json.loads((a.readout/'binding.json').read_bytes())
    root = Path('/zfs/archive/mnlm/evidence/fsv/29')
    cohort_dir = root/'planned-answer-cohort-full-v1-20261107'; scores = root/'planned-answer-scores-full-v1-20261107'
    need(file_sha(cohort_dir/'report.json') == report['cohort'] and file_sha(scores/'report.json') == report['scores'], 'SELECTIVE_COHORT_PINS')
    cohort = json.loads((cohort_dir/'report.json').read_bytes()); roster = list(report['tau'])
    tau = np.array([report['tau'][n] for n in roster])
    identity = dict(schema=SCHEMA, part=a.part, readout=a.readout_pin, cohort=report['cohort'], scores=report['scores'],
                    calibration=report['calibration'], code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE})
    write_committed(a.output/'binding.json', identity)
    if a.part == 'lens':
        result = lens_part(a.readout, report, cohort, scores, roster, tau)
    else:
        need(a.confidence is not None and file_sha(a.confidence/'report.json') == a.confidence_pin, 'SELECTIVE_CONFIDENCE_PIN')
        cr = json.loads((a.confidence/'report.json').read_bytes())
        need(cr['complete'] and cr['cohort'] == report['cohort'], 'SELECTIVE_CONFIDENCE'); identity['smoke'] = cr['smoke']
        raw = (a.confidence/'confidence.npz').read_bytes(); need(hashlib.sha256(raw).hexdigest() == cr['confidence'], 'SELECTIVE_CONFIDENCE_BYTES')
        conf = dict(np.load(io.BytesIO(raw), allow_pickle=False)); identity['confidence'] = a.confidence_pin
        result = region_part(a.readout, report, cohort, scores, roster, conf, root, cr['smoke'])
    report_out = dict(identity, complete=True, **result, seconds=time.perf_counter()-began, gpu_used=False,
                      acceptance='author-checked', semantic_validity_established=False)
    pin = write_committed(a.output/'report.json', report_out)
    print(json.dumps(dict(complete=True, report=pin)), flush=True)


if __name__ == '__main__':
    main()
