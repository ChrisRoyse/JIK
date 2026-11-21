"""Predeclared length-separated readout of a wide-answer-scores run (#29).

Written 2026-11-05 after wide-answer-scores-full-v1 (report 96e2b127...) and before this
readout was computed. That score counts every missing or extra atom as -1, so it mixes two
failures: stopping at the wrong length and placing the wrong meaning. Copy-current was given
the oracle length, so the two rows were not like for like. This readout adds views; it
changes no existing score, threshold or gate. From the persisted per-case score files only
(no model, no reference re-read, CPU only), per side (development, query, all) and mode:
  matched      per lens, similarity over the positions the model did generate
               (index < min(generated, reference)), atom mean and case mean.
  copy_same    copy-current on exactly those positions of those cases, and the per-case
               difference model minus copy (case mean, cases better / worse).
  first        position 0 only, for cases with at least one generated atom, model and copy.
  length       missing and extra fractions of reference positions, median generated/reference,
               mean |log((generated+1)/(reference+1))|.
  paired       correct minus control on positions generated in both modes.
With --against (another scores run over the same cohort cases), correct mode only: per case,
this run minus the other on positions both generated, and both runs' length errors; added
2026-11-07 before the length-plan pilot ran (no earlier result is changed by it): per case, this
run's full-output mean (missing and extra atoms at -1) minus the other's, on every case.
Every case file is bound to the cohort report's pin for its case before it is read.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from model.complete_answer_comparison import MODES
from text.constellation_corpus import file_sha, need


def cases(scores, scores_pin, cohort, cohort_pin):
    need(file_sha(scores/'report.json') == scores_pin and file_sha(cohort/'report.json') == cohort_pin, 'READOUT_PINS')
    report = json.loads((scores/'report.json').read_bytes()); coh = json.loads((cohort/'report.json').read_bytes())
    need(report['complete'] and report['all_cases_accounted'] and report['cohort'] == cohort_pin, 'READOUT_SCORES_COHORT')
    files = hashlib.sha256(); seen = 0
    for result in coh['results']:
        if result['status'] != 'generated': continue
        path = scores/f"case-{result['ordinal']:06d}.json"; raw = path.read_bytes()
        payload = json.loads(raw); need(payload['cohort_case'] == result['pin'], 'READOUT_CASE_BINDING')
        files.update(f"{path.name}:{hashlib.sha256(raw).hexdigest()}\n".encode()); seen += 1
        yield payload
    need(seen == report['scored_cases'], 'READOUT_COVERAGE')
    cases.digest = files.hexdigest()


class Group:
    def __init__(self, roster):
        self.roster = roster; self.n = 0; self.matched_cases = 0; self.first_cases = 0
        self.atom = {k: {r: [0., 0] for r in roster} for k in ('model', 'copy')}
        self.case = {k: {r: [] for r in roster} for k in ('model', 'copy', 'delta')}
        self.first = {k: {r: [] for r in roster} for k in ('model', 'copy')}
        self.missing = self.extra = self.expected = 0; self.ratio = []; self.logerr = []

    def add(self, metrics, copy):
        e, g, m = metrics['expected_atoms'], metrics['generated_atoms'], metrics['matched_positions']
        need(m == min(e, g), 'READOUT_MATCHED'); self.n += 1
        self.missing += metrics['missing']; self.extra += metrics['extra']; self.expected += e
        self.ratio.append(g/e); self.logerr.append(abs(math.log((g+1)/(e+1))))
        if m == 0: return
        self.matched_cases += 1; self.first_cases += 1
        for r in self.roster:
            v = metrics['per_slot'][r][:m]; c = copy[r][:m]
            need(all(x > -1. for x in v), 'READOUT_MATCHED_MISSING')
            self.atom['model'][r][0] += math.fsum(v); self.atom['model'][r][1] += m
            self.atom['copy'][r][0] += math.fsum(c); self.atom['copy'][r][1] += m
            mm, cm = math.fsum(v)/m, math.fsum(c)/m
            self.case['model'][r].append(mm); self.case['copy'][r].append(cm); self.case['delta'][r].append(mm-cm)
            self.first['model'][r].append(v[0]); self.first['copy'][r].append(c[0])

    def finish(self):
        out = dict(cases=self.n, cases_with_match=self.matched_cases, reference_atoms=self.expected,
                   missing_fraction=self.missing/self.expected if self.expected else None,
                   extra_per_reference_atom=self.extra/self.expected if self.expected else None,
                   median_length_ratio=float(np.median(self.ratio)) if self.ratio else None,
                   mean_abs_log_length_error=float(np.mean(self.logerr)) if self.logerr else None, lenses={})
        for r in self.roster:
            d = np.array(self.case['delta'][r])
            out['lenses'][r] = dict(
                matched_atom_mean=self.atom['model'][r][0]/max(1, self.atom['model'][r][1]),
                copy_same_atom_mean=self.atom['copy'][r][0]/max(1, self.atom['copy'][r][1]),
                matched_case_mean=float(np.mean(self.case['model'][r])) if len(d) else None,
                copy_same_case_mean=float(np.mean(self.case['copy'][r])) if len(d) else None,
                model_minus_copy_case_mean=float(d.mean()) if len(d) else None,
                model_better=int((d > 0).sum()), model_worse=int((d < 0).sum()),
                first_model=float(np.mean(self.first['model'][r])) if self.first['model'][r] else None,
                first_copy=float(np.mean(self.first['copy'][r])) if self.first['copy'][r] else None)
        return out


def common(a, b, roster):
    k = min(a['matched_positions'], b['matched_positions'])
    if k == 0: return None
    return {r: math.fsum(x-y for x, y in zip(a['per_slot'][r][:k], b['per_slot'][r][:k]))/k for r in roster}


def deltas(rows, roster):
    out = {}
    for r in roster:
        d = np.array([x[r] for x in rows])
        out[r] = dict(case_mean_delta=float(d.mean()) if len(d) else None, positive=int((d > 0).sum()),
                      negative=int((d < 0).sum()), tie=int((d == 0).sum()))
    return dict(cases=len(rows), lenses=out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores', type=Path, required=True); p.add_argument('--scores-pin', required=True)
    p.add_argument('--cohort', type=Path, required=True); p.add_argument('--cohort-pin', required=True)
    p.add_argument('--against', type=Path); p.add_argument('--against-pin')
    p.add_argument('--against-cohort', type=Path); p.add_argument('--against-cohort-pin')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); need(not a.output.exists(), 'READOUT_OUTPUT_EXISTS'); began = time.perf_counter()
    other = {}
    if a.against is not None:
        need(None not in (a.against_pin, a.against_cohort, a.against_cohort_pin), 'READOUT_AGAINST_ARGS')
        for payload in cases(a.against, a.against_pin, a.against_cohort, a.against_cohort_pin):
            other[payload['ordinal']] = {x['mode']: x['metrics'] for x in payload['arms'] if x['mode'] == 'correct'}['correct']
        against_digest = cases.digest
    groups = {}; paired = {}; versus = {}; roster = None; ordinals = set()
    for payload in cases(a.scores, a.scores_pin, a.cohort, a.cohort_pin):
        roster = roster or tuple(payload['roster']); side = payload['identity']['side']; ordinals.add(payload['ordinal'])
        arms = {x['mode']: x['metrics'] for x in payload['arms']}; need(set(arms) == set(MODES), 'READOUT_MODES')
        for s in (side, 'all'):
            for mode, metrics in arms.items():
                groups.setdefault((s, mode), Group(roster)).add(metrics, payload['copy_current'])
            for control in MODES[1:]:
                d = common(arms['correct'], arms[control], roster)
                if d is not None: paired.setdefault((s, control), []).append(d)
            if other:
                need(payload['ordinal'] in other, 'READOUT_AGAINST_CASE_MISSING')
                b = other[payload['ordinal']]; need(b['expected_atoms'] == arms['correct']['expected_atoms'], 'READOUT_AGAINST_REFERENCE')
                row = versus.setdefault(s, dict(rows=[], full=[], err_this=[], err_other=[]))
                row['full'].append({r: arms['correct']['full_output_mean'][r]-b['full_output_mean'][r] for r in roster})
                d = common(arms['correct'], b, roster)
                if d is not None: row['rows'].append(d)
                for key, m in (('err_this', arms['correct']), ('err_other', b)):
                    row[key].append(abs(math.log((m['generated_atoms']+1)/(m['expected_atoms']+1))))
    digest = cases.digest
    if other: need(set(other) == ordinals, 'READOUT_AGAINST_CASES_DIFFER')
    result = dict(schema='length-separated-readout-v1', scores=a.scores_pin, cohort=a.cohort_pin, case_files=digest,
                  groups=[dict(side=s, mode=m, **g.finish()) for (s, m), g in sorted(groups.items())],
                  paired=[dict(side=s, control=c, **deltas(v, roster)) for (s, c), v in sorted(paired.items())],
                  code={'audit/length_separated_readout.py': file_sha(Path(__file__).resolve())},
                  gpu_used=False, reference_reads=0, acceptance='author-checked', semantic_validity_established=False)
    if other:
        result['against'] = dict(scores=a.against_pin, cohort=a.against_cohort_pin, case_files=against_digest,
                                 correct_mode=[dict(side=s, **deltas(v['rows'], roster),
                                                    full_output=deltas(v['full'], roster),
                                                    mean_abs_log_length_error_this=float(np.mean(v['err_this'])),
                                                    mean_abs_log_length_error_other=float(np.mean(v['err_other'])),
                                                    length_error_this_lower=float(np.mean(np.array(v['err_this']) < np.array(v['err_other']))))
                                               for s, v in sorted(versus.items())])
    result['seconds'] = time.perf_counter()-began
    a.output.mkdir(parents=True); write_committed(a.output/'report.json', result)
    print(json.dumps(dict(complete=True, path=str(a.output/'report.json'))), flush=True)


if __name__ == '__main__':
    main()
