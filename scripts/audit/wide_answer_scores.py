"""Post-generation private scoring of wide-answer-cohort-v1 (#29). No model is loaded.

Written 2026-11-04 before any wide trajectory was scored. Metrics are those of
model/complete_answer_comparison.trace_score, unchanged: per reference position and per sense
the native similarity of the generated atom to the reference atom (absent positions -1),
extra generated atoms penalised at -1 in the full-output mean; ended / censored / exact
reference length; paired correct-minus-control deltas for the reversed and TRAIN-donor
prefixes; the copy-current baseline (last observed atom repeated, oracle length). The
cohort aggregates are model/complete_answer_summary.Summary, unchanged. Added here, also
fixed now: generated-versus-reference length (median ratio, Spearman) per mode. Every trace
of a case is replayed and authenticated (all stop decisions re-derived) before that case's
reference is read. CPU only.
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.legal_answer_cohort_scores import References  # hides CUDA for this process
import numpy as np
from audit.legal_answer_public_pack import authenticate
from audit.complete_answer_evaluation import ROOT
from claims.process_conditions import write_committed
from model.complete_answer_cohort import case_authority
from model.complete_answer_comparison import MODES
from model.complete_answer_evaluation import public_inputs
from model.complete_answer_scores import native_similarity
from model.complete_answer_summary import Summary
from model.legal_answer_public_pack import PublicPack
from model.wide_answer_trace import replay
from text.constellation_corpus import file_sha, need

ARCH = 'w128-full'
CODE = ('audit/wide_answer_scores.py', 'model/wide_answer_trace.py', 'model/complete_answer_scores.py',
        'model/complete_answer_summary.py', 'audit/legal_answer_cohort_scores.py')
INVARIANTS = ('model', 'target', 'roster', 'seed', 'context', 'cache_bytes', 'serialized_event_bytes', 'observed_atoms',
              'request', 'request_descriptor', 'decoding', 'pool', 'cap')


def score(path, pin, future, roster):
    expected = len(future); generated = 0; ended = False; slots = {n: [-1.]*expected for n in roster}
    for event in replay(path, pin):
        if event['kind'] == 'end': ended = True; continue
        if generated < expected:
            for n in roster: slots[n][generated] = native_similarity(event['slots'][n], future[generated][n])
        generated += 1
    report = json.loads((Path(path)/'report.json').read_bytes()); extra = max(0, generated-expected)
    return dict(expected_atoms=expected, generated_atoms=generated, ended=ended,
                ended_at_reference_boundary=ended and generated == expected, censored=not ended,
                matched_positions=min(generated, expected), missing=max(0, expected-generated), extra=extra,
                per_slot=slots, full_output_mean={n: (sum(v)-extra)/(expected+extra) for n, v in slots.items()},
                status=report['status'], refusal=report['refusal'])


def spearman(x, y):
    if len(x) < 3: return None
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return float(np.corrcoef(rx, ry)[0, 1])


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--cohort-pin', required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--arch', default=ARCH, help='label of the scored model in the summary')
    a = p.parse_args(); a.output.mkdir(parents=True, exist_ok=True); began = time.perf_counter()
    need(file_sha(a.cohort/'report.json') == a.cohort_pin, 'WIDE_SCORE_COHORT_PIN')
    cohort = json.loads((a.cohort/'report.json').read_bytes()); need(cohort['complete'], 'WIDE_SCORE_COHORT_INCOMPLETE')
    pipe = json.loads((ROOT/'interleaved-pipeline-v4-20261031/evaluation/full/request.json').read_bytes())
    need(file_sha(ROOT/'interleaved-pipeline-v4-20261031/evaluation/full/request.json') == cohort['request'], 'WIDE_SCORE_REQUEST')
    pack = PublicPack(cohort['pack']['path'], cohort['pack']['pin']); roster = tuple(pack.roster)
    by_ordinal = {c['ordinal']: c for c in pack.cases}
    source, rows, data, continuation, reader = authenticate(ROOT)
    need(pack.report['binding']['source'] == source.binding, 'WIDE_SCORE_SOURCE_AUTHORITY')
    refs = References(source, data, reader, pack, a.output)
    identity = dict(schema='wide-answer-scores-v1', cohort=a.cohort_pin, arch=a.arch, code={n: file_sha(Path(__file__).resolve().parents[1]/n)
                    for n in CODE})
    path = a.output/'binding.json'
    if path.exists(): need(json.loads(path.read_bytes()) == identity, 'WIDE_SCORE_BINDING_CHANGED')
    else: write_committed(path, identity)
    summary = Summary(); lengths = {m: [] for m in MODES}; status = {m: {} for m in MODES}; gaps = []
    copy = {n: dict(case_sum=0., atom_sum=0., atoms=0) for n in roster}; copied = 0; actions = dict(scored=0, reused=0, gap=0)
    for k, result in enumerate(cohort['results']):
        row = by_ordinal[result['ordinal']]; case_dir = a.cohort/'run'/result['path']
        need(file_sha(case_dir/'case.json') == result['pin'], 'WIDE_SCORE_CASE_PIN')
        c = json.loads((case_dir/'case.json').read_bytes())
        if c['status'] != 'generated':
            need(c['status'] == 'CONTROL_UNAVAILABLE_NATIVE_IDENTICAL', 'WIDE_SCORE_STATUS'); gaps.append(row['ordinal'])
            actions['gap'] += 1; continue
        dest = a.output/f"case-{row['ordinal']:06d}.json"
        if dest.exists():
            payload = json.loads(dest.read_bytes()); need(payload['cohort_case'] == result['pin'], 'WIDE_SCORE_SAVED_CASE')
            actions['reused'] += 1
        else:
            public = pack.load(row['public']); _, pins = public_inputs(public, roster)
            auth = case_authority(pipe['authority'], row)
            need(c['binding']['public'] == json.loads(json.dumps(pins, sort_keys=True)) and c['binding']['authority'] == auth,
                 'WIDE_SCORE_PUBLIC_BINDING')
            manifests = {}
            for mode in MODES:  # authenticate every trajectory before any reference read
                t = c['traces'][mode]; tp = case_dir/t['path']
                for event in replay(tp, t['pin']): del event
                req = json.loads((tp/'request.json').read_bytes())
                need(req['prefix'] == pins[mode]['prefix'] and req['request'] == pins[mode]['request']
                     and req['authority'] == auth and req['reference_visible'] is False, 'WIDE_SCORE_TRACE_CONTEXT')
                manifests[mode] = {k: req[k] for k in INVARIANTS}
            shared = {k: v for k, v in manifests['correct'].items() if k != 'request' and k != 'request_descriptor'}
            need(all({k: v for k, v in x.items() if k in shared} == shared for x in manifests.values()), 'WIDE_SCORE_UNMATCHED_ARMS')
            private = refs(row['ordinal'], public); future = private['future']
            arms = [dict(architecture=a.arch, proposal='assembled', mode=mode,
                         metrics=score(case_dir/c['traces'][mode]['path'], c['traces'][mode]['pin'], future, roster))
                    for mode in MODES]
            lookup = {x['mode']: x['metrics'] for x in arms}; paired = []
            for control in MODES[1:]:
                paired.append(dict(architecture=a.arch, proposal='assembled', control=control, per_slot={n: dict(
                    reference_mean_delta=math.fsum(x-y for x, y in zip(lookup['correct']['per_slot'][n],
                                                                       lookup[control]['per_slot'][n]))/len(future),
                    full_output_mean_delta=lookup['correct']['full_output_mean'][n]-lookup[control]['full_output_mean'][n])
                    for n in roster}))
            last = public['correct']['frames'][-1]
            baseline = {n: [native_similarity(last[n], f[n]) for f in future] for n in roster}
            payload = dict(cohort_case=result['pin'], ordinal=row['ordinal'], identity=private['identity'],
                           models={a.arch: manifests['correct']}, roster=list(roster), expected={a.arch: ['assembled']},
                           arms=arms, paired=paired, copy_current=baseline)
            write_committed(dest, payload); actions['scored'] += 1; del public, private, future
        summary.add(payload)
        for x in payload['arms']:
            m = x['metrics']; lengths[x['mode']].append((m['expected_atoms'], m['generated_atoms'], m['ended']))
            status[x['mode']][m['status']] = status[x['mode']].get(m['status'], 0)+1
        for n in roster:
            v = payload['copy_current'][n]; copy[n]['case_sum'] += sum(v)/len(v); copy[n]['atom_sum'] += sum(v); copy[n]['atoms'] += len(v)
        copied += 1
        if (k+1) % 500 == 0: print(json.dumps(dict(done=k+1, of=len(cohort['results']), **actions)), flush=True)
    length = {}
    for mode, v in lengths.items():
        e = np.array([x[0] for x in v]); g = np.array([x[1] for x in v])
        length[mode] = dict(cases=len(v), reference_median=float(np.median(e)), generated_median=float(np.median(g)),
                            reference_mean=float(e.mean()), generated_mean=float(g.mean()),
                            median_ratio=float(np.median(g/e)), spearman=spearman(g, e), ended=int(sum(x[2] for x in v)),
                            status=status[mode])
    result = dict(identity, complete=True, cases=len(cohort['results']), scored_cases=len(summary.seen), gaps=gaps,
                  all_cases_accounted=len(summary.seen)+len(gaps) == len(cohort['results']), actions=actions,
                  summary=summary.finish(), lengths=length,
                  copy_current={n: dict(case_mean=v['case_sum']/copied, atom_mean=v['atom_sum']/v['atoms'], oracle_length=True)
                                for n, v in copy.items()},
                  reference_reads=len(refs.calls), seconds=time.perf_counter()-began, gpu_used=False, acceptance='author-checked',
                  semantic_validity_established=False)
    need(result['all_cases_accounted'], 'WIDE_SCORE_COVERAGE')
    reader.close(); source.close(); rows._mmap.close(); continuation.fresh(); pack.close()
    dest = a.output/'report.json'; i = 0
    while dest.exists(): i += 1; dest = a.output/f'report-reopen-{i:06d}.json'
    write_committed(dest, result); print(json.dumps(dict(complete=True, path=str(dest))), flush=True)


if __name__ == '__main__':
    main()
