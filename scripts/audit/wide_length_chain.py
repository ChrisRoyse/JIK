"""Length-plan pilot, then the continued predictor with a planned length evaluated as before (#29).

Operator go-ahead 2026-11-07 ("go with your recommendation and complete training and evaluation").
Written before the pilot ran. Stages, each its own process (GPU stages under the lease), every
report pinned into the next; events in chain-events.jsonl:
  1 length-plan-pilot (audit/length_plan_pilot.py); no winner stops the chain.
  2 the 200-case public pilot cohort with planned_snap (w128-l2-e3 plus the winner's head; same
    sample seed), its scores and the length-separated readout against w128-l2-e3's pilot
    (continued-answer-*-pilot-v1-20261105, sampled_snap).
  3 predeclared: the full cohort runs iff, in that readout's correct-mode comparison on side
    'all', the planned run's mean length error is lower than w128-l2-e3's.
  4 the full cohort, scores and readout against w128-l2-e3's full run (continued-answer-*-full-v2).
  5 predeclared adoption: planned_snap is adopted iff on the full readout (side 'all') its length
    error is lower and its full-output case-mean delta (missing and extra atoms at -1) is positive
    on at least ADOPT_LENSES of the 6 lenses.
A completed readout is reused (pin logged); --pilot-version/--full-version name a rerun after a failure.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.wide_evaluation_chain import HERE, ROOT, log, stage
from audit.wide_followup2_chain import evaluate_run
from lenscommon import LEASE
from text.constellation_corpus import file_sha, need

CONT = ROOT/'wide-continue-training-v1-20261105'
AGAINST = dict(pilot=('continued-answer-cohort-pilot-v1-20261105', 'continued-answer-scores-pilot-v1-20261105'),
               full=('continued-answer-cohort-full-v2-20261105', 'continued-answer-scores-full-v2-20261105'))
ARCH, ADOPT_LENSES = 'w128-l2-e3-plan', 4


def readout(chain, a, pin, extra, name, version):
    rd = ROOT/f'length-separated-readout-planned-{name}-{version}-{a.tag}'
    if (rd/'report.json').exists():
        log(chain, stage=f'planned-{name}-{version}', event='reused', sha256=file_sha(rd/'report.json'))
        report = json.loads((rd/'report.json').read_bytes())
    else:
        report = evaluate_run(chain, 'planned', a.tag, CONT, pin, 'planned_snap', ARCH, extra, name, version, against=AGAINST[name])
    row = next(r for r in report['against']['correct_mode'] if r['side'] == 'all')
    ties = sum(v['tie'] for v in row['lenses'].values()); total = row['cases']*len(row['lenses'])
    log(chain, event=f'{name}_readout', length_error_this=row['mean_abs_log_length_error_this'],
        length_error_other=row['mean_abs_log_length_error_other'], overlap_ties=ties, overlap_comparisons=total,
        full_output={k: v['case_mean_delta'] for k, v in row['full_output']['lenses'].items()})
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--chain', type=Path, required=True)
    p.add_argument('--tag', default='20261107'); p.add_argument('--pilot-version', default='v1')
    p.add_argument('--full-version', default='v1')
    a = p.parse_args(); a.chain.mkdir(parents=True, exist_ok=True); log(a.chain, event='chain_start')
    need(not LEASE.exists(), 'LENGTH_CHAIN_GPU_LEASE_HELD')
    pilot = ROOT/f'length-plan-pilot-v1-{a.tag}'
    if (pilot/'report.json').exists(): log(a.chain, stage='length-plan-pilot', event='reused', sha256=file_sha(pilot/'report.json'))
    else: stage(a.chain, 'length-plan-pilot', [HERE/'length_plan_pilot.py', '--cuda', '--output', pilot], pilot/'report.json')
    report = json.loads((pilot/'report.json').read_bytes()); need(report['complete'] and not report['smoke'], 'LENGTH_CHAIN_PILOT')
    log(a.chain, event='pilot_winner', winner=report['winner'], L={k: v['L'] for k, v in report['results'].items()})
    adopted = None
    if report['winner']:
        plan = pilot/'winner'; plan_pin = file_sha(plan/'report.json'); need(report['winner_report'] == plan_pin, 'LENGTH_CHAIN_WINNER_PIN')
        pin = file_sha(CONT/'report.json'); extra = ['--plan', plan, '--plan-pin', plan_pin]
        row = readout(a.chain, a, pin, extra, 'pilot', a.pilot_version)
        full = row['mean_abs_log_length_error_this'] < row['mean_abs_log_length_error_other']
        log(a.chain, event='full_decision', full=full)
        if full:
            row = readout(a.chain, a, pin, extra, 'full', a.full_version)
            positive = sum(v['case_mean_delta'] > 0 for v in row['full_output']['lenses'].values())
            adopted = row['mean_abs_log_length_error_this'] < row['mean_abs_log_length_error_other'] and positive >= ADOPT_LENSES
            log(a.chain, event='adoption', adopted=adopted, positive_full_output_lenses=positive, required=ADOPT_LENSES)
    log(a.chain, event='chain_complete', winner=report['winner'], adopted=adopted)


if __name__ == '__main__':
    main()
