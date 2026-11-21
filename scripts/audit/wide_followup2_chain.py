"""Run the second set of predeclared #29 follow-ups after wide-followup-chain-v3, failing closed.

Operator go-ahead 2026-11-05 ("complete all recommendations"), after retrieval-placement-pilot-v1
(104fef83...) and scheduled-sampling-pilot-v1 (e9b781e5..., no winner). Each stage its own process
(GPU stages under the lease), every report pinned into the next. Events: chain-events.jsonl.
  A retrieval placement inside generation (w128-full unchanged, decoding sampled_retrieval):
    1 retrieval-gate (audit/retrieval_decoding.py);
    2 the 200-case public pilot (same sample seed as w128-full's pilot), its scores and the
      length-separated readout against w128-full's pilot (sampled_snap);
    3 predeclared decision: the full cohort runs iff, in the readout's correct-mode comparison
      on side 'all', this run's case-mean similarity minus w128-full's (positions both generated)
      is positive on at least FULL_LENSES of the 6 lenses.
  B stop-head pilot (audit/stop_head_pilot.py); only with a winner: its 200-case pilot, scores
    and readout against w128-full's pilot (sampled_snap).
  Then the full cohorts, scores and readouts against w128-full's full run: A if its decision
  says so, B if it has a winner.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.wide_evaluation_chain import HERE, POOL, ROOT, log, stage
from audit.wide_followup_chain import BASE_RUNS
from lenscommon import LEASE
from text.constellation_corpus import file_sha, need

TRAIN = ROOT/'wide-full-training-v1-20261104'
RETRIEVAL = ROOT/'retrieval-placement-pilot-v1-20261105-r2'
FULL_LENSES = 4


def evaluate_run(chain, label, tag, full, full_pin, decoding, arch, extra, name, version='v1', against=None):
    """against: (cohort, scores) directory names under ROOT to compare with; default w128-full's BASE_RUNS[name]."""
    sfx = '' if version == 'v1' else f'-{version}'
    sample = ['--sample', '200'] if name == 'pilot' else []
    pool = ['--pool', POOL, '--pool-pin', file_sha(POOL/'report.json')]
    coh = ROOT/f'{label}-answer-cohort-{name}-{version}-{tag}'; sc = ROOT/f'{label}-answer-scores-{name}-{version}-{tag}'
    rd = ROOT/f'length-separated-readout-{label}-{name}-{version}-{tag}'
    cpin = stage(chain, f'{label}-cohort-{name}{sfx}', [HERE/'wide_answer_cohort.py', '--cuda', '--output', coh, '--full', full,
                                                  '--full-pin', full_pin, '--decoding', decoding, *pool, *extra, *sample],
                 coh/'report.json')
    spin = stage(chain, f'{label}-scores-{name}{sfx}', [HERE/'wide_answer_scores.py', '--cohort', coh, '--cohort-pin', cpin,
                                                   '--output', sc, '--arch', arch], sc/'report.json')
    bc, bs = (ROOT/x for x in (against or BASE_RUNS[name]))
    stage(chain, f'{label}-readout-{name}{sfx}', [HERE/'length_separated_readout.py', '--scores', sc, '--scores-pin', spin,
                                             '--cohort', coh, '--cohort-pin', cpin, '--against', bs,
                                             '--against-pin', file_sha(bs/'report.json'), '--against-cohort', bc,
                                             '--against-cohort-pin', file_sha(bc/'report.json'), '--output', rd], rd/'report.json')
    return json.loads((rd/'report.json').read_bytes())


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--chain', type=Path, required=True)
    p.add_argument('--tag', default='20261105')
    a = p.parse_args(); a.chain.mkdir(parents=True, exist_ok=True); log(a.chain, event='chain_start')
    need(not LEASE.exists(), 'FOLLOWUP2_GPU_LEASE_HELD')
    train_pin = file_sha(TRAIN/'report.json'); ret_pin = file_sha(RETRIEVAL/'report.json')
    gate = ROOT/f'retrieval-decoding-gate-v1-{a.tag}'
    stage(a.chain, 'retrieval-gate', [HERE/'retrieval_decoding.py', '--cuda', '--output', gate], gate/'report.json')
    ret_args = ['--retrieval', RETRIEVAL, '--retrieval-pin', ret_pin]
    readout = evaluate_run(a.chain, 'retrieval', a.tag, TRAIN, train_pin, 'sampled_retrieval', 'w128-retrieval', ret_args, 'pilot')
    row = next(r for r in readout['against']['correct_mode'] if r['side'] == 'all')
    positive = sum(v['case_mean_delta'] is not None and v['case_mean_delta'] > 0 for v in row['lenses'].values())
    ret_full = positive >= FULL_LENSES
    log(a.chain, event='retrieval_decision', positive_lenses=positive, required=FULL_LENSES, full=ret_full)
    stop = ROOT/f'stop-head-pilot-v1-{a.tag}'
    stage(a.chain, 'stop-head', [HERE/'stop_head_pilot.py', '--cuda', '--output', stop], stop/'report.json')
    winner = json.loads((stop/'report.json').read_bytes())['winner']; log(a.chain, event='stop_winner', winner=winner)
    if winner:
        win = stop/'winner'; win_pin = file_sha(win/'report.json')
        evaluate_run(a.chain, 'stop', a.tag, win, win_pin, 'sampled_snap', 'w128-stop', [], 'pilot')
    if ret_full:
        evaluate_run(a.chain, 'retrieval', a.tag, TRAIN, train_pin, 'sampled_retrieval', 'w128-retrieval', ret_args, 'full')
    if winner:
        evaluate_run(a.chain, 'stop', a.tag, win, win_pin, 'sampled_snap', 'w128-stop', [], 'full')
    log(a.chain, event='chain_complete', retrieval_full=ret_full, stop_winner=winner)


if __name__ == '__main__':
    main()
