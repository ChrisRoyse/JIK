"""Run the predeclared follow-up stages of #29 after the wide evaluation, failing closed.

Operator go-ahead 2026-11-05 ("complete your full recommendations"). In order, each stage its own
process (GPU stages under the lease), every report pinned into the next:
1 retrieval-placement-pilot-v1 (context-weighted sampler over real region atoms);
2 scheduled-sampling-pilot-v1 (early stopping); its predeclared criterion names a winner or none;
3 only with a winner: the 200-case public pilot (wide-answer-cohort --sample 200, same sample seed
  as the w128-full pilot), its scores, and the length-separated readout against w128-full's pilot;
4 only with a winner: the full public cohort, its scores, and the readout against w128-full's full
  scores (wide-answer-scores-full-v1).
Events go to chain-events.jsonl in the chain directory. --retrieval-report/--retrieval-pin reuse a
completed retrieval stage (pin-checked) when a later stage is rerun under a new tag.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from audit.wide_evaluation_chain import HERE, POOL, ROOT, log, stage
from lenscommon import LEASE
from text.constellation_corpus import file_sha, need

BASE_RUNS = dict(pilot=('wide-answer-cohort-pilot-v1-20261104', 'wide-answer-scores-pilot-v1-20261104'),
                 full=('wide-answer-cohort-full-v1-20261104', 'wide-answer-scores-full-v1-20261104'))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--chain', type=Path, required=True)
    p.add_argument('--tag', default='20261105')
    p.add_argument('--retrieval-report', type=Path); p.add_argument('--retrieval-pin')
    a = p.parse_args(); a.chain.mkdir(parents=True, exist_ok=True); log(a.chain, event='chain_start')
    need(not LEASE.exists(), 'FOLLOWUP_GPU_LEASE_HELD')
    need((a.retrieval_report is None) == (a.retrieval_pin is None), 'FOLLOWUP_RETRIEVAL_ARGS')
    if a.retrieval_report is not None:
        need(file_sha(a.retrieval_report) == a.retrieval_pin and json.loads(a.retrieval_report.read_bytes()).get('complete') is True,
             'FOLLOWUP_RETRIEVAL_PIN')
        log(a.chain, stage='retrieval', event='reused', report=str(a.retrieval_report), sha256=a.retrieval_pin)
    else:
        ret = ROOT/f'retrieval-placement-pilot-v1-{a.tag}'
        stage(a.chain, 'retrieval', [HERE/'retrieval_placement_pilot.py', '--cuda', '--output', ret], ret/'report.json')
    ss = ROOT/f'scheduled-sampling-pilot-v1-{a.tag}'
    stage(a.chain, 'scheduled-sampling', [HERE/'scheduled_sampling_pilot.py', '--cuda', '--output', ss], ss/'report.json')
    winner = json.loads((ss/'report.json').read_bytes())['winner']; log(a.chain, event='ss_winner', winner=winner)
    if winner is None:
        log(a.chain, event='chain_complete', reason='no scheduled-sampling winner'); return
    win = ss/'winner'; win_pin = file_sha(win/'report.json'); pool = ['--pool', POOL, '--pool-pin', file_sha(POOL/'report.json')]
    for name, sample in (('pilot', ['--sample', '200']), ('full', [])):
        coh = ROOT/f'ss-answer-cohort-{name}-v1-{a.tag}'; sc = ROOT/f'ss-answer-scores-{name}-v1-{a.tag}'
        rd = ROOT/f'length-separated-readout-ss-{name}-v1-{a.tag}'
        cpin = stage(a.chain, f'cohort-{name}', [HERE/'wide_answer_cohort.py', '--cuda', '--output', coh, '--full', win,
                                                  '--full-pin', win_pin, '--decoding', 'sampled_snap', *pool, *sample], coh/'report.json')
        spin = stage(a.chain, f'scores-{name}', [HERE/'wide_answer_scores.py', '--cohort', coh, '--cohort-pin', cpin, '--output', sc,
                                                 '--arch', f'w128-{winner}'], sc/'report.json')
        bc, bs = (ROOT/x for x in BASE_RUNS[name])
        stage(a.chain, f'readout-{name}', [HERE/'length_separated_readout.py', '--scores', sc, '--scores-pin', spin,
                                           '--cohort', coh, '--cohort-pin', cpin, '--against', bs, '--against-pin', file_sha(bs/'report.json'),
                                           '--against-cohort', bc, '--against-cohort-pin', file_sha(bc/'report.json'), '--output', rd],
              rd/'report.json')
    log(a.chain, event='chain_complete')


if __name__ == '__main__':
    main()
