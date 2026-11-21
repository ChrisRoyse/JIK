"""Continue w128-l2 training to three epochs, then evaluate it as w128-full was (#29), failing closed.

Operator go-ahead 2026-11-05 ("go with your recommendation and complete training"). Stages, each
its own process (GPU stages under the lease), every report pinned into the next;
events in chain-events.jsonl:
  1 wide-continue-training (audit/wide_continue_training.py); with --resume-training the trainer
    resumes its newest checkpoint; an existing complete report is reused, pin logged;
  2 its predeclared adoption rule (report.adoption.adopted); not adopted stops the chain;
  3 adopted: the 200-case pilot cohort, scores and length-separated readout against w128-full's
    pilot, then the full cohort, scores and readout against w128-full's full run, all with the
    decoding rule w128-full was evaluated with (sampled_snap, the pinned snap pool). A completed
    readout is reused (pin logged); --pilot-version/--full-version name a rerun after a failure.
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

ARCH = 'w128-l2-e3'


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--chain', type=Path, required=True)
    p.add_argument('--tag', default='20261105'); p.add_argument('--resume-training', action='store_true')
    p.add_argument('--pilot-version', default='v1'); p.add_argument('--full-version', default='v1',
                   help='a failed evaluation stage reruns under a new version name, never into the failed directory')
    a = p.parse_args(); a.chain.mkdir(parents=True, exist_ok=True); log(a.chain, event='chain_start')
    need(not LEASE.exists(), 'CONTINUE_CHAIN_GPU_LEASE_HELD')
    run = ROOT/f'wide-continue-training-v1-{a.tag}'
    if (run/'report.json').exists():
        pin = file_sha(run/'report.json'); log(a.chain, stage='training', event='reused', sha256=pin)
    else:
        pin = stage(a.chain, 'training', [HERE/'wide_continue_training.py', '--cuda', '--output', run,
                                          *(['--resume'] if a.resume_training else [])], run/'report.json')
    report = json.loads((run/'report.json').read_bytes())
    need(report['complete'] and report['full_epoch'], 'CONTINUE_CHAIN_TRAINING_INCOMPLETE')
    adopted = report['adoption']['adopted']; log(a.chain, event='adoption', **report['adoption'])
    if adopted:
        for name, version in (('pilot', a.pilot_version), ('full', a.full_version)):
            rd = ROOT/f'length-separated-readout-continued-{name}-{version}-{a.tag}'
            if (rd/'report.json').exists():
                log(a.chain, stage=f'continued-{name}-{version}', event='reused', sha256=file_sha(rd/'report.json')); continue
            evaluate_run(a.chain, 'continued', a.tag, run, pin, 'sampled_snap', ARCH, [], name, version)
    log(a.chain, event='chain_complete', adopted=adopted)


if __name__ == '__main__':
    main()
