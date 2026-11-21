"""Run the predeclared post-training stages of #29 in order, failing closed at the first error.

1 wait for wide-full-training-v1/report.json while its process holds the GPU lease (a dead
  trainer without a report stops the chain: resume it with --resume, then rerun this);
2 wide-decoding-check-v1 (200 DEVELOPMENT documents), whose predeclared criterion picks the
  decoding rule;
3 the 200-case pilot: wide-answer-cohort --sample 200, then wide-answer-scores on it;
4 the full cohort over every case, then its scores;
5 placement-ceiling-v1 on the trained model (what placement adds beyond the region).
Each stage is its own process with its own GPU lease (scoring is CPU only); every report is
pinned by sha256 into the next stage. Events go to chain-events.jsonl in the chain directory.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
from lenscommon import LEASE
from text.constellation_corpus import file_sha, need

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
TRAIN = ROOT/'wide-full-training-v1-20261104'
POOL = ROOT/'wide-snap-pool-v1-20261104'
PY = [sys.executable, '-I']
HERE = Path(__file__).resolve().parent


def log(chain, **row):
    row = dict(time=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), **row)
    with (chain/'chain-events.jsonl').open('a') as f: f.write(json.dumps(row)+'\n')
    print(json.dumps(row), flush=True)


def alive(pid):
    try: os.kill(pid, 0); return True
    except ProcessLookupError: return False


def stage(chain, name, args, report):
    log(chain, stage=name, event='start', args=[str(x) for x in args])
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    with (chain/f'{name}.log').open('a') as out:
        rc = subprocess.run(PY+[str(x) for x in args], stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env).returncode
    if rc != 0 or not report.exists():
        log(chain, stage=name, event='failed', returncode=rc); raise SystemExit(f'CHAIN_STAGE_FAILED:{name}:{rc}')
    pin = file_sha(report); log(chain, stage=name, event='complete', report=str(report), sha256=pin); return pin


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--chain', type=Path, required=True)
    a = p.parse_args(); a.chain.mkdir(parents=True, exist_ok=True); log(a.chain, event='chain_start')
    while not (TRAIN/'report.json').exists():
        lease = json.loads(LEASE.read_text()) if LEASE.exists() else None
        need(lease is not None and lease.get('job') == 'wide-full-training' and alive(int(lease['pid'])), 'CHAIN_TRAINING_DIED')
        time.sleep(300)
    while LEASE.exists() and alive(int(json.loads(LEASE.read_text())['pid'])): time.sleep(30)  # trainer releasing
    full = file_sha(TRAIN/'report.json'); log(a.chain, stage='training', event='complete', sha256=full)
    dec = ROOT/'wide-decoding-check-v1-20261104'
    stage(a.chain, 'decoding', [HERE/'wide_decoding_check.py', '--cuda', '--output', dec, '--full', TRAIN, '--full-pin', full],
          dec/'report.json')
    rule = json.loads((dec/'report.json').read_bytes())['recommended']; log(a.chain, event='decoding_rule', rule=rule)
    extra = []
    if rule == 'sampled_snap':
        need((POOL/'report.json').exists(), 'CHAIN_POOL_MISSING'); extra = ['--pool', POOL, '--pool-pin', file_sha(POOL/'report.json')]
    for name, sample in (('pilot', ['--sample', '200']), ('full', [])):
        coh = ROOT/f'wide-answer-cohort-{name}-v1-20261104'; sc = ROOT/f'wide-answer-scores-{name}-v1-20261104'
        cpin = stage(a.chain, f'cohort-{name}', [HERE/'wide_answer_cohort.py', '--cuda', '--output', coh, '--full', TRAIN,
                                                  '--full-pin', full, '--decoding', rule, *extra, *sample], coh/'report.json')
        stage(a.chain, f'scores-{name}', [HERE/'wide_answer_scores.py', '--cohort', coh, '--cohort-pin', cpin, '--output', sc],
              sc/'report.json')
    ceil = ROOT/'placement-ceiling-v1-20261104'
    stage(a.chain, 'placement-ceiling', [HERE/'placement_ceiling.py', '--cuda', '--output', ceil, '--full', TRAIN, '--full-pin', full,
                                         '--pool', POOL, '--pool-pin', file_sha(POOL/'report.json')], ceil/'report.json')
    log(a.chain, event='chain_complete')


if __name__ == '__main__':
    main()
