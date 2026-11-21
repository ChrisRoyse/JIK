"""Persist the snapped-decoding-v1 TRAIN snap pool as one pinned artifact (#29).

The full-evaluation worker is public-only: it must not open the training corpus. This CPU
step writes the exact pool snapped-decoding-v1 used (its 2,000 TRAIN documents, answer atoms
with one window per sense, census checked against that report) as pool.pt with per-sense
vectors, code tuples and the census, so the worker reads one pinned file. TRAIN data only.
"""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from audit.legal_complete_answer_consumer import prepare
from audit.snapped_decoding import Pool
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
SNAPPED = (ROOT/'snapped-decoding-v1-20261104', '27c7bf4a14f88fb816923e3a4b92d882b23aa345848ca9fe43a2f0e57e4405b8')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    a = p.parse_args(); need(not a.output.exists(), 'WIDE_POOL_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(SNAPPED[0]/'report.json') == SNAPPED[1], 'WIDE_POOL_SNAPPED_PIN')
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes())
    corpus, *_ = prepare(ROOT)
    item, _, _ = corpus.example(snapped['pool_documents'][0], fitting=False); roster = tuple(item['answers'][0])
    pool = Pool(corpus, snapped['pool_documents'], roster, 'cpu')
    need(pool.census == snapped['pool'], 'WIDE_POOL_CENSUS')
    path = a.output/'pool.pt'
    with path.open('xb') as f:
        torch.save(dict(x={n: pool.x[n].contiguous() for n in roster}, codes=pool.codes.contiguous(), census=pool.census), f)
        f.flush(); os.fsync(f.fileno())
    back = torch.load(path, map_location='cpu', weights_only=True)
    need(all(torch.equal(back['x'][n], pool.x[n]) for n in roster) and torch.equal(back['codes'], pool.codes), 'WIDE_POOL_READBACK')
    report = dict(schema='wide-snap-pool-v1', snapped=SNAPPED[1], pool_documents=snapped['pool_documents'], roster=list(roster),
                  census=pool.census, pool=dict(path=str(path), sha256=file_sha(path)), code=file_sha(Path(__file__)),
                  train_only=True, complete=True, acceptance='author-checked')
    print(json.dumps(dict(pool=report['pool'], census=pool.census)), flush=True)
    need(not torch.cuda.is_initialized(), 'WIDE_POOL_CUDA_USED'); write_committed(a.output/'report.json', report)


if __name__ == '__main__':
    main()
