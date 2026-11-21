"""Publish completed NVMe placement bytes before the archive-only consumer.

Cost: one bounded copy and readback per manifest byte; no numerical work.
The inner report is immutable. Only the outer experiment address changes.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit.surface_device_queue import identity, need, sha, stamp, write

SOURCE = Path('/zfs/hot/mnlm/evidence/fsv/29/terminal-recovery-work-v2-20261028/full-replay')
PIN = 'dff19830be104899e596733995457174ee228417f1fee2ed979d611d13bc8ef8'
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
DEST = ROOT/'completed-recovery-publication-v1-20261028'


def member(root, name):
    path = (root/name).resolve()
    need(path.is_relative_to(root.resolve()) and path != root.resolve(), 'PUBLICATION_PATH')
    need(not Path(name).is_absolute(), 'PUBLICATION_PATH')
    return path


def report(path, pin):
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == pin, 'PUBLICATION_PIN')
    value = json.loads(raw)
    need(value.get('complete') is True, 'PUBLICATION_INCOMPLETE')
    return value


def run(output):
    need(output == DEST, 'PUBLICATION_DESTINATION')
    # The failed producer and all its ancestors must remain terminal.
    need(all(identity(pid) is None for pid in (412719, 412723, 420029, 422254, 422404, 422412)),
         'PUBLICATION_LIVE_OWNER')
    source_stamp = stamp(SOURCE/'report.json')
    outer = report(SOURCE/'report.json', PIN)
    need(outer['experiment']['path'] == str(SOURCE/'experiment'), 'PUBLICATION_INNER_PATH')
    inner = report(SOURCE/'experiment/report.json', outer['experiment']['pin'])
    need(inner['results_pin'] == outer['results_pin'], 'PUBLICATION_RESULTS')
    rows = [(name, pin, stamp(member(SOURCE, name))) for name, pin in sorted(outer['files'].items())]
    total = sum(member(SOURCE, name).stat().st_size for name, _, _ in rows)
    need(len(rows) == 51490 and total == 99528040414, 'PUBLICATION_CENSUS')
    need(shutil.disk_usage(output.parent).free > total + (1 << 30), 'PUBLICATION_DISK')
    output.mkdir(exist_ok=False)
    began = time.monotonic()
    write(output/'publication-start.json', dict(source=str(SOURCE), source_pin=PIN,
        files=len(rows), bytes=total, pid=os.getpid(), starttime=identity(os.getpid()),
        driver_pin=sha(__file__), number_status='measured'))
    done = 0
    with (output/'publication-progress.jsonl').open('x') as progress:
        for index, (name, pin, before) in enumerate(rows, 1):
            src, dst = member(SOURCE, name), member(output, name)
            need(stamp(src) == before, 'PUBLICATION_SOURCE_CHANGED')
            dst.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with src.open('rb') as reader, dst.open('xb') as writer:
                while block := reader.read(1 << 20):
                    digest.update(block); writer.write(block); done += len(block)
                writer.flush(); os.fsync(writer.fileno())
            need(digest.hexdigest() == pin == sha(dst), 'PUBLICATION_COPY_PIN')
            need(stamp(src) == before, 'PUBLICATION_SOURCE_CHANGED')
            if index % 128 == 0 or index == len(rows):
                progress.write(json.dumps(dict(files=index, bytes=done, seconds=time.monotonic()-began))+'\n')
                progress.flush(); os.fsync(progress.fileno())
    need(stamp(SOURCE/'report.json') == source_stamp and sha(SOURCE/'report.json') == PIN,
         'PUBLICATION_MANIFEST_CHANGED')
    need(all(stamp(member(SOURCE, n)) == s for n, _, s in rows), 'PUBLICATION_SOURCE_CHANGED')
    derived = dict(outer, experiment=dict(outer['experiment'], path=str(output/'experiment')))
    write(output/'report.json', derived)
    need(report(output/'experiment/report.json', outer['experiment']['pin']) == inner,
         'PUBLICATION_INNER_CHANGED')
    write(output/'publication-receipt.json', dict(complete=True, source=str(SOURCE), source_pin=PIN,
        result=dict(path=str(output), pin=sha(output/'report.json')), inner_pin=outer['experiment']['pin'],
        changed_fields=['experiment.path'], files=len(rows), bytes=done,
        seconds=time.monotonic()-began, acceptance='author-checked'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True); a = p.parse_args()
    try: run(a.output)
    except BaseException as e:
        if a.output.exists(): write(a.output/'publication-failure.json', dict(error=repr(e)))
        raise
