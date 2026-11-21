"""Saved-prefix UTF-8 selection assay on a previously cold-replayed real trajectory."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import time

os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.path[:0] = [str(Path(__file__).resolve().parents[1]),
               str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from claims.process_conditions import write_committed as write
from model.free_answer_surface import rows
from model.utf8_surface_selection import Utf8Selection
from text.constellation_corpus import canonical, digest, file_sha, need


def source(path, pin):
    need(file_sha(path) == pin, 'UTF8_SOURCE_PIN')
    r = json.loads(path.read_bytes())
    need(r['complete'] and r['all_free_logits_exact'] and r['all_bytes_exact']
         and r['all_terminals_recounted'], 'UTF8_SOURCE_READBACK')
    root = Path(r['source']['path'])
    need(file_sha(root/'report.json') == r['source']['pin'], 'UTF8_TRAJECTORY_PIN')
    return root, r


def run(a):
    began = tick = time.perf_counter()
    torch.set_num_threads(1)
    a.output.mkdir(exist_ok=False)
    root, r = source(a.source, a.pin)
    source_seconds = time.perf_counter()-tick
    select = Utf8Selection('cpu')
    counts = dict(decisions=0, unchanged=0, changes=0, censored_decisions=0,
                  completed_atoms=0, attempted_atoms=0)
    changes = []
    tick = time.perf_counter()
    with (a.output/'decisions.jsonl').open('xb') as out:
        for arm in ('parent', 'corrected'):
            active = False
            for row, logits in rows(root/arm, r['results'][arm]['report']):
                if row['kind'] == 'atom_start':
                    select.reset(); active = True; counts['attempted_atoms'] += 1
                if logits is None:
                    continue
                counts['decisions'] += 1
                need(int(logits.argmax()) == row['token'], 'UTF8_RAW_CHOICE')
                if not active:
                    counts['censored_decisions'] += 1
                    continue
                before = logits.clone()
                choice = select.select(logits)
                need(torch.equal(logits, before), 'UTF8_RAW_MUTATED')
                record = dict(arm=arm, ordinal=row['ordinal'], atom=row['atom'],
                              position=row['position'], logits=row['logits'], choice=choice)
                out.write(canonical(record)+b'\n')
                if choice['changed']:
                    changes.append(record); counts['changes'] += 1; active = False
                else:
                    counts['unchanged'] += 1
                    counts['completed_atoms'] += choice['status'] == 'atom_eos'
        out.flush(); os.fsync(out.fileno())
    selection_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    need(file_sha(a.source) == a.pin and file_sha(root/'report.json') == r['source']['pin'],
         'UTF8_SOURCE_CHANGED')
    result = dict(complete=True, acceptance='author-checked', source=str(a.source), source_pin=a.pin,
                  trajectory=r['source'], counts=counts, changes=changes,
                  decisions_pin=file_sha(a.output/'decisions.jsonl'),
                  code={p:file_sha(Path(__file__).parents[1]/p) for p in
                        ('model/utf8_surface_selection.py', 'audit/utf8_surface_selection.py')},
                  scope='saved_prefix_until_first_changed_choice_per_atom',
                  post_change_rollout_tested=False, semantic_validity_established=False,
                  served=False, gpu_used=False, optimizer_updates=0,
                  phases=dict(source=source_seconds, selection=selection_seconds,
                              seal=time.perf_counter()-tick),
                  seconds=time.perf_counter()-began,
                  peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024)
    pin = write(a.output/'report.json', result)
    print(json.dumps(dict(pin=pin, counts=counts, seconds=result['seconds'])), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--pin', required=True)
    p.add_argument('--output', type=Path, required=True)
    run(p.parse_args())
