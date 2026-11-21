"""Independent native shard recount and byte-exact comparison to full cold replay."""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1] / 'lens')]
import numpy as np
from claims.process_conditions import write_committed as write
from model import free_answer_catalog as catalog
from model import free_native_stream as stream
from text.constellation_corpus import digest, file_sha, need


def recount(root, name, summary, expected_rows, reference_rows, *, require_recomputed=True):
    """Use the persisted .npy and raw JSONL directly, independently of Writer."""
    count = windows = tokens = batches = reused = 0
    manifest = root / 'batches.jsonl'
    need(file_sha(manifest) == summary['manifest']['sha256']
         and manifest.stat().st_size == summary['manifest']['bytes'], 'FREE_NATIVE_COLD_MANIFEST')
    for entry in catalog.lines(manifest):
        need(entry['batch'] == batches and entry['start'] == count and entry['instrument'] == name
             and entry['lens_id'] == summary['lens_id'], 'FREE_NATIVE_COLD_ORDER')
        path = catalog.child(root, entry['path'])
        need(set(entry['files']) == {'vectors.npy', 'bounds.npy', 'rows.jsonl'}, 'FREE_NATIVE_COLD_FILES')
        for n, ref in entry['files'].items():
            need(file_sha(path / n) == ref['sha256'] and (path / n).stat().st_size == ref['bytes'], 'FREE_NATIVE_COLD_FILE')
        v = np.load(path / 'vectors.npy', mmap_mode='r', allow_pickle=False)
        offsets = np.load(path / 'bounds.npy', mmap_mode='r', allow_pickle=False)
        n = total_tokens = hits = 0
        try:
            need(v.dtype == np.float32 and v.shape == (entry['windows'], summary['dims'])
                 and offsets.dtype == np.int64 and offsets.shape == (entry['inputs'] + 1,)
                 and offsets[0] == 0 and offsets[-1] == len(v), 'FREE_NATIVE_COLD_ARRAYS')
            for record in catalog.lines(path / 'rows.jsonl'):
                expected = next(expected_rows, None); other = next(reference_rows, None)
                need(expected is not None and other is not None and n < entry['inputs'], 'FREE_NATIVE_COLD_EXTRA')
                need(record['ordinal'] == count + n == expected['ordinal'] and record['id'] == expected['id']
                     and record['uid'] == expected['uid'] and record['windows'] == expected['windows']
                     and record['active_tokens'] == expected['active_tokens']
                     and record['trace']['surface_sha256'] == digest(expected['text'].encode()), 'FREE_NATIVE_COLD_INPUT')
                a, b = int(offsets[n]), int(offsets[n + 1]); block = v[a:b]; row, saved = other
                need(b > a and b - a == record['windows'] == len(record['trace']['windows'])
                     and record['active_tokens'] == sum(sum(w['attention_mask']) for w in record['trace']['windows'])
                     and np.isfinite(block).all(), 'FREE_NATIVE_COLD_WINDOWS')
                need(all(record[k] == row[k] for k in ('ordinal', 'id', 'uid', 'windows', 'active_tokens', 'trace'))
                     and saved.dtype == block.dtype and saved.shape == block.shape
                     and saved.tobytes() == block.tobytes(), 'FREE_NATIVE_COLD_RECOMPUTATION')
                need(type(record['reused']) is bool and record['reused'] == (expected['uid'] is not None)
                     and row['reused'] == (False if require_recomputed else record['reused']), 'FREE_NATIVE_COLD_REUSE')
                n += 1; total_tokens += record['active_tokens']; hits += int(record['reused'])
            need((n, total_tokens, hits) == (entry['inputs'], entry['active_tokens'], entry['reused']), 'FREE_NATIVE_COLD_BATCH')
        finally:
            offsets._mmap.close(); v._mmap.close()
        count += n; windows += entry['windows']; tokens += total_tokens; reused += hits; batches += 1
    need(next(expected_rows, None) is None and next(reference_rows, None) is None, 'FREE_NATIVE_COLD_MISSING')
    need((count, windows, tokens, reused, batches) == tuple(summary[k] for k in
         ('inputs', 'windows', 'active_tokens', 'reused', 'batches')), 'FREE_NATIVE_COLD_TOTALS')
    return dict(inputs=count, windows=windows, active_tokens=tokens, reused=reused, batches=batches)


def run(a):
    a.output.mkdir(exist_ok=False); began = time.perf_counter(); pins = stream.code()
    parent = catalog.read(a.input / 'report.json', a.pin); cold = catalog.read(a.cold / 'report.json', a.cold_pin)
    need(parent['schema'] == cold['schema'] == stream.SCHEMA and parent['complete'] and cold['complete']
         and parent['code'] == cold['code'] == pins and not parent['errors'] and not cold['errors']
         and parent['cold_reference'] is None and cold['cold_reference'] == dict(path=str(a.input), pin=a.pin)
         and parent['work'] == cold['work'] and parent['work_readback'] == cold['work_readback']
         and parent['gpu_used'] is True and cold['gpu_used'] is True, 'FREE_NATIVE_COLD_SCOPE')
    wr = parent['work']; cr = parent['work_readback']; work = stream.NativeWork(wr['path'], wr['pin'], cr['path'], cr['pin'])
    results = {}
    for source in (parent, cold):
        need(source['source_counts'] == work.report['source_counts'] and source['source_scope'] == work.report['source_scope']
             and source['full_query'] == work.report['full_query'] and set(source['instruments']) == set(work.contracts)
             and source['serving'] is False and source['capability_demonstrated'] is False
             and source['scientific_admission'] is False, 'FREE_NATIVE_COLD_DENOMINATORS')
    for name, expected in work.report['instruments'].items():
        old = parent['instruments'][name]; new = cold['instruments'][name]
        need(old['contract'] == new['contract'] == work.contracts[name] and old['all_recomputed'] is False
             and new['all_recomputed'] is True and old['encoder_loads'] == new['encoder_loads'] == 1
             and old['cohort_controls'] >= 4 and new['cohort_controls'] >= 4
             and all(old[k] == new[k] == expected[k] for k in ('inputs', 'windows', 'active_tokens', 'dims', 'lens_id')),
             'FREE_NATIVE_COLD_INSTRUMENT')
        expected_rows = (row for group in work.groups(name) for row in group)
        reference_rows = stream.persisted_rows(a.cold / name, name, new)
        try:
            results[name] = recount(a.input / name, name, old, expected_rows, reference_rows)
        finally:
            expected_rows.close(); reference_rows.close()
    work.fresh(); need(pins == stream.code(), 'FREE_NATIVE_COLD_CHANGED')
    result = dict(complete=True, input=dict(path=str(a.input), pin=a.pin), cold=dict(path=str(a.cold), pin=a.cold_pin),
        work=wr, code=pins, results=results, source_counts=work.report['source_counts'],
        all_native_windows_exact=True, all_cold_vector_bytes_exact=True, all_traces_exact=True,
        all_input_membership_exact=True, all_source_denominators_retained=True,
        serving=False, scientific_admission=False, capability_demonstrated=False, outcome_checks_pending=True,
        acceptance='author-checked', seconds=time.perf_counter() - began)
    print(json.dumps(dict(complete=True, pin=write(a.output / 'report.json', result))), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for n in ('input', 'cold', 'output'):
        p.add_argument('--' + n, type=Path, required=True)
    p.add_argument('--pin', required=True); p.add_argument('--cold-pin', required=True); a = p.parse_args()
    try:
        run(a)
    except BaseException as exc:
        if a.output.exists():
            write(a.output / 'failure.json', dict(error=repr(exc)))
        raise
