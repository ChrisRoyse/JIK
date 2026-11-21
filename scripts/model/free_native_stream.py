"""Device-neutral, bounded readers/writers for native complete-answer measurements."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3

import numpy as np
from model import free_answer_catalog as catalog
from text.answer_native_plan import authority
from text.constellation_corpus import canonical, digest, file_sha, need
from text.constellation_input import stamp
from text.legal_native_store import durable_directory

SCHEMA = 'free-answer-native-stream-v1'
NEW = ('model/free_native_stream.py', 'text/free_native_stream_measure.py',
       'audit/free_native_stream_readback.py')


def code():
    return {n: file_sha(catalog.BASE / n) for n in NEW}


def files(root, refs, stamps):
    for name, ref in refs.items():
        path = catalog.child(root, name)
        before = stamp(path)
        need(path.stat().st_size == ref['bytes'] and file_sha(path) == ref['sha256'],
             'FREE_NATIVE_STREAM_FILE')
        need(stamp(path) == before, 'FREE_NATIVE_STREAM_DURING_READ')
        stamps[path] = before


@contextmanager
def sql(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        db.execute('PRAGMA cache_size=-8192'); db.execute('PRAGMA mmap_size=0')
        db.execute('PRAGMA temp_store=FILE')
        yield db
    finally:
        db.close()


class NativeWork:
    """Authenticate once; never import the CPU-only planner into a CUDA process."""
    def __init__(self, root, pin, cold_root, cold_pin):
        self.root = Path(root); self.pin = pin; self.stamps = {}
        self.report = r = self.read(self.root / 'report.json', pin)
        cold = self.read(Path(cold_root) / 'report.json', cold_pin)
        need(r['schema'] == 'free-catalog-native-work-v1' and r['complete'] is True
             and cold['complete'] is True and cold['input'] == dict(path=str(root), pin=pin)
             and all(cold[n] is True for n in ('all_cache_decisions_exact', 'exact_cached_bytes',
                 'all_batch_members_and_windows_exact', 'all_source_denominators_retained', 'positive_probe_checked')),
             'FREE_NATIVE_STREAM_WORK_COLD')
        for key in ('inputs', 'reused', 'missing', 'instruments', 'source_counts', 'source_scope', 'full_query'):
            need(cold[key] == r[key], 'FREE_NATIVE_STREAM_WORK_COUNTS')
        need(r['inputs'] == r['reused'] + r['missing'] and r['native_measurement_pending'] is True
             and r['serving'] is False and r['capability_demonstrated'] is False,
             'FREE_NATIVE_STREAM_WORK_SCOPE')
        for n, h in r['code'].items():
            self.check_code(n, h)
        need(cold['code'] == r['code'], 'FREE_NATIVE_STREAM_WORK_CODE')
        files(self.root, r['files'], self.stamps)
        self.catalog = Path(r['catalog']['path'])
        parent = self.read(self.catalog / 'report.json', r['catalog']['pin'])
        cr = r['catalog_readback']; previous = self.read(Path(cr['path']) / 'report.json', cr['pin'])
        need(parent['complete'] is True and previous['complete'] is True
             and previous['input'] == r['catalog'] and parent['counts'] == r['source_counts']
             and parent['native_bank'] == r['native_bank'] and parent['scope'] == r['source_scope']
             and parent['full_query'] == r['full_query'], 'FREE_NATIVE_STREAM_CATALOG')
        for n, h in previous['code'].items():
            self.check_code(n, h)
        files(self.catalog, parent['files'], self.stamps)
        self.bank, self.specs, self.contracts = authority(r['native_bank'])
        self.stamps[self.bank.root / 'configuration.json'] = self.bank.config_stamp
        identity = json.loads((self.catalog / 'contracts.json').read_bytes())
        need(identity['contracts'] == self.contracts and r['cache_source'] == self.bank.config['source']
             and set(r['instruments']) == set(self.bank.config['roster']), 'FREE_NATIVE_STREAM_IDENTITY')
        for spec in self.specs:
            need(r['instruments'][spec.name]['lens_id'] == self.bank.config['instruments'][spec.name]['lens_id']
                 and r['instruments'][spec.name]['dims'] == spec.dims, 'FREE_NATIVE_STREAM_WORK_INSTRUMENT')
        self.cold = dict(path=str(cold_root), pin=cold_pin)
        self.fresh()

    def read(self, path, pin):
        before = stamp(path); result = catalog.read(path, pin)
        need(stamp(path) == before, 'FREE_NATIVE_STREAM_DURING_READ')
        self.stamps[Path(path)] = before
        return result

    def check_code(self, name, pin):
        path = catalog.child(catalog.BASE, name)
        before = stamp(path)
        need(file_sha(path) == pin and stamp(path) == before, 'FREE_NATIVE_STREAM_CODE')
        self.stamps[path] = before

    def fresh(self):
        need(all(stamp(p) == s for p, s in self.stamps.items()), 'FREE_NATIVE_STREAM_CHANGED')

    def groups(self, name):
        need(name in self.report['instruments'], 'FREE_NATIVE_STREAM_LENS')
        expected = self.report['instruments'][name]; policy = self.report['policy']
        count = windows = tokens = batches = reused = 0
        with sql(self.root / 'mapping.sqlite') as mapping, sql(self.catalog / 'inputs.sqlite') as inputs:
            for group in catalog.lines(self.root / 'work' / (name + '.jsonl')):
                self.fresh(); rows = group['inputs']
                need(group['batch'] == batches and group['instrument'] == name
                     and group['lens_id'] == expected['lens_id']
                     and 0 < len(rows) <= policy['max_inputs'], 'FREE_NATIVE_STREAM_GROUP')
                need(sum(v['windows'] for v in rows) * expected['dims'] * 4 <= policy['vector_bytes']
                     and (len(rows) == 1 or sum(v['bytes'] for v in rows) <= policy['text_bytes']),
                     'FREE_NATIVE_STREAM_MEMORY')
                result = []
                for item in rows:
                    found = mapping.execute('SELECT m.id,m.bytes,m.uid,t.windows,t.tokens FROM mapping m '
                        'JOIN tokens t USING(ordinal) WHERE m.ordinal=? AND t.instrument=?', (count, name)).fetchone()
                    need(item['ordinal'] == count and found == (item['id'], item['bytes'], item['uid'],
                         item['windows'], item['active_tokens']), 'FREE_NATIVE_STREAM_MEMBERSHIP')
                    raw = inputs.execute('SELECT raw FROM inputs WHERE id=?', (item['id'],)).fetchone()
                    need(raw is not None and digest(raw[0]) == item['id'] and len(raw[0]) == item['bytes']
                         and len(raw[0]) <= policy['individual_atom_bytes'], 'FREE_NATIVE_STREAM_INPUT_BYTES')
                    result.append(dict(item, text=raw[0].decode('utf-8')))
                    count += 1; windows += item['windows']; tokens += item['active_tokens']
                    reused += int(item['uid'] is not None)
                yield result
                batches += 1
            need((count, windows, tokens, batches, reused) == (expected['inputs'], expected['windows'],
                 expected['active_tokens'], expected['batches'], expected['reused']), 'FREE_NATIVE_STREAM_COVERAGE')
        self.fresh()


class Writer:
    """Only the current batch is resident. The manifest itself is streamed."""
    def __init__(self, root, name, lens_id, dims):
        self.root = Path(root); self.root.mkdir(exist_ok=False)
        self.name = name; self.lens_id = lens_id; self.dims = dims
        self.manifest = catalog.Lines(self.root / 'batches.jsonl')
        self.inputs = self.windows = self.tokens = self.batches = self.reused = 0

    def add(self, records, values, bounds, traces, reused):
        need(values.dtype == np.float32 and values.ndim == 2 and values.shape[1] == self.dims
             and bounds.dtype == np.int64 and len(bounds) == len(records) + 1
             and bounds[0] == 0 and bounds[-1] == len(values) and (np.diff(bounds) > 0).all()
             and len(traces) == len(records) == len(reused) and np.isfinite(values).all(),
             'FREE_NATIVE_STREAM_ARRAYS')
        dest = self.root / f'batch-{self.batches:08d}'; dest.mkdir()
        stream = catalog.Lines(dest / 'rows.jsonl'); count_tokens = 0
        try:
            for i, (record, trace, cached) in enumerate(zip(records, traces, reused, strict=True)):
                need(record['ordinal'] == self.inputs + i and digest(record['text'].encode()) == record['id']
                     and trace['surface_sha256'] == record['id']
                     and len(trace['windows']) == record['windows'] == int(bounds[i + 1] - bounds[i])
                     and sum(sum(w['attention_mask']) for w in trace['windows']) == record['active_tokens']
                     and type(cached) is bool and (not cached or record['uid'] is not None),
                     'FREE_NATIVE_STREAM_BINDING')
                stream.add(dict(ordinal=record['ordinal'], id=record['id'], uid=record['uid'],
                    windows=record['windows'], active_tokens=record['active_tokens'], reused=cached, trace=trace))
                count_tokens += record['active_tokens']
        finally:
            stream.close()
        np.save(dest / 'vectors.npy', values, allow_pickle=False)
        np.save(dest / 'bounds.npy', bounds, allow_pickle=False)
        refs = {}
        for name in ('rows.jsonl', 'vectors.npy', 'bounds.npy'):
            p = dest / name
            with p.open('rb') as f:
                os.fsync(f.fileno())
            refs[name] = dict(bytes=p.stat().st_size, sha256=file_sha(p))
        durable_directory(dest)
        self.manifest.add(dict(batch=self.batches, path=dest.name, instrument=self.name, lens_id=self.lens_id,
            start=self.inputs, inputs=len(records), windows=len(values), active_tokens=count_tokens,
            reused=sum(reused), files=refs))
        self.inputs += len(records); self.windows += len(values); self.tokens += count_tokens
        self.reused += sum(reused); self.batches += 1

    def close(self):
        self.manifest.close(); durable_directory(self.root)

    def summary(self):
        self.close(); p = self.root / 'batches.jsonl'
        return dict(inputs=self.inputs, windows=self.windows, active_tokens=self.tokens, reused=self.reused,
            batches=self.batches, dims=self.dims, lens_id=self.lens_id,
            manifest=dict(bytes=p.stat().st_size, sha256=file_sha(p)))


def persisted_rows(root, name, summary):
    """Read one authenticated batch at a time; views are valid until next yield."""
    root = Path(root); snapshots = {}; files(root, {'batches.jsonl': summary['manifest']}, snapshots)
    inputs = windows = tokens = batches = reused = 0
    for group in catalog.lines(root / 'batches.jsonl'):
        need(group['batch'] == batches and group['start'] == inputs and group['instrument'] == name
             and group['lens_id'] == summary['lens_id'], 'FREE_NATIVE_STREAM_SAVED_ORDER')
        need(set(group['files']) == {'vectors.npy', 'bounds.npy', 'rows.jsonl'}, 'FREE_NATIVE_STREAM_SAVED_FILES')
        dest = catalog.child(root, group['path']); current = {}; files(dest, group['files'], current)
        v = np.load(dest / 'vectors.npy', mmap_mode='r', allow_pickle=False)
        b = np.load(dest / 'bounds.npy', mmap_mode='r', allow_pickle=False)
        n = t = r = 0
        try:
            need(v.dtype == np.float32 and v.shape == (group['windows'], summary['dims'])
                 and b.dtype == np.int64 and b.shape == (group['inputs'] + 1,)
                 and b[0] == 0 and b[-1] == len(v) and (np.diff(b) > 0).all(), 'FREE_NATIVE_STREAM_SAVED_ARRAYS')
            for row in catalog.lines(dest / 'rows.jsonl'):
                need(n < group['inputs'] and row['ordinal'] == inputs + n and row['windows'] == b[n + 1] - b[n]
                     and row['trace']['surface_sha256'] == row['id'] and len(row['trace']['windows']) == row['windows']
                     and row['active_tokens'] == sum(sum(w['attention_mask']) for w in row['trace']['windows'])
                     and type(row['reused']) is bool, 'FREE_NATIVE_STREAM_SAVED_BINDING')
                block = v[int(b[n]):int(b[n + 1])]
                need(np.isfinite(block).all(), 'FREE_NATIVE_STREAM_NONFINITE')
                yield row, block
                n += 1; t += row['active_tokens']; r += int(row['reused'])
            need((n, t, r) == (group['inputs'], group['active_tokens'], group['reused']), 'FREE_NATIVE_STREAM_SAVED_TOTALS')
            need(all(stamp(p) == s for p, s in current.items()), 'FREE_NATIVE_STREAM_CHANGED')
        finally:
            b._mmap.close(); v._mmap.close()
        inputs += n; windows += group['windows']; tokens += t; reused += r; batches += 1
    need((inputs, windows, tokens, reused, batches) == tuple(summary[k] for k in
         ('inputs', 'windows', 'active_tokens', 'reused', 'batches')), 'FREE_NATIVE_STREAM_SAVED_COVERAGE')
    need(all(stamp(p) == s for p, s in snapshots.items()), 'FREE_NATIVE_STREAM_CHANGED')
