"""Exact typed readings and causal query boundaries for a frozen evaluation cohort.

Native windows remain separate within each instrument. Addresses schedule reads;
they are not model features. A pack carries no target labels or training authority.
"""
import json
from pathlib import Path

import numpy as np

from text.constellation_corpus import file_sha, need
from text.constellation_input import stamp


def validate_plan(contexts, queries):
    documents = {c['document']: c for c in contexts}
    rows = {q['key']: q for q in queries}
    need(len(documents) == len(contexts) and len(rows) == len(queries), 'PREFIX_PACK_DUPLICATE')
    selected = {d: [] for d in documents}
    for c in contexts:
        need(type(c['document']) is int and type(c['start']) is int and type(c['stop']) is int
             and c['start'] < c['stop'] < c['document_stop']
             and len(c['uids']) == c['stop']-c['start']
             and all(type(u) is int and u >= 0 for u in c['uids']), 'PREFIX_PACK_CONTEXT')
    for q in queries:
        need(q['document'] in documents, 'PREFIX_PACK_QUERY_DOCUMENT')
        c = documents[q['document']]
        need(type(q['target_occurrence']) is int and q['key'] == str(q['target_occurrence'])
             and c['start'] < q['target_occurrence'] <= c['stop']
             and q['context'] == [c['start'], q['target_occurrence']]
             and q['forecast_offset'] == q['target_occurrence']-c['start']-1,
             'PREFIX_PACK_FUTURE_OR_BOUNDARY')
        selected[q['document']].append(q['target_occurrence'])
    for d, c in documents.items():
        need(sorted(selected[d]) == c['selected_targets'] and max(selected[d]) == c['stop'],
             'PREFIX_PACK_QUERY_COVERAGE')
    return documents, rows


class WindowPrefixPack:
    def __init__(self, root, pin):
        self.root = Path(root); self.closed = False; self.arrays = {}; self.stamps = {}
        path = self.root/'report.json'
        need(file_sha(path) == pin, 'PREFIX_PACK_REPORT_PIN')
        self.report = r = json.loads(path.read_bytes()); self.pin = pin
        need(r['schema'] == 'supplemental-native-prefix-pack-v1' and r['complete']
             and r['training_authority'] is False and r['target_labels_in_inputs'] is False,
             'PREFIX_PACK_SCOPE')
        self.stamps[path] = stamp(path)
        need(json.loads((self.root/'COMMITTED').read_bytes()) == {'report_sha256': pin},
             'PREFIX_PACK_COMMIT')
        self.stamps[self.root/'COMMITTED'] = stamp(self.root/'COMMITTED')
        try:
            for name, ref in r['files'].items():
                part = Path(name)
                need(not part.is_absolute() and '..' not in part.parts, 'PREFIX_PACK_PATH')
                p = self.root/part; before = stamp(p)
                need(before[2] == ref['bytes'] and file_sha(p) == ref['sha256'] and stamp(p) == before,
                     'PREFIX_PACK_FILE')
                self.stamps[p] = before
            cohort_path = self.root/'source/population-report.json'
            need(file_sha(cohort_path) == r['population_pin'], 'PREFIX_PACK_COHORT_PIN')
            cohort = json.loads(cohort_path.read_bytes())
            self.roster = tuple(r['roster'])
            need(len(self.roster) == len(set(self.roster)) > 0 and list(self.roster) == cohort['roster'],
                 'PREFIX_PACK_ROSTER')
            need((r['queries'], r['documents'], r['case_components'], r['prefix_atoms']) ==
                 (cohort['rows'], cohort['documents'], cohort['case_components'], cohort['prefix_atoms']),
                 'PREFIX_PACK_COHORT_COUNTS')
            self.uids = self._array('uids.npy')
            need(self.uids.dtype == np.int64 and self.uids.shape == (r['unique_inputs'],)
                 and len(self.uids) > 0 and bool((np.diff(self.uids) > 0).all()), 'PREFIX_PACK_UIDS')
            self.positions = {int(u): i for i, u in enumerate(self.uids)}
            self.values = {}; self.offsets = {}
            for name in self.roster:
                values = self._array(name+'/values.npy'); offsets = self._array(name+'/offsets.npy')
                need(values.dtype == np.float32 and values.shape == (r['windows'][name], r['dimensions'][name])
                     and offsets.dtype == np.int64 and offsets.shape == (len(self.uids)+1,)
                     and int(offsets[0]) == 0 and int(offsets[-1]) == len(values)
                     and bool((np.diff(offsets) > 0).all()), 'PREFIX_PACK_NATIVE_LAYOUT')
                self.values[name], self.offsets[name] = values, offsets
            plan = json.loads((self.root/'plan.json').read_bytes())
            self.documents, self.queries = validate_plan(plan['contexts'], plan['queries'])
            need(len(self.documents) == r['documents'] and len(self.queries) == r['queries']
                 and sum(len(c['uids']) for c in self.documents.values()) == r['prefix_atoms']
                 and {u for c in self.documents.values() for u in c['uids']} == set(self.positions),
                 'PREFIX_PACK_POPULATION')
            self.fresh()
        except BaseException:
            self._close()
            raise

    def _array(self, name):
        need(name in self.report['files'], 'PREFIX_PACK_MISSING_ARRAY')
        value = np.load(self.root/name, mmap_mode='r', allow_pickle=False)
        self.arrays[name] = value
        return value

    def fresh(self):
        need(not self.closed, 'PREFIX_PACK_CLOSED')
        need(all(stamp(p) == s for p, s in self.stamps.items()), 'PREFIX_PACK_CHANGED')

    def prefix(self, key):
        self.fresh(); need(key in self.queries, 'PREFIX_PACK_UNKNOWN_QUERY')
        q = self.queries[key]; c = self.documents[q['document']]
        return tuple(c['uids'][:q['target_occurrence']-c['start']])

    def steps(self, document):
        """Advance once per observed atom; emit each query before its target enters history."""
        self.fresh(); need(document in self.documents, 'PREFIX_PACK_UNKNOWN_DOCUMENT')
        c = self.documents[document]; start = 0
        selected = sorted((q for q in self.queries.values() if q['document'] == document),
                          key=lambda q: q['target_occurrence'])
        for q in selected:
            stop = q['target_occurrence']-c['start']
            yield dict(key=q['key'], start=start, stop=stop, uids=tuple(c['uids'][start:stop]))
            start = stop
        self.fresh()

    def frames(self, uids):
        self.fresh()
        need(isinstance(uids, (list, tuple)) and 0 < len(uids) <= 128
             and all(type(u) is int and u in self.positions for u in uids), 'PREFIX_PACK_UID_SCOPE')
        selected = [self.positions[u] for u in uids]
        size = sum(int(self.offsets[n][i+1]-self.offsets[n][i])*self.values[n].shape[1]*4
                   for i in selected for n in self.roster)
        need(size <= 16 << 20, 'PREFIX_PACK_MEMORY_TILE')
        result = []
        for i in selected:
            frame = {}
            for n in self.roster:
                lo, hi = map(int, self.offsets[n][i:i+2])
                value = np.array(self.values[n][lo:hi], copy=True)
                need(bool(np.isfinite(value).all()), 'PREFIX_PACK_NONFINITE')
                frame[n] = value
            result.append(frame)
        self.fresh()
        return tuple(result)

    def _close(self):
        for value in self.arrays.values(): value._mmap.close()
        self.arrays.clear(); self.closed = True

    def close(self):
        if self.closed: return
        try: self.fresh()
        finally: self._close()
