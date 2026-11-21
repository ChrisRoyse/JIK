"""Checkable cohort for the #30 head-to-head: exact source sentences, the MNLM pool's text, citations (#30 week 3).

Written 2026-11-09, before any model is scored on these checks. CPU only; reads text, never a model.
The cohort is the planned cohort's 23,513 cases (every development and query document, prefix
min(2, n-1) atoms, the continuation is the reference). A sentence is an atom of the pinned lossless
legal corpus; its identity is its unique-text uid in legal-input-reuse-v1 (uid == sha256 of the exact
UTF-8 text, so equal uid <=> byte-identical text). An emitted sentence is checkably right for a case
iff its exact text is one of that case's reference sentences: a byte comparison, not a lens similarity.

Persisted (all pinned in report.json):
  cases.npz         per case: ordinal, document, side, component, collection, fold, observed, prefix and
                    reference uids (CSR offsets). fold = first byte of sha256(component) & 1 (2-fold
                    cross-fitting by legal component, so related documents never straddle folds).
  pool-uids.npy     the MNLM snap pool's atom i -> uid, rebuilt from the pool's 2,000 TRAIN documents
                    (answer atoms with one window per sense, in order). Gates: count equals the pool
                    census, and every pool atom's frozen region code equals the code cache's code for its uid.
  train-attested.npy  per uid: the exact text occurs in at least one TRAIN document.
  citations-train.txt sorted, de-duplicated canonical citations found in TRAIN text (CITATION below).
Reported data properties (no model): reference sentences attested in TRAIN and in the pool (ceilings),
citation density, the most frequent TRAIN sentence (the trivial arm of the head-to-head).
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import pyarrow.parquet as pq
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'checkable-cohort-v1'
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
COHORT = (ROOT/'planned-answer-cohort-full-v1-20261107', '68db2eb417b4e4e92b822237b6bdcd55242bd49d8539cbb76d22e4b1100d9c20')
POOL = ROOT/'wide-snap-pool-v1-20261104'
REUSE = ROOT/'legal-input-reuse-v1-20261022'
REPORTER = (r'(?:U\.\s?S\.|S\.\s?Ct\.|L\.\s?Ed\.(?:\s?2d)?|F\.\s?Supp\.(?:\s?(?:2d|3d))?|F\.(?:\s?(?:2d|3d|4th))?'
            r'|Ohio\s?St\.(?:\s?(?:2d|3d))?|Ohio\s?App\.(?:\s?(?:2d|3d))?|Ohio\s?Misc\.(?:\s?2d)?|Ohio\s?Op\.(?:\s?(?:2d|3d))?'
            r'|N\.\s?E\.(?:\s?(?:2d|3d))?|Ohio\s?C\.\s?C\.|Ohio\s?N\.\s?P\.|Ohio\s?Dec\.|Ohio\s?L\.\s?Abs\.|O\.\s?S\.)')
CITATION = re.compile(rf'\b\d{{1,4}}\s+{REPORTER}\s+\d{{1,5}}\b|\b(?:19|20)\d{{2}}-Ohio-\d{{1,5}}\b'
                      r'|\bR\.\s?C\.\s+\d{1,4}\.\d{1,4}\b|\bSection\s+\d{1,4}\.\d{1,4}\b')


def citations(text):
    """Canonical citations in a text: each match with all whitespace removed."""
    return [re.sub(r'\s+', '', m.group(0)) for m in CITATION.finditer(text)]


def fold(component):
    return hashlib.sha256(str(int(component)).encode()).digest()[0] & 1


class Texts:
    """uid -> exact text from the pinned unique-text table; row groups read once each, in order."""
    def __init__(self, root):
        self.file = pq.ParquetFile(root/'unique.parquet'); self.starts = [0]
        for i in range(self.file.num_row_groups): self.starts.append(self.starts[-1]+self.file.metadata.row_group(i).num_rows)

    def take(self, uids):
        uids = np.asarray(uids, dtype=np.int64); order = np.argsort(uids, kind='stable'); out = [None]*len(uids)
        groups = np.searchsorted(self.starts, uids[order], side='right')-1; k = 0
        while k < len(order):
            g = int(groups[k]); table = self.file.read_row_group(g, columns=['index', 'text']).to_pydict(); lo = self.starts[g]
            while k < len(order) and groups[k] == g:
                u = int(uids[order[k]]); need(table['index'][u-lo] == u, 'CHECKABLE_TEXT_INDEX'); out[order[k]] = table['text'][u-lo]; k += 1
        return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cuda', action='store_true', help='appended by imported audit modules; ignored, CUDA is never used')
    a = p.parse_args(); need(not a.output.exists(), 'CHECKABLE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    began = time.perf_counter()
    from audit.legal_complete_answer_consumer import prepare
    from model.legal_answer_public_pack import PublicPack
    from model.legal_complete_answer_plan import Source
    import torch
    need(file_sha(COHORT[0]/'report.json') == COHORT[1], 'CHECKABLE_COHORT_PIN'); cohort = json.loads((COHORT[0]/'report.json').read_bytes())
    need(file_sha(POOL/'report.json') == cohort['pool'], 'CHECKABLE_POOL_IS_COHORT_POOL')
    pool_report = json.loads((POOL/'report.json').read_bytes()); pool_path = Path(pool_report['pool']['path'])
    need(file_sha(pool_path) == pool_report['pool']['sha256'], 'CHECKABLE_POOL_PIN')
    source = Source(ROOT)
    reuse = json.loads((REUSE/'report.json').read_bytes())
    need(file_sha(REUSE/'report.json') == source.binding['sources']['source'], 'CHECKABLE_REUSE_PIN')
    for name in ('mapping.npy', 'hashes.npy', 'unique.parquet'):
        ref = reuse['files'][name]; need(file_sha(REUSE/name) == (ref if isinstance(ref, str) else ref['sha256']), 'CHECKABLE_REUSE_FILE')
    hashes = np.load(REUSE/'hashes.npy'); U = len(hashes)
    need(np.array_equal(np.load(REUSE/'mapping.npy', mmap_mode='r')[:1 << 16], source.mapping[:1 << 16]), 'CHECKABLE_MAPPING')
    pack = PublicPack(cohort['pack']['path'], cohort['pack']['pin'])
    try:
        # 1. cases
        results = [r for r in cohort['results'] if r['status'] == 'generated']; need(len(results) == cohort['cases'] == 23513, 'CHECKABLE_CASES')
        cols = {k: [] for k in ('ordinal', 'document', 'side', 'component', 'collection', 'fold', 'observed')}
        prefix, reference, po, ro = [], [], [0], [0]
        for r in results:
            row = pack.rows[r['ordinal']]; d = int(row['document']); need(d == r['document'], 'CHECKABLE_CASE_DOCUMENT')
            lo, hi = map(int, source.documents[d]); n = int(row['observed']); need(n == min(2, hi-lo-1) and n >= 1, 'CHECKABLE_OBSERVED')
            need(np.array_equal(source.mapping[lo:lo+n], row['uids'][:n]) and int(source.sides[d]) in (1, 2), 'CHECKABLE_PREFIX')
            comp = int(source.components[d])
            for k, v in dict(ordinal=r['ordinal'], document=d, side=int(source.sides[d]), component=comp,
                             collection=source.collections.index(source.metadata[d]['source_path']), fold=fold(comp), observed=n).items():
                cols[k].append(v)
            prefix.append(np.asarray(source.mapping[lo:lo+n])); reference.append(np.asarray(source.mapping[lo+n:hi]))
            po.append(po[-1]+n); ro.append(ro[-1]+hi-lo-n)
        prefix = np.concatenate(prefix).astype(np.int64); reference = np.concatenate(reference).astype(np.int64)
        np.savez(a.output/'cases.npz', **{k: np.array(v, dtype=np.int64) for k, v in cols.items()},
                 prefix=prefix, prefix_offsets=np.array(po, dtype=np.int64), reference=reference, reference_offsets=np.array(ro, dtype=np.int64))
        # 2. TRAIN attestation
        attested = np.zeros(U, dtype=bool); train_atoms = source.mapping[source.atom_sides == 0]; attested[train_atoms] = True
        np.save(a.output/'train-attested.npy', attested)
        occ = np.bincount(train_atoms, minlength=U); top = int(occ.argmax())
        # 3. pool atom -> uid, gated by census and by the frozen code of every atom
        pool = torch.load(pool_path, map_location='cpu', weights_only=True); census = pool['census']
        need(census == pool_report['census'], 'CHECKABLE_POOL_CENSUS')
        uids, dropped = [], 0
        for d in pool_report['pool_documents']:
            need(int(source.sides[d]) == 0, 'CHECKABLE_POOL_SIDE'); lo, hi = map(int, source.documents[d]); s = lo+min(2, hi-lo-1)
            for u in source.mapping[s:hi]:
                if (source.counts[u] == 1).all(): uids.append(int(u))
                else: dropped += 1
        pool_uids = np.array(uids, dtype=np.int64)
        need(len(pool_uids) == census['atoms'] == len(pool['codes']) and dropped == census['dropped_multiwindow'], 'CHECKABLE_POOL_COUNT')
        corpus, *_ = prepare(ROOT); cache = corpus.cache
        need(corpus.data.native.pin == source.binding['native_bank'], 'CHECKABLE_CODE_CACHE_SPACE')
        codes = torch.cat([cache.take(pool_uids[k:k+128].tolist())[0] for k in range(0, len(pool_uids), 128)])
        need(torch.equal(codes.to(pool['codes'].dtype), pool['codes']), 'CHECKABLE_POOL_CODES')
        np.save(a.output/'pool-uids.npy', pool_uids)
        # 4. texts, citations, data properties
        texts = Texts(REUSE)
        train_uids = np.flatnonzero(attested); universe = set(); t = time.perf_counter()
        for k in range(0, len(train_uids), 1 << 18):
            for text in texts.take(train_uids[k:k+(1 << 18)]): universe.update(citations(text))
        cite_seconds = time.perf_counter()-t
        lines = sorted(universe); (a.output/'citations-train.txt').write_text(''.join(c+'\n' for c in lines), encoding='utf-8', newline='\n')
        ref_texts = texts.take(reference); ref_cites = [citations(x) for x in ref_texts]
        n_cites = sum(map(len, ref_cites)); n_train = sum(c in universe for cs in ref_cites for c in cs)
        in_pool = np.zeros(U, dtype=bool); in_pool[pool_uids] = True
        top_text = texts.take([top])[0]
        files = {n: file_sha(a.output/n) for n in ('cases.npz', 'train-attested.npy', 'pool-uids.npy', 'citations-train.txt')}
        report = dict(schema=SCHEMA, complete=True, cohort=COHORT[1], pool=pool_report['pool']['sha256'], reuse=source.binding['sources']['source'],
                      source=source.binding['sources'], cases=len(results), files=files,
                      sentence_identity='uid of legal-input-reuse-v1 == sha256 of the exact UTF-8 text',
                      citation_pattern=CITATION.pattern, folds={str(f): cols['fold'].count(f) for f in (0, 1)},
                      data=dict(reference_sentences=int(len(reference)), prefix_sentences=int(len(prefix)),
                                reference_attested_in_train=float(attested[reference].mean()),
                                reference_in_pool=float(in_pool[reference].mean()),
                                pool_atoms=int(len(pool_uids)), pool_distinct_sentences=int(in_pool.sum()),
                                pool_attested_in_train=bool(attested[pool_uids].all()),
                                reference_citations=n_cites, reference_citations_per_sentence=n_cites/len(reference),
                                reference_citations_attested_in_train=n_train/max(n_cites, 1),
                                train_citation_universe=len(lines), most_frequent_train_sentence=dict(uid=top, occurrences=int(occ[top]), text=top_text)),
                      gates=dict(pool_census=True, pool_codes_equal=int(len(pool_uids)), prefix_equals_pack=len(results)),
                      seconds=dict(citations=cite_seconds, total=time.perf_counter()-began), model_read=False, acceptance='author-checked')
        need(report['data']['pool_attested_in_train'], 'CHECKABLE_POOL_TRAIN')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(complete=True, report=pin, data=report['data'])), flush=True)
    finally:
        pack.close(); source.close()


if __name__ == '__main__':
    main()
