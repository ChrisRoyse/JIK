"""Next-citation events for the #30 citation head-to-head: data only, no model is read (CPU).

Written 2026-11-11, before any system is scored on this task. The task is the established one of
legal passage/precedent prediction (LePaRD, Mahari et al. 2024; CLERC, Hou et al. 2024): given a court
opinion up to a sentence that cites authority, name an authority that sentence cites. Here it is cut
from the same pinned cohort, texts and citation pattern as audit/checkable_cohort.py:

  event     a reference sentence of a cohort case (development or query document) whose exact text holds at
            least one citation under checkable_cohort.CITATION. The context is every sentence of the document
            before it; the target is the set of canonical citation strings in the sentence.
  new       no target citation occurs in any earlier sentence of the document (prefix included). A repeat
            event can be answered by copying from the context; a new event cannot, so new events are the
            primary population and repeat events are reported apart.
  right     an answered citation string is right iff it is a member of the event's target set: string
            equality of canonical citations, not a lens similarity and not a judgement of meaning.

Persisted (all pinned in report.json):
  vocabulary.txt   citation id -> canonical string: the TRAIN universe of the checkable cohort in its sorted
                   order (ids 0..V-1), then cohort-only citations (ids >= V; no TRAIN sentence holds them).
  events.npz       per event: case (row of cases.npz), index (position in the case's reference), uid, new,
                   targets (CSR of citation ids); per case: side, fold, document.
  pool-citing.npz  the full snap pool's rows whose exact text holds a citation: rows, CSR of citation ids,
                   and per citation id its occurrences over TRAIN atoms (frequency prior, degree buckets).
Reported data properties: events per side, new share, the share of events with a target citation held by
a pool row (the ceiling of any system that answers from TRAIN sentences), citing pool rows.
"""
import argparse
import json
from pathlib import Path
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'citation-events-v1'
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
REUSE = ROOT/'legal-input-reuse-v1-20261022'
FILES = ('vocabulary.txt', 'events.npz', 'pool-citing.npz')


def csr(lists):
    off = np.zeros(len(lists)+1, dtype=np.int64); off[1:] = np.cumsum([len(x) for x in lists])
    return off, np.fromiter((v for x in lists for v in x), dtype=np.int64, count=int(off[-1]))


def main():
    from audit.checkable_cohort import Texts, citations
    from model.legal_complete_answer_plan import Source
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkable', type=Path, required=True); p.add_argument('--checkable-pin', required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--pool-pin', required=True)
    a = p.parse_args(); need(not a.output.exists(), 'CITE_EVENTS_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    need(file_sha(a.checkable/'report.json') == a.checkable_pin and file_sha(a.pool/'report.json') == a.pool_pin, 'CITE_EVENTS_PINS')
    ck = json.loads((a.checkable/'report.json').read_bytes()); pr = json.loads((a.pool/'report.json').read_bytes())
    for n in ('cases.npz', 'citations-train.txt'): need(file_sha(a.checkable/n) == ck['files'][n], 'CITE_EVENTS_CHECKABLE_FILE')
    need(pr['schema'] == 'full-snap-pool-v1' and pr['train_only'] is True and file_sha(Path(pr['pool']['path'])) == pr['pool']['sha256'], 'CITE_EVENTS_POOL')
    pool = json.loads(Path(pr['pool']['path']).read_bytes()); vdir = Path(pool['vectors']['path'])
    need(file_sha(vdir/'uids.npy') == pool['vectors']['files']['uids.npy'], 'CITE_EVENTS_POOL_UIDS'); pool_uids = np.load(vdir/'uids.npy')
    train = [c for c in (a.checkable/'citations-train.txt').read_text(encoding='utf-8').split('\n') if c]
    need(train == sorted(set(train)), 'CITE_EVENTS_UNIVERSE_ORDER'); vocab = {c: i for i, c in enumerate(train)}; V = len(train)
    texts = Texts(REUSE); cases = np.load(a.checkable/'cases.npz')

    def ids(text, grow):
        out = []
        for c in citations(text):
            if c not in vocab:
                if not grow: raise ValueError('CITE_EVENTS_POOL_CITATION_NOT_IN_TRAIN')
                vocab[c] = len(vocab)
            out.append(vocab[c])
        return out
    # 1. pool rows -> citations (every pool row is a TRAIN sentence, so its citations are in the TRAIN universe)
    t = time.perf_counter(); rows, lists = [], []
    for k in range(0, len(pool_uids), 1 << 18):
        for j, text in enumerate(texts.take(pool_uids[k:k+(1 << 18)])):
            got = ids(text, False)
            if got: rows.append(k+j); lists.append(list(dict.fromkeys(got)))
    pool_seconds = time.perf_counter()-t; poff, pids = csr(lists); in_pool = np.zeros(V, dtype=bool); in_pool[pids] = True
    # 2. TRAIN occurrences per citation (atoms with multiplicity; a pool row stands for every TRAIN atom of its uid)
    source = Source(ROOT)
    try:
        occ = np.bincount(source.mapping[source.atom_sides == 0], minlength=int(max(source.mapping.max(), pool_uids.max()))+1)
    finally:
        source.close()
    freq = np.zeros(V, dtype=np.int64); np.add.at(freq, pids, np.repeat(occ[pool_uids[rows]], np.diff(poff)))
    # 3. events
    t = time.perf_counter(); N = len(cases['document']); po, ro = cases['prefix_offsets'], cases['reference_offsets']
    pre_text = texts.take(cases['prefix']); ref_text = texts.take(cases['reference'])
    ev_case, ev_index, ev_uid, ev_new, targets, sentences_with = [], [], [], [], [], 0
    for i in range(N):
        seen = set(c for x in pre_text[po[i]:po[i+1]] for c in ids(x, True))
        for j in range(ro[i], ro[i+1]):
            got = list(dict.fromkeys(ids(ref_text[j], True)))
            if got:
                ev_case.append(i); ev_index.append(j-ro[i]); ev_uid.append(int(cases['reference'][j])); ev_new.append(not (seen & set(got))); targets.append(got)
                seen.update(got)
    event_seconds = time.perf_counter()-t; toff, tids = csr(targets)
    lines = sorted(vocab, key=vocab.get); need(lines[:V] == train, 'CITE_EVENTS_VOCAB_PREFIX')
    (a.output/'vocabulary.txt').write_text(''.join(c+'\n' for c in lines), encoding='utf-8', newline='\n')
    ev_case = np.array(ev_case, dtype=np.int64); ev_new = np.array(ev_new, dtype=bool)
    np.savez(a.output/'events.npz', case=ev_case, index=np.array(ev_index, dtype=np.int64), uid=np.array(ev_uid, dtype=np.int64), new=ev_new,
             target_offsets=toff, targets=tids, side=cases['side'], fold=cases['fold'], document=cases['document'])
    np.savez(a.output/'pool-citing.npz', rows=np.array(rows, dtype=np.int64), offsets=poff, citations=pids, train_occurrences=freq)
    reach = np.array([bool(((tids[toff[e]:toff[e+1]] < V) & in_pool[np.minimum(tids[toff[e]:toff[e+1]], V-1)]).any()) for e in range(len(ev_case))])
    side = cases['side'][ev_case]

    def part(mask):
        n = int(mask.sum())
        return dict(events=n, cases=int(len(np.unique(ev_case[mask]))), new=int((mask & ev_new).sum()),
                    reachable=float(reach[mask].mean()) if n else None,
                    new_reachable=float(reach[mask & ev_new].mean()) if (mask & ev_new).any() else None,
                    targets_per_event=float(np.diff(toff)[mask].mean()) if n else None)
    report = dict(schema=SCHEMA, complete=True, checkable=a.checkable_pin, pool=a.pool_pin, reuse=ck['reuse'], citation_pattern=ck['citation_pattern'],
                  files={n: file_sha(a.output/n) for n in FILES},
                  data=dict(train_universe=V, cohort_only_citations=len(vocab)-V, pool_rows=int(len(pool_uids)), citing_pool_rows=len(rows),
                            citations_held_by_pool=int(in_pool.sum()), all=part(np.ones(len(ev_case), dtype=bool)),
                            development=part(side == 1), query=part(side == 2)),
                  seconds=dict(pool=pool_seconds, events=event_seconds, total=time.perf_counter()-began), model_read=False,
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in ('audit/citation_events.py', 'audit/checkable_cohort.py')},
                  acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, data=report['data'])), flush=True)


if __name__ == '__main__':
    main()
