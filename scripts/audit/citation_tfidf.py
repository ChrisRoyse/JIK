"""A lexical retrieval reference for the #30 citation head-to-head: TF-IDF nearest citing TRAIN sentence (CPU).

Written 2026-11-11, before any system is scored on the task. It is the baseline a reader of the passage-
retrieval literature expects (BM25 in LePaRD and CLERC): no learned weights, no predictor, no sense. It is a
reference reading, not an arm of the #30 claim (the claim is against token models), and it is reported with the
same metrics whichever way it lands.
  index    the full snap pool's citing rows (the same real TRAIN sentences the MNLM answers from), their exact
           text, TF-IDF over lower-cased word unigrams (sublinear tf, min_df 2, L2 rows), fitted on those rows only;
  query    the event's context: the sentences before the citing sentence, the last WORDS words (LePaRD's 300);
  answer   the citations of the rows in descending cosine, each at its first appearance, ten kept.
Per answer: the first row's cosine, the share of the 16 nearest rows holding the first citation, and the gap to
the 17th row: its own confidence features, calibrated by the scorer as every system's are.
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

SCHEMA = 'citation-tfidf-v1'
WORDS, NEAR, TOP, KEEP, CHUNK = 300, 16, 10, 48, 256


def main():
    from sklearn.feature_extraction.text import TfidfVectorizer
    from audit.checkable_cohort import Texts
    from audit.citation_events import REUSE
    from audit.citation_scored import scored
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--checkable', type=Path, required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--fresh', action='store_true', help='answer the development new events outside the seeded sample (confirmation)')
    a = p.parse_args(); need(not a.output.exists(), 'CITE_TFIDF_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    need(file_sha(a.events/'report.json') == a.events_pin, 'CITE_TFIDF_EVENTS_PIN'); ev = json.loads((a.events/'report.json').read_bytes())
    need(file_sha(a.checkable/'report.json') == ev['checkable'] and file_sha(a.pool/'report.json') == ev['pool'], 'CITE_TFIDF_SOURCES')
    for n in ('events.npz', 'pool-citing.npz'): need(file_sha(a.events/n) == ev['files'][n], 'CITE_TFIDF_EVENTS_FILE')
    z = np.load(a.events/'events.npz'); pc = np.load(a.events/'pool-citing.npz'); cases = np.load(a.checkable/'cases.npz')
    pool = json.loads(Path(json.loads((a.pool/'report.json').read_bytes())['pool']['path']).read_bytes())
    uids = np.load(Path(pool['vectors']['path'])/'uids.npy')[pc['rows']]; off, ids = pc['offsets'], pc['citations']; texts = Texts(REUSE)
    t = time.perf_counter(); rows_text = []
    for k in range(0, len(uids), 1 << 18): rows_text.extend(texts.take(uids[k:k+(1 << 18)]))
    vec = TfidfVectorizer(lowercase=True, sublinear_tf=True, min_df=2, dtype=np.float32); X = vec.fit_transform(rows_text).tocsr(); XT = X.T.tocsr(); del rows_text
    index_seconds = time.perf_counter()-t
    events = scored(z, a.fresh)
    if a.limit: events = events[:a.limit]
    po, ro = cases['prefix_offsets'], cases['reference_offsets']; t = time.perf_counter(); queries = [None]*len(events); by_case = {}
    for i, e in enumerate(events): by_case.setdefault(int(z['case'][e]), []).append(i)
    for c, members in by_case.items():
        deepest = max(int(z['index'][events[i]]) for i in members)
        sent = texts.take(np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+deepest]])); base = int(po[c+1]-po[c])
        for i in members:
            words = ' '.join(sent[:base+int(z['index'][events[i]])]).split(); queries[i] = ' '.join(words[-WORDS:])
    Q = vec.transform(queries).tocsr(); E = len(events)
    top = np.full((1, E, TOP), -1, dtype=np.int32); feats = np.zeros((1, E, 3), dtype=np.float32)
    for g in range(0, E, CHUNK):
        S = (Q[g:g+CHUNK] @ XT).toarray(); part = np.argpartition(-S, KEEP, axis=1)[:, :KEEP]; val = np.take_along_axis(S, part, 1)
        o = np.argsort(-val, axis=1, kind='stable'); part = np.take_along_axis(part, o, 1); val = np.take_along_axis(val, o, 1)
        for j in range(len(part)):
            if val[j, 0] <= 0: continue
            lists = [ids[off[r]:off[r+1]].tolist() for r, v in zip(part[j], val[j]) if v > 0]
            got = list(dict.fromkeys(x for l in lists for x in l))[:TOP]; top[0, g+j, :len(got)] = got
            feats[0, g+j] = (val[j, 0], np.mean([got[0] in l for l in lists[:NEAR]]), val[j, 0]-val[j, NEAR])
        if (g//CHUNK+1) % 20 == 0: print(json.dumps(dict(done=min(g+CHUNK, E), of=E, seconds=round(time.perf_counter()-t))), flush=True)
    with (a.output/'answers.npz').open('xb') as f:
        np.savez(f, event=events, top=top, features=feats, variants=np.array(['tfidf']), feature_names=np.array(['cosine', 'near_share', 'gap']))
    report = dict(schema=SCHEMA, complete=True, smoke=bool(a.limit), fresh=bool(a.fresh), events=a.events_pin, events_done=E, citing_rows=int(X.shape[0]), vocabulary=int(X.shape[1]),
                  words=WORDS, answered=int((top[0, :, 0] >= 0).sum()), answers=file_sha(a.output/'answers.npz'),
                  seconds=dict(index=index_seconds, answer=time.perf_counter()-t, total=time.perf_counter()-began), model_read=False,
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in ('audit/citation_tfidf.py', 'audit/citation_events.py', 'audit/citation_scored.py')},
                  acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, answered=report['answered'], of=E)), flush=True)


if __name__ == '__main__':
    main()
