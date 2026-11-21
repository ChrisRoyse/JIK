"""Development-only reading of a next-citation answers file: recall@1/@10 per readout on the DEVELOPMENT sample.

Written 2026-11-11. It reads the events of audit/citation_scored.groups()['development_new'] and nothing else, so a
system's readouts can be compared (and a training failure seen) without any query event being scored. CPU only.
"""
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np


def main():
    from audit.citation_scored import groups
    events_dir, answers_dir = Path(sys.argv[1]), Path(sys.argv[2]); z = np.load(events_dir/'events.npz'); s = np.load(answers_dir/'answers.npz')
    dev = groups(z)['development_new']; where = np.full(len(z['case']), -1, dtype=np.int64); where[s['event']] = np.arange(len(s['event'])); w = where[dev]; assert (w >= 0).all()
    toff, tids = z['target_offsets'], z['targets']; tmax = int(np.diff(toff).max()); T = np.full((len(z['case']), tmax), -2, dtype=np.int64)
    for j in range(tmax):
        m = np.diff(toff) > j; T[m, j] = tids[toff[:-1][m]+j]
    for v, name in enumerate(s['variants']):
        top = s['top'][v][w].astype(np.int64); hit = (top[:, :, None] == T[dev][:, None, :]).any(2) & (top >= 0)
        print(json.dumps(dict(readout=str(name), development_events=int(len(dev)), recall_at_1=round(float(hit[:, 0].mean()), 5), recall_at_10=round(float(hit.any(1).mean()), 5))))


if __name__ == '__main__':
    main()
