"""Predeclared decision for the predictor-scaling pilot, with a power control (#30; amends comment 6751003973).

Written 2026-11-09 while the first pilot arm (the control) was still training: no arm's exact rate had been
computed or read. What had been read: the deployed w128-l2-e3 reference on 300 DEVELOPMENT documents
(wide-exact-eval-w128e3-v1, report bf7205c1...): 125 exact of 38,502 transitions, in 82 documents; by
factor, reachable 24.4%, sampled joint region right given reachable 8.8%, exact given both 15.1%.
With ~125 events for a fully trained model, a 20,000-update arm cannot be separated from the control at
the declared interval, and the original rule would have reported that as "capacity is not the lever".
AGENTS.md: a gate blind to its controls says UNDERPOWERED. Two changes, nothing else:
  1 every model (reference, control, arms) is scored by audit/wide_exact_eval.py on all DEVELOPMENT
    documents of heldout-teacher-forced-v1 (1,000; the first 300 are the original set), same seeds;
  2 a power control: the reference (three epochs of the control's shape) must beat the control
    (20,000 updates) on the reading, paired 95% lower bound > 0. If it cannot, the reading is
    UNDERPOWERED and decides nothing.
Readings, in order (document-cluster bootstrap, BOOT resamples, seed BOOT_SEED, paired on documents):
  exact   snapped uid == true next uid (the original primary reading)
  region  all three sampled level codes equal the true codes (the factor that loses most: 91% of
          reachable transitions); used only if exact is UNDERPOWERED and region passes its own control
Rule on the first powered reading: winner = the arm with the highest rate; scaled training proceeds iff
the winner is not the control and its paired 95% lower bound against the control is > 0; otherwise
NO_SCALED_ARM_BEATS_CONTROL. If neither reading is powered: UNDERPOWERED, no decision, reported as such.
CPU only; reads persisted rows; every input report is pinned.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

BOOT, BOOT_SEED = 2000, 20261110
READINGS = dict(exact=lambda r: r[:, 0], region=lambda r: r[:, 2] & r[:, 3] & r[:, 4])


def load(path, pin):
    need(file_sha(path/'report.json') == pin, 'SCALE_DECISION_PIN:'+path.name); r = json.loads((path/'report.json').read_bytes())
    need(r['schema'] == 'wide-exact-eval-v1' and r['complete'] and file_sha(path/'rows.npz') == r['rows'], 'SCALE_DECISION_ROWS:'+path.name)
    with np.load(path/'rows.npz') as z: docs, off, rows = z['documents'], z['offsets'], z['rows']
    return r, docs, [rows[off[i]:off[i+1]] for i in range(len(docs))]


def rate(rows, f):
    return float(sum(int(f(r).sum()) for r in rows)/sum(len(r) for r in rows))


def paired(a, b, f, k):
    n = np.array([len(r) for r in a]); ha = np.array([f(r).sum() for r in a]); hb = np.array([f(r).sum() for r in b])
    boot = (ha[k].sum(1)-hb[k].sum(1))/n[k].sum(1)
    return dict(delta=float((ha.sum()-hb.sum())/n.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                hits=[int(ha.sum()), int(hb.sum())])


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--reference', required=True, help='dir:pin of the deployed model exact eval')
    p.add_argument('--control', required=True, help='dir:pin of the control arm exact eval')
    p.add_argument('--arm', action='append', required=True, help='name=dir:pin, repeated')
    a = p.parse_args(); need(not a.output.exists(), 'SCALE_DECISION_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    split = lambda s: (Path(s.rsplit(':', 1)[0]), s.rsplit(':', 1)[1])
    ref, ref_docs, ref_rows = load(*split(a.reference)); con, con_docs, con_rows = load(*split(a.control))
    arms = {}
    for spec in a.arm:
        name, rest = spec.split('=', 1); r, docs, rows = load(*split(rest)); arms[name] = (r, rows)
        need(np.array_equal(docs, con_docs) and r['pool'] == con['pool'] and r['heldout'] == con['heldout'] and r['seed'] == con['seed']
             and [len(x) for x in rows] == [len(x) for x in con_rows], 'SCALE_DECISION_PAIRING:'+name)
    need(np.array_equal(ref_docs, con_docs) and ref['pool'] == con['pool'] and ref['seed'] == con['seed'] and len(arms) == len(a.arm), 'SCALE_DECISION_REFERENCE')
    k = np.random.default_rng(BOOT_SEED).integers(0, len(con_docs), size=(BOOT, len(con_docs)))
    out = dict(schema='wide-scale-decision-v1', documents=len(con_docs), transitions=int(sum(len(r) for r in con_rows)),
               boot=BOOT, boot_seed=BOOT_SEED, inputs=dict(reference=ref['full'], control=con['full'], arms={n: r['full'] for n, (r, _) in arms.items()}),
               evals=dict(reference=split(a.reference)[1], control=split(a.control)[1], arms={s.split('=', 1)[0]: split(s.split('=', 1)[1])[1] for s in a.arm}),
               readings={}, verdict='UNDERPOWERED', decided_by=None, winner=None, proceed=False)
    for name, f in READINGS.items():
        control = paired(ref_rows, con_rows, f, k); powered = control['ci'][0] > 0
        rates = dict(reference=rate(ref_rows, f), control=rate(con_rows, f), **{n: rate(rows, f) for n, (_, rows) in arms.items()})
        deltas = {n: paired(rows, con_rows, f, k) for n, (_, rows) in arms.items()}
        out['readings'][name] = dict(rates=rates, power_control=control, powered=powered, against_control=deltas)
        if powered and out['decided_by'] is None:
            best = max(arms, key=lambda n: rates[n]); wins = rates[best] > rates['control'] and deltas[best]['ci'][0] > 0
            out.update(decided_by=name, winner=best if wins else 'control', proceed=bool(wins),
                       verdict='SCALED_ARM_WINS' if wins else 'NO_SCALED_ARM_BEATS_CONTROL')
    out.update(code=file_sha(Path(__file__)), complete=True, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', out)
    print(json.dumps(dict(report=pin, verdict=out['verdict'], decided_by=out['decided_by'], winner=out['winner'],
                          readings={n: dict(rates=v['rates'], powered=v['powered']) for n, v in out['readings'].items()})), flush=True)


if __name__ == '__main__':
    main()
