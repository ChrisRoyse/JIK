"""Predeclared teacher-forced probe: does the continued wide predictor use the order of its history? (#29)

Written 2026-11-08 after length-separated-readout-planned-full-v1 (report 3d5f2b6b...) and before
any probe value was computed. In that readout the reversed-prefix control scored within 0.003 of the
correct prefix on every lens. But the public prompts have only 2 observed atoms, so reversing them
swaps two adjacent sentences; the control cannot show whether order is used. Here the history is
long and teacher-forced. For POSITIONS evenly spaced answer positions j per document with history
length h = context+j in [HMIN, HMAX], over DOCS seeded DEVELOPMENT documents, the region cross-entropy
(levels 1-3, model.loss, the training measure) of the TRUE next atom is computed from the state after
the history, fed one atom per step exactly as decoding feeds it, under these arms (nothing else
changes; the request binding is the document's own):
  true       the history in order
  reversed   the history reversed
  shuffled   the history in a seeded random order
  last       only the most recent atom
  donor      the same number of atoms from another seeded DEVELOPMENT document (content control)
Reading (fixed now): order is used iff reversed minus true level-1 CE has a document-bootstrap 95%
interval (BOOT resamples, seed) above 0; the same is reported for shuffled. Recency: last minus true.
Gates (fail closed): 0 recomputing the true arm on the first 3 documents' positions gives identical
cross-entropies (the path is deterministic); 1 the predictor's weights are unchanged. CUDA, GPU lease.
(Changed 2026-11-08 before any probe value was read: the first smoke fed the history in one call and
its gate, one call equal to one-atom steps within 1e-4, failed at 1.2e-4 on some lengths. The
threshold was not loosened; the probe now uses the one-atom path itself, so no equivalence is assumed.)
(v2, 2026-11-08: v1 died at document 450 with StopIteration because one donor document was consumed per
position and the development documents ran out. Donors now cycle through the same seeded order, which is
identical to v1 until that point; rows are written as they are produced. No v1 probe value was read.)
"""
import argparse
import itertools
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.legal_complete_answer_consumer import prepare
from audit.wide_capacity_pilot import PIPE, ROOT
from audit.wide_decoding_check import wide
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.native_population_training import fingerprint
from model.task_answer_training import extension
from text.constellation_corpus import file_sha, need

CONT = (ROOT/'wide-continue-training-v1-20261105', 'f8fa782ea43519030e0bfc4c635031edfdfe0ef4162e44b0f1c3a021d06ad713')
DOCS, POSITIONS, HMIN, HMAX, SEED, BOOT = 600, 8, 8, 256, 20261108, 2000
ARMS = ('true', 'reversed', 'shuffled', 'last', 'donor')


def state(model, frames, request, device):
    stream = bind_concat(model.stream(), model.request_projection, request); s = h = None
    with torch.no_grad():
        for offset, f in enumerate(transfer(list(frames), device)):
            h, s = stream.step((f,), context='probe', offset=offset, state=s, detach_history=True)
    return h


def ce(model, hidden, item, j, device):
    counts = {n: item['counts'][n][j:j+1].to(device) for n in model.roster}
    with torch.no_grad(): out = model.loss(hidden, item['codes'][j:j+1].to(device), counts)
    return [float(x) for x in out['region']]


def boot(delta, docs, rng):
    groups = {}
    for d, v in zip(docs, delta): groups.setdefault(d, []).append(v)
    keys = list(groups); sums = np.array([sum(groups[k]) for k in keys]); ns = np.array([len(groups[k]) for k in keys])
    draws = rng.integers(len(keys), size=(BOOT, len(keys)))
    means = sums[draws].sum(1)/ns[draws].sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--docs', type=int, default=DOCS)
    a = p.parse_args(); need(not a.output.exists(), 'ORDER_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(CONT[0]/'report.json') == CONT[1], 'ORDER_CONTINUED_PIN'); cont = json.loads((CONT[0]/'report.json').read_bytes())
    gpu_ready(a.output); take_lease('29', 'wide-order-probe'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = cont['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        model_pin = fingerprint(model.state_dict()); corpus, *_ = prepare(ROOT)
        dev = np.flatnonzero(corpus.rows['side'] == SIDES.index('development'))
        order = [int(d) for d in np.random.default_rng(SEED).permutation(dev)]
        rng = np.random.default_rng(SEED+1); rows = []; used = []; donors = itertools.cycle(order[::-1]); t = time.perf_counter()
        sink = (a.output/'rows.jsonl').open('w'); length = {}  # donor atom counts, so a too-short donor is never reloaded
        result = dict(schema='wide-order-probe-v2', continued=CONT[1], model=model_pin, docs=a.docs, positions=POSITIONS, hmin=HMIN,
                      hmax=HMAX, seed=SEED, boot=BOOT, arms=list(ARMS), smoke=a.docs != DOCS,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/wide_order_probe.py', 'model/wide_answer_predictor.py', 'model/concat_prefix_stream.py')})
        gate0 = []
        for d in order:
            if len(used) == a.docs: break
            item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'ORDER_SIDE')
            frames = (*item['context'], *item['answers']); c = len(item['context'])
            js = [j for j in range(len(item['answers'])) if HMIN <= c+j <= HMAX]
            if not js: continue
            pick = [js[int(round(i))] for i in np.linspace(0, len(js)-1, min(POSITIONS, len(js)))]
            pick = sorted(set(pick)); used.append(d)
            for j in pick:
                h = frames[:c+j]; arms = {}
                arms['true'] = h; arms['reversed'] = h[::-1]; arms['shuffled'] = tuple(h[i] for i in rng.permutation(len(h)))
                arms['last'] = h[-1:]
                for tries in itertools.count():
                    need(tries <= len(order), 'ORDER_NO_DONOR')
                    o = next(donors)
                    if o == d or length.get(o, len(h)) < len(h): continue
                    other, _, _ = corpus.example(o, fitting=False)
                    of = (*other['context'], *other['answers']); length[o] = len(of)
                    if len(of) >= len(h): arms['donor'] = of[:len(h)]; break
                row = dict(document=d, position=j, history=len(h))
                for name, fs in arms.items():
                    hidden = state(model, fs, request, device); row[name] = ce(model, hidden, item, j, device)
                    if name == 'true' and len(used) <= 3:
                        gate0.append(ce(model, state(model, fs, request, device), item, j, device) == row[name])
                rows.append(row); sink.write(json.dumps(row)+'\n'); sink.flush()
            if len(used) == 3: need(gate0 and all(gate0), 'ORDER_GATE0_NOT_DETERMINISTIC')
            if len(used) % 50 == 0: print(json.dumps(dict(documents=len(used), positions=len(rows), seconds=round(time.perf_counter()-t))), flush=True)
        need(len(used) == a.docs, 'ORDER_DOCUMENTS'); result['gate0'] = dict(positions=len(gate0), identical=sum(gate0))
        sink.close()
        docs = [r['document'] for r in rows]; brng = np.random.default_rng(SEED+2); out = {}
        for name in ARMS:
            v = np.array([r[name] for r in rows]); out[name] = dict(mean=[float(x) for x in v.mean(0)])
            if name != 'true':
                dl = v-np.array([r['true'] for r in rows])
                out[name].update(delta=[float(x) for x in dl.mean(0)], delta_ci_level1=boot(dl[:, 0], docs, brng),
                                 worse_positions_level1=float((dl[:, 0] > 0).mean()))
        result.update(documents=len(used), rows=len(rows), first=used[:5], history_median=float(np.median([r['history'] for r in rows])),
                      arms_result=out, order_used=out['reversed']['delta_ci_level1'][0] > 0,
                      shuffle_matters=out['shuffled']['delta_ci_level1'][0] > 0)
        need(fingerprint(model.state_dict()) == model_pin, 'ORDER_GATE1_PREDICTOR_CHANGED'); result['gate1'] = dict(predictor=model_pin)
        result.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, report=pin, order_used=result['order_used'], arms=out)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
