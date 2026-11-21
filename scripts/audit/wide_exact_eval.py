"""Teacher-forced exact-next-sentence rate of a wide predictor against the full snap pool (#30 scaling).

Written 2026-11-09 for the predictor-scaling pilot, before any scaled arm was trained. The head-to-head
counts a sentence right when it is byte-identical to a reference sentence; free generation feeds back
its own atoms, so a pilot cannot afford that path per arm. This reads the same decision under teacher
forcing: for each DEVELOPMENT document of heldout-teacher-forced-v1, the model is stepped one atom at
a time through the true context and answer (as heldout_teacher_forced.document steps it); at every
answer transition it makes the decoding decision exactly as model/wide_answer_trace.rollout makes it
(forecast with the choice generator, one placement noise draw, the snap to the full pool's nearest
atom in the deepest non-empty prefix), and the snapped atom's uid is compared with the true next
atom's uid. Generators are seeded per document (SEED+document, +7919 for choice), the same in every arm.
Recorded per transition: exact (snapped uid == true uid), reachable (true uid in the pool), region
(sampled level codes equal the true codes, per level), depth. Uid equality is the ceiling's own unit
(reference_in_pool counts uids); byte-equal text under a different uid would count for the scorer and
not here, so this is a lower bound on the scorer's unit.
The CLI evaluates a training report's final checkpoint (its arm is read from the checkpoint) and is
used for the deployed w128-l2-e3 model as the reference point. CUDA only, under the GPU lease.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from model.concat_prefix_stream import bind_concat
from model.native_device_transport import transfer
from text.constellation_corpus import file_sha, need

SEED, BOOT, BOOT_SEED = 20261109, 2000, 20261110
FULL_POOL = (Path('/zfs/archive/mnlm/evidence/fsv/30/full-snap-pool-v4-20261109'),
             'd1129966ea7b17145a31048d59275c386dbb030279372b12cf05344d5b468cc9')


def reference_uids(corpus, document):
    row = corpus.rows[document]; lo, hi = int(row['answer_start']), int(row['stop'])
    return np.asarray(corpus.source.mapping[lo:hi], dtype=np.int64)


def document(model, item, request, uids, pool, members, target, device):
    """Per-transition records for one document under teacher forcing."""
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    need(len(uids) == a, 'WIDE_EXACT_UIDS'); codes = item['codes']
    placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
    noise_rng = torch.Generator(device=device).manual_seed(SEED+item['document'])
    choice = torch.Generator(device=device).manual_seed(SEED+item['document']+7919)
    stream = bind_concat(model.stream(), model.request_projection, request); state = None
    out = np.zeros((a, 6), dtype=np.int64)  # exact, reachable, region l1, l2, l3, depth
    with torch.no_grad():
        for position, frame in enumerate(frames[:-1]):
            hidden, state = stream.step((frame,), context='exact', offset=position, state=state, detach_history=True)
            if position < c-1: continue
            index = position-(c-1)
            f = model.forecast(hidden, generator=choice)
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(hidden, f['codes'], f['counts'], noise, target=target)[0]
            _, depth, row = pool.snap({n: sample[n][0].detach() for n in model.roster}, f['codes'][0], variances)
            got = f['codes'][0].cpu()
            out[index] = (int(pool.uids[row] == uids[index]), int(uids[index] in members),
                          *(int(got[l] == codes[index, l]) for l in range(3)), depth)
    return out


def evaluate(model, corpus, docs, pool, target, device):
    model.eval(); members = set(map(int, pool.uids)); rows, t = [], time.perf_counter()
    for d in docs:
        item, request, _ = corpus.example(d, fitting=False)
        rows.append(document(model, item, request, reference_uids(corpus, d), pool, members, target, device))
    model.train()
    return rows, time.perf_counter()-t


def summary(rows):
    n = np.array([len(r) for r in rows]); s = np.array([r.sum(0) for r in rows]); total = int(n.sum())
    return dict(documents=len(rows), transitions=total, exact=int(s[:, 0].sum()), reachable=int(s[:, 1].sum()),
                exact_rate=float(s[:, 0].sum()/total), reachable_rate=float(s[:, 1].sum()/total),
                exact_given_reachable=float(s[:, 0].sum()/max(1, s[:, 1].sum())),
                region_accuracy=[float(s[:, 2+l].sum()/total) for l in range(3)])


def paired(rows_a, rows_b):
    """exact_rate(a) - exact_rate(b) on the same documents, document-cluster bootstrap (BOOT, BOOT_SEED)."""
    n = np.array([len(r) for r in rows_a]); need(np.array_equal(n, [len(r) for r in rows_b]), 'WIDE_EXACT_PAIRING')
    ea = np.array([r[:, 0].sum() for r in rows_a]); eb = np.array([r[:, 0].sum() for r in rows_b])
    rng = np.random.default_rng(BOOT_SEED); k = rng.integers(0, len(n), size=(BOOT, len(n)))
    boot = (ea[k].sum(1)-eb[k].sum(1))/n[k].sum(1)
    return dict(delta=float((ea.sum()-eb.sum())/n.sum()), ci=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))])


def save_rows(path, docs, rows):
    with path.open('xb') as f:
        np.savez(f, documents=np.array(docs, dtype=np.int64), offsets=np.cumsum([0]+[len(r) for r in rows]),
                 rows=np.concatenate(rows) if rows else np.zeros((0, 6), dtype=np.int64))
    return file_sha(path)


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import HELDOUT, PIPE, ROOT
    from audit.wide_decoding_check import wide
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.task_answer_training import extension
    from model.wide_answer_trace import load_pool
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--full', type=Path, required=True)
    p.add_argument('--full-pin', required=True); p.add_argument('--eval', type=int, default=300)
    a = p.parse_args(); need(not a.output.exists(), 'WIDE_EXACT_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(a.full/'report.json') == a.full_pin and file_sha(HELDOUT[0]/'report.json') == HELDOUT[1], 'WIDE_EXACT_PINS')
    full = json.loads((a.full/'report.json').read_bytes()); ck = full['final_checkpoint']
    heldout = json.loads((HELDOUT[0]/'report.json').read_bytes()); docs = heldout['documents']['development'][:a.eval]
    gpu_ready(a.output); take_lease('30', 'wide-exact-eval'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        corpus, *_ = prepare(ROOT); pool = load_pool(FULL_POOL[0], FULL_POOL[1], target.roster, device)
        need(all(corpus.example(d, fitting=False)[0]['side'] == 'development' for d in docs[:3]), 'WIDE_EXACT_SIDE')
        rows, secs = evaluate(model, corpus, docs, pool, target, device)
        report = dict(schema='wide-exact-eval-v1', full=a.full_pin, checkpoint=ck['sha256'], arm=model.config, pool=FULL_POOL[1],
                      heldout=HELDOUT[1], seed=SEED, rows=save_rows(a.output/'rows.npz', docs, rows), summary=summary(rows),
                      pool_stats=pool.stats, seconds=dict(evaluate=secs, total=time.perf_counter()-began),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in (
                          'audit/wide_exact_eval.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py')},
                      complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(complete=True, report=pin, **report['summary'])), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
