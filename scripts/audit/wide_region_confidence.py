"""Predeclared replay of the planned cohort's region choices with the model's own probabilities (#29, #30 week 2).

Written 2026-11-08 after wide-atom-readout-v1 (report 5a59f4ed...) and before any value below was computed.
The planned_snap traces persist each sampled region code but not the probability the model gave it.
This GPU step recomputes it, public-only (no reference is read here): for every generated case, the
correct-mode trajectory is replayed (authenticated, every stop decision re-derived by
model/wide_answer_trace.replay), then the model is stepped exactly as model/wide_answer_trace.rollout
stepped it (same prefix, request, context, seed and generator; the fed-back atom is the event's
recorded pool atom). Gates (fail closed, no tolerance): at every step the recomputed stop logits are
bit-identical to the persisted ones and the uniform draw is identical; the forecast's sampled codes are
identical to the event's codes; the model fingerprint equals the cohort binding's. Only then is the
model's log-probability of each sampled level (conditional on the sampled earlier levels), the
level's maximum log-probability and its entropy recorded. Readings are audit/wide_selective_readout.py.
CUDA, GPU lease. The next case is replayed and loaded on a worker thread while the GPU steps.
--pool/--pool-pin name the cohort's pool (default wide-snap-pool-v1); a full-snap-pool-v1 index stage
is read by row (model/wide_answer_trace.FullSnapPool), and it must be the pool the cohort was bound to.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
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
from audit.wide_decoding_check import wide
from audit.wide_guard_calibration import CONT, POOL
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.complete_answer_evaluation import public_inputs
from model.concat_prefix_stream import bind_concat
from model.legal_answer_public_pack import PublicPack
from model.native_device_transport import transfer
from model.native_population_training import fingerprint
from model.task_answer_training import extension
from model.wide_answer_trace import load_pool, replay
from text.constellation_corpus import file_sha, need

SCHEMA = 'wide-region-confidence-v1'
PIPE = Path('/zfs/archive/mnlm/evidence/fsv/29/interleaved-pipeline-v4-20261031/evaluation/full')
CODE = ('audit/wide_region_confidence.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py',
        'model/concat_prefix_stream.py', 'model/native_residual_codebook.py')


def load_case(cohort, result, row, pack):
    """CPU work for one case: authenticated replay of the correct trace and the public prefix."""
    case_dir = cohort/'run'/result['path']; need(file_sha(case_dir/'case.json') == result['pin'], 'REGION_CONF_CASE_PIN')
    c = json.loads((case_dir/'case.json').read_bytes()); need(c['status'] == 'generated', 'REGION_CONF_CASE_STATUS')
    trace = c['traces']['correct']; events = list(replay(case_dir/trace['path'], trace['pin']))
    contexts, pins = public_inputs(pack.load(row['public']), pack.roster); frames, request = contexts['correct']
    need(c['binding']['public'] == json.loads(json.dumps(pins, sort_keys=True)), 'REGION_CONF_PUBLIC_PIN')
    return c, events, frames, request


def confidence(model, pool, frames, request, context, seed, events, device):
    stream = bind_concat(model.stream(), model.request_projection, request)
    choice = torch.Generator(device=device).manual_seed(seed+7919)
    state = hidden = None; offset = 0; out = []; picked = []
    with torch.no_grad():
        for frame in transfer(frames, device):
            hidden, state = stream.step((frame,), context=context, offset=offset, state=state, detach_history=True); offset += 1
        for j, e in enumerate(events):
            logits = model.stop_logits(hidden, 'assembled').detach().cpu()
            draw = float(torch.rand((), generator=choice, device=device))
            need(torch.equal(logits, e['stop_logits']) and draw == e['stop_draw'], 'REGION_CONF_STOP_NOT_REPRODUCED')
            if e['kind'] == 'end':
                need(j == len(events)-1, 'REGION_CONF_END_POSITION'); break
            f = model.forecast(hidden, generator=choice); codes = f['codes'].cpu()
            need(torch.equal(codes, e['codes']), 'REGION_CONF_CODES_NOT_REPRODUCED')
            lp = [torch.log_softmax(x.double(), -1)[0].cpu() for x in f['logits']]
            out.append([float(lp[i][int(codes[0, i])]) for i in range(len(lp))] + [float(v.max()) for v in lp]
                       + [float(-(v.exp()*v).sum()) for v in lp]); picked.append(codes[0].tolist())
            q = e['history']['pool_index']; feed = {n: pool.x[n][q:q+1] for n in model.roster}
            hidden, state = stream.step((feed,), context=context, offset=offset, state=state, detach_history=True); offset += 1
    return np.array(out, dtype=np.float64).reshape(-1, 9), np.array(picked, dtype=np.int64).reshape(-1, 3)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--cohort', type=Path, required=True)
    p.add_argument('--cohort-pin', required=True); p.add_argument('--limit', type=int, default=0, help='smoke only: first N cases')
    p.add_argument('--pool', type=Path, default=POOL); p.add_argument('--pool-pin')
    p.add_argument('--full', type=Path, default=CONT[0], help='the cohort predictor training report dir (default: the continued w128-l2)')
    p.add_argument('--full-pin', default=CONT[1])
    a = p.parse_args(); need(not a.output.exists(), 'REGION_CONF_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    began = time.perf_counter(); torch.set_num_threads(8)
    need(file_sha(a.cohort/'report.json') == a.cohort_pin, 'REGION_CONF_COHORT_PIN')
    cohort = json.loads((a.cohort/'report.json').read_bytes())
    need(cohort['complete'] and cohort['decoding'] == 'planned_snap' and cohort['full'] == a.full_pin, 'REGION_CONF_COHORT')
    need(file_sha(a.full/'report.json') == a.full_pin, 'REGION_CONF_CONTINUED_PIN'); cont = json.loads((a.full/'report.json').read_bytes())
    pool_pin = a.pool_pin or file_sha(a.pool/'report.json'); need(a.pool == POOL or a.pool_pin is not None, 'REGION_CONF_POOL_PIN')
    need(cohort['pool'] == pool_pin, 'REGION_CONF_POOL_IS_COHORT_POOL')
    gpu_ready(a.output); take_lease('29', 'wide-region-confidence')
    pool_exec = ThreadPoolExecutor(1); pack = None
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = cont['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        model_pin = fingerprint(model.state_dict()); need(model_pin == cohort['model'], 'REGION_CONF_MODEL')
        pool = load_pool(a.pool, pool_pin, target.roster, device)
        pack = PublicPack(cohort['pack']['path'], cohort['pack']['pin']); by_ordinal = {c['ordinal']: c for c in pack.cases}
        results = [r for r in cohort['results'] if r['status'] == 'generated']
        if a.limit: results = results[:a.limit]
        identity = dict(schema=SCHEMA, cohort=a.cohort_pin, model=model_pin, continued=a.full_pin, pool=pool.pin, pool_report=pool_pin,
                        smoke=bool(a.limit), code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE})
        write_committed(a.output/'binding.json', identity)
        rows, chosen, offsets, ordinals = [], [], [0], []; steps = 0; wait = 0.; t = time.perf_counter()
        submit = lambda r: pool_exec.submit(load_case, a.cohort, r, by_ordinal[r['ordinal']], pack)
        pending = submit(results[0]) if results else None
        for k, result in enumerate(results):
            tick = time.perf_counter(); c, events, frames, request = pending.result(); wait += time.perf_counter()-tick
            pending = submit(results[k+1]) if k+1 < len(results) else None
            row = by_ordinal[result['ordinal']]
            need(c['binding']['case'] == json.loads(json.dumps(row, sort_keys=True)) and c['binding']['model'] == model_pin
                 and c['binding']['decoding'] == 'planned_snap' and c['binding']['pool'] == pool.pin, 'REGION_CONF_BINDING')
            values, codes = confidence(model, pool, frames, request, row['context'], row['seed'], events, device)
            need(len(values) == sum(e['kind'] == 'constellation' for e in events), 'REGION_CONF_COUNT')
            rows.append(values); chosen.append(codes); offsets.append(offsets[-1]+len(values)); ordinals.append(result['ordinal']); steps += len(events)
            del events, frames
            if (k+1) % 500 == 0 or k+1 == len(results):
                print(json.dumps(dict(done=k+1, of=len(results), atoms=offsets[-1], seconds=round(time.perf_counter()-t),
                                      load_wait_seconds=round(wait))), flush=True)
        need(fingerprint(model.state_dict()) == model_pin, 'REGION_CONF_MODEL_CHANGED')
        buffer = io.BytesIO()
        np.savez(buffer, values=np.concatenate(rows) if rows else np.zeros((0, 9)),
                 codes=np.concatenate(chosen) if chosen else np.zeros((0, 3), dtype=np.int64), offsets=np.array(offsets, dtype=np.int64),
                 ordinals=np.array(ordinals, dtype=np.int64))
        raw = buffer.getvalue()
        with (a.output/'confidence.npz').open('xb') as f: f.write(raw)
        report = dict(identity, complete=True, cases=len(ordinals), atoms=offsets[-1], steps=steps,
                      columns=['logp_l1', 'logp_l2', 'logp_l3', 'maxlogp_l1', 'maxlogp_l2', 'maxlogp_l3', 'entropy_l1', 'entropy_l2', 'entropy_l3'],
                      confidence=hashlib.sha256(raw).hexdigest(),
                      gates=dict(stop_logits_bit_identical=steps, draws_identical=steps, codes_identical=offsets[-1]),
                      load_wait_seconds=wait, seconds=time.perf_counter()-began, private_reference_received=False,
                      acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(complete=True, report=pin, cases=len(ordinals), atoms=offsets[-1])), flush=True)
    finally:
        pool_exec.shutdown(wait=True)
        if pack is not None: pack.close()
        release_lease()


if __name__ == '__main__':
    main()
