"""Predeclared equivalence proof: concatenated-history stream vs the per-step-block reference (#29).

Written 2026-11-03 before any comparison was run. Gates (all must hold; thresholds fixed here):
  A  doc 5796 (3,210 atoms, the largest TRAIN document), teacher-forced through every
     stream of all three architectures (shared, own_slot, and each whole_proposals proposal),
     reference NativePrefixStream binding vs model/concat_prefix_stream.bind_concat:
     max |d hidden| <= 1e-4, max |d stop logits| <= 1e-4, identical stop decision at every position.
  C  golden CUDA trajectories persisted by the paused full cohort (cases 0..CASES-1, all 24
     trajectories each): replay each one teacher-forced through the concatenated stream with the
     same per-trajectory RNG; at every event the stop decision, region codes and window counts are
     identical, and |d stop logits| <= 1e-4 and |d slots| <= 1e-4. Cases 0..1 are also replayed
     through the reference stream (trajectories of <= 400 events; longer ones cost O(n^2) there), which measures the determinism floor of the stored bytes.
  D  speed, reported (not gated): concatenated-stream seconds per step at the first and last
     hundred steps of doc 5796, and A's reference/concat wall time.
Fails closed on the first violated gate. CUDA only; takes the GPU lease after a physical check.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import torch
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from claims.process_conditions import write_committed
from model import answer_full_history as learner
from model.native_population_training import fingerprint
from model.native_request_input import NativeRequest
from lenscommon import take_lease, release_lease
from model.complete_answer_evaluation import ARCHITECTURES, EvaluationCheckpoint, public_inputs
from model.complete_answer_trace import replay
from model.concat_prefix_stream import bind_concat
from model.legal_answer_public_pack import PublicPack
from model.native_device_transport import transfer
from model.native_request_stream import bind
from model.task_answer_training import extension
from text.constellation_corpus import file_sha, need

TOL = 1e-4
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
PIPE = ROOT/'interleaved-pipeline-v4-20261031/evaluation/full'


CONSUMER = (('legal-complete-answer-consumer-v2-20261024', '5ea64522dde1aa415c84bcacdac263c36f15e8177f5b48dfaf37c9e44be65ea2'),
            ('legal-complete-answer-consumer-cold-v2-20261024', 'c2b6c3534393239073db8e81e852f7ddc4e6deab8e1e067f37b9415632491268'))


def long_item(root, document):
    """audit/recomputed_answer_training.long_item, copied: that module hides CUDA at import."""
    reports = []
    for name, pin in CONSUMER:
        path = root/name/'report.json'; need(file_sha(path) == pin, 'CONCAT_EQUIVALENCE_CONSUMER_PIN')
        reports.append(json.loads(path.read_bytes()))
    first, cold = reports
    need(first['complete'] and cold['complete'] and cold['previous_pin'] == CONSUMER[0][1]
         and first['rows'] == cold['rows'] and first['binding'] == cold['binding'], 'CONCAT_EQUIVALENCE_CONSUMER_COLD')
    name = f'document-{document}.pt'; values = []
    for (directory, _), report in zip(CONSUMER, reports):
        path = root/directory/name; need(file_sha(path) == report['files'][name], 'CONCAT_EQUIVALENCE_ITEM_PIN')
        values.append(torch.load(path, map_location='cpu', weights_only=True))
    need(fingerprint(values[0]) == fingerprint(values[1]), 'CONCAT_EQUIVALENCE_ITEM_COLD')
    value = values[0]; item = value['item']; request = NativeRequest(value['descriptor'])
    learner.check(item)
    need(request.pin == item['provenance']['request'] and torch.equal(request.features, value['features']),
         'CONCAT_EQUIVALENCE_ITEM_REQUEST')
    return item, request


def fail(ok, code, detail=None):
    if not ok: raise ValueError('CONCAT_EQUIVALENCE_'+code+('' if detail is None else ': '+json.dumps(detail)))


def streams_of(model):
    return [(p, p) for p in model.proposals]


def teacher_forced(model, frames, request, proposal, binder):
    """Hidden and stop logits at every position, feeding the given frames."""
    original, select, readout = model._stream(proposal)
    stream = binder(original, model.request_projection, request); state = None; hiddens = []; logits = []; times = []
    with torch.no_grad():
        for offset, frame in enumerate(frames):
            tick = time.perf_counter()
            hidden, state = stream.step((select(frame),), context='equivalence', offset=offset, state=state, detach_history=True)
            _, value = readout(hidden); logits.append(model.stop_logits(value, proposal).detach().cpu())
            hiddens.append(hidden.detach().cpu()); times.append(time.perf_counter()-tick)
    return hiddens, logits, times


def gate_a(loaded, device):
    item, request = long_item(ROOT, 5796)
    frames = transfer((*item['context'], *item['answers']), device); rows = []
    for arch in ARCHITECTURES:
        model = loaded[arch].model
        for proposal, _ in streams_of(model):
            t = time.perf_counter(); rh, rl, _ = teacher_forced(model, frames, request, proposal, bind); ref_s = time.perf_counter()-t
            t = time.perf_counter(); ch, cl, ct = teacher_forced(model, frames, request, proposal, bind_concat); cat_s = time.perf_counter()-t
            dh = max(float((a-b).abs().max()) for a, b in zip(rh, ch)); dl = max(float((a-b).abs().max()) for a, b in zip(rl, cl))
            flips = [i for i, (a, b) in enumerate(zip(rl, cl)) if int(a.argmax(-1)) != int(b.argmax(-1))]
            row = dict(architecture=arch, proposal=proposal, positions=len(frames), max_hidden=dh, max_stop=dl, flips=flips,
                       reference_seconds=ref_s, concat_seconds=cat_s,
                       concat_step_seconds_first100=sum(ct[:100])/100, concat_step_seconds_last100=sum(ct[-100:])/100)
            rows.append(row); print(json.dumps(row), flush=True)
            fail(dh <= TOL and dl <= TOL and not flips, 'A', row)
    return dict(document=5796, atoms=len(frames), rows=rows)


def golden(model, frames, request, proposal, seed, events, binder, device):
    placement = model.forecaster.placement[proposal]; original, select, readout = model._stream(proposal)
    stream = binder(original, model.request_projection, request); state = None; offset = 0
    rng = torch.Generator(device=device).manual_seed(seed); worst = dict(stop=0., slots=0.); mismatch = None
    with torch.no_grad():
        for frame in frames:
            hidden, state = stream.step((select(frame),), context='golden', offset=offset, state=state, detach_history=True); offset += 1
        for i, event in enumerate(events):
            head, value = readout(hidden); logits = model.stop_logits(value, proposal).detach().cpu()
            worst['stop'] = max(worst['stop'], float((logits-event['stop_logits']).abs().max()))
            ended = bool(logits.argmax(-1).item())
            if ended != (event['kind'] == 'end'): mismatch = dict(step=i, kind='stop'); break
            if ended: break
            forecast = head.forecast(value)
            if not torch.equal(forecast['codes'].cpu(), event['codes']): mismatch = dict(step=i, kind='codes'); break
            if any(not torch.equal(forecast['counts'][n].cpu(), event['counts'][n]) for n in model.roster):
                mismatch = dict(step=i, kind='counts'); break
            noise = torch.randn(1, 1, placement.noise_width, generator=rng, device=device)
            sample = placement(value, forecast['codes'], forecast['counts'], noise, target=TARGET)[0]
            worst['slots'] = max(worst['slots'], max(float((sample[n][0].cpu()-event['slots'][n]).abs().max()) for n in model.roster))
            stored = {n: event['slots'][n].to(device) for n in model.roster}
            hidden, state = stream.step((select(stored),), context='golden', offset=offset, state=state, detach_history=True); offset += 1
    return dict(events=len(events), mismatch=mismatch, **worst)


def gate_c(loaded, cases, pack, device, reference_cases):
    rows = []
    for row in cases:
        public = pack.load(row['public']); contexts, _ = public_inputs(public, tuple(TARGET.roster))
        case = PIPE/'worker/run'/f"case-{row['ordinal']:06d}"; c = json.loads((case/'case.json').read_bytes())
        g = case/c['generation']['path']; report = json.loads((g/'report.json').read_bytes())
        need(file_sha(g/'report.json') == c['generation']['pin'], 'CONCAT_EQUIVALENCE_GOLDEN_PIN')
        for trace in report['traces']:
            events = list(replay(g/trace['path'], trace['pin'])); model = loaded[trace['architecture']].model
            frames, request = contexts[trace['mode']]; frames = transfer(frames, device)
            binders = [('concat', bind_concat)] + ([('reference', bind)] if row['ordinal'] in reference_cases and len(events) <= 400 else [])
            for label, binder in binders:
                t = time.perf_counter(); r = golden(model, frames, request, trace['proposal'], row['seed'], events, binder, device)
                r.update(case=row['ordinal'], stream=label, architecture=trace['architecture'], mode=trace['mode'],
                         proposal=trace['proposal'], seconds=time.perf_counter()-t); rows.append(r)
                print(json.dumps(r), flush=True)
                fail(r['mismatch'] is None and r['stop'] <= TOL and r['slots'] <= TOL, 'C', r)
    return rows


def main():
    global TARGET
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--cases', type=int, default=10)
    p.add_argument('--skip-a', action='store_true')
    a = p.parse_args(); need(not a.output.exists(), 'CONCAT_EQUIVALENCE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    gpu_ready(a.output); take_lease('29', 'concat-stream-equivalence'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device)
        TARGET, _ = extension(runtime); TARGET.to(device)
        loaded = {n: EvaluationCheckpoint(r['reference']['path'], r['reference'], r['metadata'], runtime, TARGET, target_pin,
                                          device=device) for n, r in m['checkpoints'].items()}
        pack = PublicPack(m['pack']['path'], m['pack']['pin'])
        result = dict(schema='concat-stream-equivalence-v1', tolerance=TOL, code={n: file_sha(Path(__file__).resolve().parents[1]/n)
                      for n in ('audit/concat_stream_equivalence.py', 'model/concat_prefix_stream.py', 'model/concat_requested_rollout.py',
                                'model/native_prefix_stream.py', 'model/native_requested_answer.py')},
                      request=file_sha(PIPE/'request.json'))
        result['A'] = None if a.skip_a else gate_a(loaded, device)
        result['C'] = gate_c(loaded, pack.cases[:a.cases], pack, device, reference_cases={0, 1})
        result.update(complete=True, passed=dict(A=not a.skip_a, C=True), seconds=time.perf_counter()-began,
                      acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, seconds=result['seconds'])))
    finally:
        release_lease()


if __name__ == '__main__':
    main()
