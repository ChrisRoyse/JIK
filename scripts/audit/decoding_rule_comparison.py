"""Predeclared comparison of greedy and ancestral decoding on held-out documents (#29).

Written 2026-11-03 before any rollout under this script was read. The v4 generator picks
the region code and window count by argmax and stops by argmax, so the only randomness is
the placement noise. A distribution trained by maximum likelihood is a distribution; argmax
decoding of it is known to fall into repetitive loops (Holtzman et al. 2020) and need not
terminate (Welleck et al. 2020). Rules, fixed here:
  greedy   argmax region code per level, argmax window count, END iff P(end) > 0.5 (v4 rule).
  sampled  region code per level, window count and END each drawn from the model's own
           probabilities at temperature 1, no truncation, from a seeded per-trajectory RNG.
Both use the concatenated stream (concat-stream-equivalence-v1) and a 4,000-step
observation cap (a capped trajectory is reported as capped, never as ended). The same
DEVELOPMENT documents are scored against their true continuation on: length; repeat rate
(steps whose full code tuple equals the previous step's); longest identical run; distinct
code tuples per step; first-step code match per level. Not a gate; it decides the
evaluation protocol. CUDA only, under the GPU lease.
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
from audit.complete_answer_device_cohort import gpu_ready, validate
from audit.complete_answer_evaluation import artifact
from audit.legal_complete_answer_consumer import prepare
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.complete_answer_evaluation import EvaluationCheckpoint
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from text.constellation_corpus import file_sha, need

ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
PIPE = ROOT/'interleaved-pipeline-v4-20261031/evaluation/full'
CAP = 4000


def shape(codes):
    """Repetition statistics of an (n, levels) code-tuple sequence."""
    n = len(codes)
    if n == 0: return dict(length=0, repeat_rate=None, longest_run=0, distinct_per_step=None)
    tuples = [tuple(map(int, c)) for c in codes]; run = best = 1
    for a, b in zip(tuples, tuples[1:]):
        run = run+1 if a == b else 1; best = max(best, run)
    return dict(length=n, repeat_rate=None if n < 2 else sum(a == b for a, b in zip(tuples, tuples[1:]))/(n-1),
                longest_run=best, distinct_per_step=len(set(tuples))/n)


def rollout(model, prefix, request, target, proposal, rule, seed, device):
    placement = model.forecaster.placement[proposal]; placement.check_target(target)
    original, select, readout = model._stream(proposal)
    stream = bind_concat(original, model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    choice = torch.Generator(device=device).manual_seed(seed+7919) if rule == 'sampled' else None
    state = hidden = None; offset = 0; codes = []
    with torch.no_grad():
        for frame in prefix:
            hidden, state = stream.step((select(frame),), context='decoding', offset=offset, state=state, detach_history=True)
            offset += 1
        while len(codes) < CAP:
            head, value = readout(hidden); p = model.stop_logits(value, proposal).softmax(-1)[0, 1]
            ended = bool(p > .5) if rule == 'greedy' else bool(torch.rand((), generator=choice, device=device) < p)
            if ended: return codes, False
            forecast = head.forecast(value, generator=choice)
            codes.append(forecast['codes'][0].cpu())
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(value, forecast['codes'], forecast['counts'], noise, target=target)[0]
            frame = {n: sample[n][0].detach() for n in model.roster}
            hidden, state = stream.step((select(frame),), context='decoding', offset=offset, state=state, detach_history=True)
            offset += 1
    return codes, True


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--documents', type=int, default=200)
    p.add_argument('--seed', type=int, default=20261104)
    a = p.parse_args(); need(not a.output.exists(), 'DECODING_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    gpu_ready(a.output); take_lease('29', 'decoding-rule-comparison'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        loaded = {n: EvaluationCheckpoint(r['reference']['path'], r['reference'], r['metadata'], runtime, target,
                                          target_pin, device=device) for n, r in m['checkpoints'].items()}
        corpus, *_ = prepare(ROOT); rng = np.random.default_rng(a.seed)
        pool = np.flatnonzero(corpus.rows['side'] == SIDES.index('development'))
        chosen = sorted(map(int, rng.choice(pool, size=a.documents, replace=False)))
        result = dict(schema='decoding-rule-comparison-v1', documents=chosen, seed=a.seed, cap=CAP,
                      request=file_sha(PIPE/'request.json'),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/decoding_rule_comparison.py', 'model/concat_prefix_stream.py')}, truth=[], rows=[])
        with (a.output/'rows.jsonl').open('w') as f:
            for d in chosen:
                item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'DECODING_SIDE')
                prefix = transfer(item['context'], device)
                truth = dict(document=d, **shape(item['codes'].numpy())); result['truth'].append(truth)
                for arch, ck in loaded.items():
                    model = ck.model; model.eval()
                    for proposal in model.proposals:
                        for rule in ('sampled', 'greedy'):
                            t = time.perf_counter()
                            codes, capped = rollout(model, prefix, request, target, proposal, rule, 20261104+d, device)
                            first = None if not codes or not len(item['codes']) else \
                                [int(codes[0][l] == item['codes'][0, l]) for l in range(len(codes[0]))]
                            row = dict(document=d, architecture=arch, proposal=proposal, rule=rule, capped=capped,
                                       first_code_match=first, seconds=time.perf_counter()-t,
                                       **shape(torch.stack(codes).numpy() if codes else []))
                            result['rows'].append(row); f.write(json.dumps(row)+'\n'); f.flush()
                print(json.dumps(dict(document=d, done=len(result['truth']))), flush=True)
        result.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, seconds=result['seconds'])))
    finally:
        release_lease()


if __name__ == '__main__':
    main()
