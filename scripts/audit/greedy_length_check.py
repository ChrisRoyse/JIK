"""Free-running length check of greedy region decoding for the deployed wide predictor, as predeclared on #30.

Written 2026-11-10 (#30 comment 6780747928) after the region probe (wide-region-probe-reference-v1, 1f3ade9e...)
measured, teacher forced, greedy region codes 665 exact against sampled 502 on 1,000 DEVELOPMENT documents.
Teacher forcing never feeds back the model's own atoms, so greedy may still loop or run long when it does.
The rule that chose sampled decoding (audit/wide_decoding_check.py, 2026-11-04) is applied unchanged: same 200
DEVELOPMENT documents (snapped-decoding-v1's list), seeds 20261104+document, 4,000-step cap, END drawn from the
stop head, each placed atom snapped (here to the deployed full pool, as the cohort snaps) before it is fed back.
  sampled  region codes and window counts drawn at temperature 1 (today's rule)
  greedy   the same draws are made (so both rules consume the generators identically), then the region codes
           are replaced by the per-level argmax of the region head
Model: the deployed w128-l2-e3 (CONT). Per rule: generated length (median, mean, p90), Spearman with the true
length, capped count, repeat rate, longest run, distinct codes per step.
Criterion (predeclared): greedy may enter a cohort iff |log(median generated / median true)| for greedy is <=
that of sampled. Repetition is reported beside it, not gated. CUDA only, under the GPU lease.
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
from audit.decoding_rule_comparison import CAP, shape
from audit.wide_decoding_check import SNAPPED, summarize
from audit.wide_exact_eval import FULL_POOL
from model.concat_prefix_stream import bind_concat
from model.native_device_transport import transfer
from text.constellation_corpus import file_sha, need

CONT = (Path('/zfs/archive/mnlm/evidence/fsv/29/wide-continue-training-v1-20261105'),
        'f8fa782ea43519030e0bfc4c635031edfdfe0ef4162e44b0f1c3a021d06ad713')


def rollout(model, prefix, request, target, seed, device, pool, greedy):
    placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
    stream = bind_concat(model.stream(), model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed); choice = torch.Generator(device=device).manual_seed(seed+7919)
    state = hidden = None; offset = 0; codes = []; depths = []
    with torch.no_grad():
        for frame in prefix:
            hidden, state = stream.step((frame,), context='greedy-check', offset=offset, state=state, detach_history=True); offset += 1
        while len(codes) < CAP:
            p = model.stop_logits(hidden, 'assembled').softmax(-1)[0, 1]
            if bool(torch.rand((), generator=choice, device=device) < p): return codes, False, depths
            forecast = model.forecast(hidden, generator=choice); code = forecast['codes']
            if greedy: code = model.region(hidden)[1]
            codes.append(code[0].cpu())
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(hidden, code, forecast['counts'], noise, target=target)[0]
            frame, depth, _ = pool.snap({n: sample[n][0].detach() for n in model.roster}, code[0], variances); depths.append(depth)
            hidden, state = stream.step((frame,), context='greedy-check', offset=offset, state=state, detach_history=True); offset += 1
    return codes, True, depths


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import PIPE, ROOT
    from audit.wide_decoding_check import wide
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.task_answer_training import extension
    from model.wide_answer_trace import load_pool
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--documents', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'GREEDY_CHECK_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(SNAPPED[0]/'report.json') == SNAPPED[1] and file_sha(CONT[0]/'report.json') == CONT[1], 'GREEDY_CHECK_PINS')
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes()); full = json.loads((CONT[0]/'report.json').read_bytes())
    docs = snapped['documents'][:a.documents] if a.documents else snapped['documents']
    gpu_ready(a.output); take_lease('30', 'greedy-length-check'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = full['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        corpus, *_ = prepare(ROOT); pool = load_pool(FULL_POOL[0], FULL_POOL[1], target.roster, device)
        truth, rows = {}, []
        with (a.output/'rows.jsonl').open('w') as f:
            for d in docs:
                item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'GREEDY_CHECK_SIDE')
                truth[d] = dict(document=d, **shape(np.asarray(item['codes']))); prefix = transfer(item['context'], device)
                for rule in ('sampled', 'greedy'):
                    t = time.perf_counter(); codes, capped, depths = rollout(model, prefix, request, target, 20261104+d, device, pool, rule == 'greedy')
                    row = dict(document=d, model='w128-l2-e3', rule=rule, capped=capped, seconds=time.perf_counter()-t, snap_depths=depths,
                               first_code_match=None if not codes or not len(item['codes']) else [int(codes[0][l] == item['codes'][0, l]) for l in range(len(codes[0]))],
                               **shape(torch.stack(codes).numpy() if codes else []))
                    rows.append(row); f.write(json.dumps(row)+'\n'); f.flush()
                print(json.dumps(dict(document=d, done=len(truth))), flush=True)
        summary = {rule: summarize([r for r in rows if r['rule'] == rule], truth) for rule in ('sampled', 'greedy')}
        t = np.array([v['length'] for v in truth.values()])
        summary['truth'] = dict(n=len(t), median=float(np.median(t)), mean=float(t.mean()), p90=float(np.percentile(t, 90)),
                                repeat_rate=float(np.mean([v['repeat_rate'] for v in truth.values() if v['length'] > 1])))
        gap = {rule: float(abs(np.log(max(summary[rule]['median'], .5)/summary['truth']['median']))) for rule in ('sampled', 'greedy')}
        result = dict(schema='greedy-length-check-v1', full=CONT[1], pool=FULL_POOL[1], snapped=SNAPPED[1], documents=docs, cap=CAP,
                      criterion='greedy allowed iff abs log median length ratio <= sampled', gap=gap,
                      greedy_allowed=bool(gap['greedy'] <= gap['sampled']), summary=summary, pool_stats=pool.stats,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/greedy_length_check.py', 'audit/wide_decoding_check.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py')},
                      rows=rows, truth=list(truth.values()), complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, report=pin, gap=gap, greedy_allowed=result['greedy_allowed'], summary=summary)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
