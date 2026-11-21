"""Free-running length check of the C1 pick scorer through the cohort's own rollout, as declared on #30.

Written 2026-11-11 after pick-scorer-v1-20261110 (f20d0b38..., #30 comment 6787173651) measured, teacher forced,
C1 671 exact against today's snap 502 on 1,000 DEVELOPMENT documents. Teacher forcing never feeds back the model's
own picks, so C1 may still change length or loop when it does (greedy region decoding did: 35% repeats).
Path: model/wide_answer_trace.rollout, the generator the cohort persists, with the deployed full snap pool and
optionally a model/wide_answer_trace.PickShift. Rule of audit/wide_decoding_check.py unchanged: snapped-decoding-v1's
200 DEVELOPMENT documents, seeds 20261104+document, CAP steps, END drawn from the stop head.
  sampled  today's sampled_snap (no shift)
  zero     a zero PickShift: must reproduce sampled exactly (every pick, region code and END; fail closed)
  c1       the trained shift of pick-scorer-v1-20261110
Model: the deployed w128-l2-e3 (CONT). Per rule: generated length (median, mean, p90), Spearman with the true length,
capped count, repeat rate, longest run, distinct codes per step, and positional exact hits (generated atom i is the
document's true atom i; reported, not gated).
Criterion (predeclared): C1 may enter a cohort iff |log(median generated / median true)| for c1 is <= that of
sampled. Repetition is reported beside it, not gated.
Cost (issue #5): per step one snap over the sampled leaf (unchanged in kind) plus one width x 768 product per sense;
3 rollouts per document. CUDA only, under the GPU lease.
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
from audit.wide_exact_eval import FULL_POOL, reference_uids
from text.constellation_corpus import file_sha, need

CONT = (Path('/zfs/archive/mnlm/evidence/fsv/29/wide-continue-training-v1-20261105'),
        'f8fa782ea43519030e0bfc4c635031edfdfe0ef4162e44b0f1c3a021d06ad713')
PICK = (Path('/zfs/archive/mnlm/evidence/fsv/30/pick-scorer-v1-20261110'),
        'f20d0b3846a99a8f58569184b463b13855bd11780f374abad445083ae9668bd4')
RULES = ('sampled', 'zero', 'c1')


def run(model, item, request, target, seed, pool, shift):
    from model.wide_answer_trace import rollout
    codes, picks, depths, ended = [], [], [], False
    for e in rollout(model, list(item['context']), request=request, target=target, context='pick-length-check', seed=seed, pool=pool, shift=shift):
        if e['kind'] == 'end': ended = True; break
        codes.append(e['codes'][0].cpu()); picks.append(int(e['history']['pool_index'])); depths.append(int(e['history']['depth']))
    need(ended or len(codes) == CAP, 'PICK_LENGTH_TERMINATION')
    return codes, picks, depths, not ended


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.wide_capacity_pilot import PIPE, ROOT
    from audit.wide_decoding_check import wide
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.task_answer_training import extension
    from model.wide_answer_trace import PickShift, load_pool
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--documents', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'PICK_LENGTH_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(SNAPPED[0]/'report.json') == SNAPPED[1] and file_sha(CONT[0]/'report.json') == CONT[1]
         and file_sha(PICK[0]/'report.json') == PICK[1], 'PICK_LENGTH_PINS')
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes()); full = json.loads((CONT[0]/'report.json').read_bytes())
    pick = json.loads((PICK[0]/'report.json').read_bytes())
    need(pick['verdict'] == 'C1_REPLACES_SNAP' and pick['full'] == CONT[1] and pick['pool'] == FULL_POOL[1] and not pick['smoke'], 'PICK_LENGTH_RUN')
    docs = snapped['documents'][:a.documents] if a.documents else snapped['documents']
    gpu_ready(a.output); take_lease('30', 'pick-length-check'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        ck = full['final_checkpoint']; model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device)
        roster, width = tuple(model.roster), model.config['width']
        shifts = dict(sampled=None, zero=PickShift.zero(roster, width, device), c1=PickShift(PICK[0]/'shift.pt', pick['shift'], roster, width, device))
        corpus, *_ = prepare(ROOT); pool = load_pool(FULL_POOL[0], FULL_POOL[1], target.roster, device)
        truth, rows = {}, []
        with (a.output/'rows.jsonl').open('w') as f:
            for d in docs:
                item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'PICK_LENGTH_SIDE')
                truth[d] = dict(document=d, **shape(np.asarray(item['codes']))); uids = np.asarray(reference_uids(corpus, d), dtype=np.int64)
                got = {}
                for rule in RULES:
                    t = time.perf_counter(); codes, picks, depths, capped = run(model, item, request, target, 20261104+d, pool, shifts[rule])
                    got[rule] = (codes, picks, capped); gen = pool.uids[np.asarray(picks, dtype=np.int64)] if picks else np.zeros(0, dtype=np.int64)
                    k = min(len(gen), len(uids))
                    row = dict(document=d, model='w128-l2-e3', rule=rule, capped=capped, seconds=time.perf_counter()-t, snap_depths=depths,
                               position_exact=int((gen[:k] == uids[:k]).sum()),
                               first_code_match=None if not codes or not len(item['codes']) else [int(codes[0][l] == item['codes'][0, l]) for l in range(len(codes[0]))],
                               **shape(torch.stack(codes).numpy() if codes else []))
                    rows.append(row); f.write(json.dumps(row)+'\n'); f.flush()
                s, z = got['sampled'], got['zero']
                need(s[1] == z[1] and s[2] == z[2] and len(s[0]) == len(z[0]) and all(bool((x == y).all()) for x, y in zip(s[0], z[0])), 'PICK_LENGTH_IDENTITY')
                print(json.dumps(dict(document=d, done=len(truth))), flush=True)
        summary = {rule: summarize([r for r in rows if r['rule'] == rule], truth) for rule in RULES}
        for rule in RULES: summary[rule]['position_exact'] = int(sum(r['position_exact'] for r in rows if r['rule'] == rule))
        t = np.array([v['length'] for v in truth.values()])
        summary['truth'] = dict(n=len(t), median=float(np.median(t)), mean=float(t.mean()), p90=float(np.percentile(t, 90)),
                                repeat_rate=float(np.mean([v['repeat_rate'] for v in truth.values() if v['length'] > 1])))
        gap = {rule: float(abs(np.log(max(summary[rule]['median'], .5)/summary['truth']['median']))) for rule in RULES}
        result = dict(schema='pick-length-check-v1', full=CONT[1], pool=FULL_POOL[1], pick=PICK[1], shift=pick['shift'], snapped=SNAPPED[1],
                      documents=docs, cap=CAP, identity='zero shift reproduced sampled on every document (picks, codes, END)',
                      criterion='c1 allowed iff abs log median length ratio <= sampled', gap=gap,
                      c1_allowed=bool(gap['c1'] <= gap['sampled']), summary=summary, pool_stats=pool.stats,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/pick_length_check.py', 'audit/wide_decoding_check.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py')},
                      rows=rows, truth=list(truth.values()), complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', result)
        print(json.dumps(dict(complete=True, report=pin, gap=gap, c1_allowed=result['c1_allowed'], summary=summary)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
