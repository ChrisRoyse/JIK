"""Predeclared free-running decoding check of the wide answer predictors (#29).

Written 2026-11-04 while wide-full-training-v1 was training, before any rollout of a wide
model was read. Same 200 DEVELOPMENT documents, seeds, 4,000-step cap and rules as
snapped-decoding-v1 (report 27c7bf4a...), whose v4 rows are the comparison:
  sampled       END, region codes and window counts drawn from the model's own
                probabilities at temperature 1 (decoding-rule-comparison-v1 rule).
  sampled_snap  the same, each placed atom replaced before it enters the history by the
                nearest real TRAIN atom in the sampled region (snapped-decoding-v1 pool:
                2,000 TRAIN documents, pool seed 20261105, same distance).
Models: w128-l2 from wide-full-training-v1 (all TRAIN documents) and the pilot's w128-l2
(20,000 updates), each pinned by its report. Per rule and model: generated length
(median, mean, p90) against the true continuation, Spearman correlation of generated and
true length, repeat rate, longest run, distinct codes per step, capped count, first-step
code match per level. Not a gate; it fixes the decoding rule for the full evaluation by this
predeclared criterion: for w128-full, sampled_snap is chosen iff its |log(median generated
length / median true length)| is strictly smaller than sampled's; otherwise sampled (the
emitted atoms are composed under both rules; snapping changes only the fed-back history).
CUDA only, under the GPU lease.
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
from audit.decoding_rule_comparison import CAP, PIPE, ROOT, shape
from audit.legal_complete_answer_consumer import prepare
from audit.snapped_decoding import Pool, rollout
from audit.wide_capacity_pilot import ARMS, SEED
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from model.wide_answer_predictor import WideAnswerModel
from text.constellation_corpus import file_sha, need

SNAPPED = (ROOT/'snapped-decoding-v1-20261104', '27c7bf4a14f88fb816923e3a4b92d882b23aa345848ca9fe43a2f0e57e4405b8')
PILOT = (ROOT/'wide-capacity-pilot-v2-20261104', '33b7ede707190879d2b1d3091e829ed4451f63e3f03825afb9cc6bae9032f8fd')
ARM = next(a for a in ARMS if a['name'] == 'w128-l2')


def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def summarize(rows, truth):
    length = np.array([r['length'] for r in rows]); true = np.array([truth[r['document']]['length'] for r in rows])
    first = [r['first_code_match'] for r in rows if r['first_code_match'] is not None]
    return dict(n=len(rows), median=float(np.median(length)), mean=float(length.mean()), p90=float(np.percentile(length, 90)),
                spearman_true_length=spearman(length, true), capped=sum(r['capped'] for r in rows),
                repeat_rate=float(np.mean([r['repeat_rate'] for r in rows if r['length'] > 1] or [0.])),
                longest_run=float(np.mean([r['longest_run'] for r in rows if r['length']] or [0.])),
                distinct_per_step=float(np.mean([r['distinct_per_step'] for r in rows if r['length']] or [0.])),
                first_code_match=[float(np.mean([f[l] for f in first])) for l in range(len(first[0]))] if first else None)


def wide(path, pin, target, target_pin, device):
    need(file_sha(path) == pin, 'WIDE_DECODE_CHECKPOINT_PIN')
    saved = torch.load(path, map_location='cpu', weights_only=False)
    state = saved['model'] if 'model' in saved else saved['state']
    arm = saved.get('pins', {}).get('arm') or saved.get('arm') or ARM  # scaled checkpoints carry their shape
    need(all(type(arm.get(k)) is int for k in ('width', 'heads', 'layers')), 'WIDE_DECODE_ARM')
    model = WideAnswerModel(target, target_pin=target_pin, width=arm['width'], heads=arm['heads'], layers=arm['layers'],
                            seed=SEED).to(device)
    model.load_state_dict(state, strict=True); model.eval().requires_grad_(False); return model


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--full', type=Path, required=True,
                   help='wide-full-training-v1 output directory')
    p.add_argument('--full-pin', required=True, help='sha256 of its report.json'); p.add_argument('--documents', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'WIDE_DECODE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(SNAPPED[0]/'report.json') == SNAPPED[1], 'WIDE_DECODE_SNAPPED_PIN')
    need(file_sha(PILOT[0]/'report.json') == PILOT[1], 'WIDE_DECODE_PILOT_PIN')
    need(file_sha(a.full/'report.json') == a.full_pin, 'WIDE_DECODE_FULL_PIN')
    snapped = json.loads((SNAPPED[0]/'report.json').read_bytes()); pilot = json.loads((PILOT[0]/'report.json').read_bytes())
    full = json.loads((a.full/'report.json').read_bytes()); need(full['complete'] and full['full_epoch'], 'WIDE_DECODE_FULL_INCOMPLETE')
    docs = snapped['documents'][:a.documents] if a.documents else snapped['documents']
    gpu_ready(a.output); take_lease('29', 'wide-decoding-check'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        need(file_sha(PIPE/'request.json') == snapped['request'], 'WIDE_DECODE_REQUEST_CHANGED')
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        models = {'w128-full': wide(Path(full['final_checkpoint']['path']), full['final_checkpoint']['sha256'],
                                    target, target_pin, device),
                  'w128-pilot': wide(PILOT[0]/'w128-l2.pt', pilot['results']['w128-l2']['checkpoint'], target, target_pin, device)}
        corpus, *_ = prepare(ROOT); roster = tuple(target.roster)
        need(snapped['pool_seed'] == 20261105, 'WIDE_DECODE_POOL_SEED')
        pool = Pool(corpus, snapped['pool_documents'], roster, device); need(pool.census == snapped['pool'], 'WIDE_DECODE_POOL')
        truth = {}; rows = []
        with (a.output/'rows.jsonl').open('w') as f:
            for d in docs:
                item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'WIDE_DECODE_SIDE')
                truth[d] = dict(document=d, **shape(item['codes'].numpy())); prefix = transfer(item['context'], device)
                for name, model in models.items():
                    for rule, use in (('sampled', None), ('sampled_snap', pool)):
                        t = time.perf_counter()
                        codes, capped, depths, _ = rollout(model, prefix, request, target, 'assembled', 20261104+d, device, use)
                        row = dict(document=d, model=name, rule=rule, capped=capped, seconds=time.perf_counter()-t,
                                   snap_depths=depths, first_code_match=None if not codes or not len(item['codes']) else
                                   [int(codes[0][l] == item['codes'][0, l]) for l in range(len(codes[0]))],
                                   **shape(torch.stack(codes).numpy() if codes else []))
                        rows.append(row); f.write(json.dumps(row)+'\n'); f.flush()
                print(json.dumps(dict(document=d, done=len(truth))), flush=True)
        prior = [dict(r, model='v4-'+r['architecture']+('' if r['proposal'] == 'assembled' else ':'+r['proposal'])) for r in snapped['rows'] if r['document'] in truth]
        summary = {}
        for name in (*models, *sorted({r['model'] for r in prior})):
            for rule in ('sampled', 'sampled_snap'):
                sel = [r for r in rows+prior if r['model'] == name and r['rule'] == rule]
                if sel: summary[f'{name}/{rule}'] = summarize(sel, truth)
        t = np.array([v['length'] for v in truth.values()])
        summary['truth'] = dict(n=len(t), median=float(np.median(t)), mean=float(t.mean()), p90=float(np.percentile(t, 90)),
                                repeat_rate=float(np.mean([v['repeat_rate'] for v in truth.values() if v['length'] > 1])))
        gap = lambda rule: abs(np.log(max(summary[f'w128-full/{rule}']['median'], .5)/summary['truth']['median']))
        recommended = 'sampled_snap' if gap('sampled_snap') < gap('sampled') else 'sampled'
        result = dict(schema='wide-decoding-check-v1', recommended=recommended,
                      criterion='abs log median length ratio, w128-full; ties -> sampled', documents=docs, cap=CAP, snapped=SNAPPED[1], pilot=PILOT[1], full=a.full_pin,
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/wide_decoding_check.py', 'audit/snapped_decoding.py', 'model/wide_answer_predictor.py')},
                      summary=summary, rows=rows, truth=list(truth.values()), complete=True,
                      seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, summary=summary)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
