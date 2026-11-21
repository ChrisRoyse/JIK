"""Predeclared held-out teacher-forced diagnostic of the interleaved v4 checkpoints (#29).

Written 2026-11-03 before any number was read. It decides what limits the predictor
before anything is redesigned. Not a gate, nothing is admitted or promoted. For a seeded
sample of DEVELOPMENT and of TRAIN documents (same count, same seed), each checkpoint is
teacher-forced through the true document (concatenated stream, proved equal to the
reference in concat-stream-equivalence-v1) and, at every decision, records exactly the
training losses (region code CE per level, window-count CE, native energy loss) and the
END probability. Baselines and controls, all fixed here:
  region/count: uniform; TRAIN-sample unigram (add-one); copy-previous-code accuracy.
  native: the same loss with the hidden state taken from another document of the same
    split at the same answer index (shuffled-context control). Correct < shuffled means
    the context is used.
  END: constant hazard equal to the TRAIN rate (91,540 ends / 6,460,051 decisions);
    log-loss, Brier, AUC; log survival to the true end along the true path.
Train-vs-development gaps measure generalization. CUDA only, under the GPU lease.
"""
import argparse
import json
import math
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
HAZARD = 91540/6460051
SAMPLES, NOISE_SEED = 4, 20261103


def auc(scores, labels):
    s = np.asarray(scores); y = np.asarray(labels, dtype=bool)
    if y.all() or not y.any(): return None
    ranks = s.argsort().argsort()+1.
    return float((ranks[y].sum()-y.sum()*(y.sum()+1)/2)/(y.sum()*(~y).sum()))


def document(model, item, request, target, device, other):
    """Per-decision records for one document; `other` holds another document's hidden states."""
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    codes = item['codes'].to(device); counts = {n: x.to(device) for n, x in item['counts'].items()}
    gen = torch.Generator(device=device).manual_seed(NOISE_SEED+item['document'])
    stream = bind_concat(model.forecaster.predictor.stream(), model.request_projection, request)
    state = None; rows = []; hiddens = []
    with torch.no_grad():
        for position, frame in enumerate(frames):
            hidden, state = stream.step((frame,), context='heldout', offset=position, state=state, detach_history=True)
            if position < c-1: continue
            index = position-(c-1); end = index == a; hiddens.append(hidden)
            row = dict(index=index, end=end, stop={})
            for p, (_, context) in model.forecaster.contexts(hidden).items():
                row['stop'][p] = float(model.stop_logits(context, p).softmax(-1)[0, 1])
            if not end:
                noise = torch.randn(1, SAMPLES, model.forecaster.placement[model.proposals[0]].noise_width,
                                    generator=gen, device=device)
                args = (codes[index:index+1], {n: x[index:index+1] for n, x in counts.items()},
                        frames[position+1:position+2], noise)
                row['loss'] = losses(model.forecaster.losses(hidden, *args, target=target), codes[index])
                if other is not None:
                    row['shuffled'] = losses(model.forecaster.losses(other[min(index, len(other)-1)], *args,
                                                                     target=target), codes[index])
            rows.append(row)
    return rows, hiddens


def losses(value, code):
    out = {}
    for p, r in value['proposals'].items():
        d = r['discrete']
        out[p] = dict(region=[float(x) for x in d['region']], counts={n: float(x) for n, x in d['counts'].items()},
                      correct=[int(s.argmax(-1)[0] == code[l]) for l, s in enumerate(d['logits'])],
                      native=float(r['native']['loss']))
    return out


def baselines(train_items, sizes, roster):
    """Add-one unigram over the TRAIN sample's codes per level and counts per sense."""
    levels = [np.ones(s) for s in sizes]; windows = {}
    for item in train_items:
        for l in range(len(sizes)): levels[l] += np.bincount(item['codes'][:, l].numpy(), minlength=sizes[l])
        for n in roster:
            v = item['counts'][n].numpy(); windows.setdefault(n, np.ones(1))
            if v.max() >= len(windows[n]): windows[n] = np.concatenate((windows[n], np.ones(v.max()+1-len(windows[n]))))
            windows[n][:v.max()+1] += np.bincount(v, minlength=v.max()+1)
    return [np.log(x.sum())-np.log(x) for x in levels], {n: np.log(x.sum())-np.log(x) for n, x in windows.items()}


def summary(records, items, uni, roster, sizes):
    out = {}
    for p in next(r for r in records if not r['end'])['loss']:
        cont = [r for r in records if not r['end']]; shuf = [r for r in cont if 'shuffled' in r]
        stop = [(r['stop'][p], r['end']) for r in records]
        ll = [-(math.log(max(q, 1e-12)) if e else math.log(max(1-q, 1e-12))) for q, e in stop]
        base = [-(math.log(HAZARD) if e else math.log(1-HAZARD)) for _, e in stop]
        out[p] = dict(decisions=len(records), transitions=len(cont),
            region=[float(np.mean([r['loss'][p]['region'][l] for r in cont])) for l in range(len(sizes))],
            region_uniform=[math.log(s) for s in sizes],
            region_accuracy=[float(np.mean([r['loss'][p]['correct'][l] for r in cont])) for l in range(len(sizes))],
            counts={n: float(np.mean([r['loss'][p]['counts'][n] for r in cont])) for n in roster},
            native=float(np.mean([r['loss'][p]['native'] for r in cont])),
            shuffled=None if not shuf else dict(transitions=len(shuf),
                native=float(np.mean([r['shuffled'][p]['native'] for r in shuf])),
                native_correct_same_rows=float(np.mean([r['loss'][p]['native'] for r in shuf])),
                region=[float(np.mean([r['shuffled'][p]['region'][l] for r in shuf])) for l in range(len(sizes))],
                region_correct_same_rows=[float(np.mean([r['loss'][p]['region'][l] for r in shuf])) for l in range(len(sizes))]),
            stop=dict(log_loss=float(np.mean(ll)), constant_hazard_log_loss=float(np.mean(base)),
                      brier=float(np.mean([(q-e)**2 for q, e in stop])), auc=auc(*zip(*stop)),
                      mean_p_continue_rows=float(np.mean([q for q, e in stop if not e])),
                      mean_p_end_rows=float(np.mean([q for q, e in stop if e])),
                      argmax_stop_rate_continue_rows=float(np.mean([q > .5 for q, e in stop if not e])),
                      argmax_stop_rate_end_rows=float(np.mean([q > .5 for q, e in stop if e]))))
    codes = np.concatenate([i['codes'].numpy() for i in items])
    out['_baselines'] = dict(
        region_unigram=[float(np.mean(uni[0][l][codes[:, l]])) for l in range(len(sizes))],
        copy_previous_accuracy=[float(np.mean(np.concatenate([(i['codes'][1:, l] == i['codes'][:-1, l]).numpy()
                                for i in items if len(i['codes']) > 1]))) for l in range(len(sizes))],
        counts_unigram={n: float(np.mean(uni[1][n][np.minimum(np.concatenate([i['counts'][n].numpy() for i in items]),
                        len(uni[1][n])-1)])) for n in roster})
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--documents', type=int, default=300)
    p.add_argument('--seed', type=int, default=20261103)
    a = p.parse_args(); need(not a.output.exists(), 'HELDOUT_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    gpu_ready(a.output); take_lease('29', 'heldout-teacher-forced'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        loaded = {n: EvaluationCheckpoint(r['reference']['path'], r['reference'], r['metadata'], runtime, target,
                                          target_pin, device=device) for n, r in m['checkpoints'].items()}
        corpus, *_ = prepare(ROOT); rows = corpus.rows; rng = np.random.default_rng(a.seed); chosen = {}
        for side in ('train', 'development'):
            pool = np.flatnonzero(rows['side'] == SIDES.index(side))
            chosen[side] = sorted(map(int, rng.choice(pool, size=a.documents, replace=False)))
        items = {s: [corpus.example(d, fitting=False) for d in docs] for s, docs in chosen.items()}
        need(all(i['side'] == s for s, v in items.items() for i, _, _ in v), 'HELDOUT_SIDE')
        model0 = next(iter(loaded.values())).model; roster = tuple(model0.roster); sizes = tuple(model0.forecaster.sizes)
        uni = baselines([i for i, _, _ in items['train']], sizes, roster)
        result = dict(schema='heldout-teacher-forced-v1', documents=chosen, seed=a.seed, samples=SAMPLES,
                      constant_hazard=HAZARD, request=file_sha(PIPE/'request.json'),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/heldout_teacher_forced.py', 'model/concat_prefix_stream.py')}, results={})
        with (a.output/'rows.jsonl').open('w') as f:
            for arch, ck in loaded.items():
                model = ck.model; model.eval()
                for side, values in items.items():
                    records = []; previous = None; t = time.perf_counter()
                    for item, request, _ in values:
                        rec, hiddens = document(model, item, request, target, device, previous)
                        previous = hiddens; records += rec
                        f.write(json.dumps(dict(architecture=arch, side=side, document=item['document'], rows=rec))+'\n')
                    s = summary(records, [i for i, _, _ in values], uni, roster, sizes)
                    s['seconds'] = time.perf_counter()-t; result['results'].setdefault(arch, {})[side] = s
                    print(json.dumps(dict(architecture=arch, side=side, seconds=s['seconds'])), flush=True)
        result.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, seconds=result['seconds'])))
    finally:
        release_lease()


if __name__ == '__main__':
    main()
