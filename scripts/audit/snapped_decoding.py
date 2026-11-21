"""Predeclared test: does keeping generated history on real meanings fix early termination? (#29)

Written 2026-11-03 after decoding-rule-comparison-v1 and before any snapped rollout was
read. That run measured that sampled decoding matches the true repeat rate but ends at a
median of 2-4 atoms against 16 for the true continuation, while the END head separates
true ends from continuations on real atoms (AUC 0.93-0.985, heldout-teacher-forced-v1).
Hypothesis: generated atoms are off the manifold of real constellations (exposure bias).

Rules on the same 200 DEVELOPMENT documents and seeds as decoding-rule-comparison-v1:
  sampled       exactly that run's sampled rule (rerun as a determinism control: lengths
                must equal the persisted rows, or the run fails closed).
  sampled_snap  the same, but each placed sample is replaced, before it enters the
                history, by the nearest real TRAIN atom in the sampled region: same full
                code tuple, else same first two levels, else same first level. Distance is
                the energy loss's per-sense normalisation, sum_n |x_n-y_n|^2/(768 var_n).
The pool is the answer atoms of POOL seeded TRAIN documents with one window per sense
(the window-count head is ~always 1; the dropped fraction is reported). A snapped atom is
a retrieved real meaning, not a composed one (paper 5.9). Not a gate. CUDA, GPU lease.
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
from claims.process_conditions import write_committed
from lenscommon import take_lease, release_lease
from model.complete_answer_evaluation import EvaluationCheckpoint
from model.concat_prefix_stream import bind_concat
from model.legal_complete_answer_plan import SIDES
from model.native_device_transport import transfer
from model.task_answer_training import extension
from text.constellation_corpus import file_sha, need

PRIOR = ROOT/'decoding-rule-comparison-v1-20261104'
PRIOR_PIN = 'aba2428ada4961d1683cd964484828194a438f3cbdb1455eb3bc35f95318ef53'


class Pool:
    def __init__(self, corpus, documents, roster, device):
        values = {n: [] for n in roster}; codes = []; kept = dropped = 0
        for d in documents:
            item, _, _ = corpus.example(d, fitting=False); need(item['side'] == 'train', 'SNAP_POOL_SIDE')
            for index, frame in enumerate(item['answers']):
                if any(len(frame[n]) != 1 for n in roster): dropped += 1; continue
                for n in roster: values[n].append(frame[n][0])
                codes.append(item['codes'][index]); kept += 1
        self.x = {n: torch.stack(v).to(device) for n, v in values.items()}
        self.codes = torch.stack(codes).to(device); self.roster = roster
        self.census = dict(documents=len(documents), atoms=kept, dropped_multiwindow=dropped)

    def snap(self, sample, code, variances):
        """Nearest pool atom within the deepest non-empty prefix of the sampled code tuple."""
        for depth in range(len(code), 0, -1):
            mask = (self.codes[:, :depth] == code[None, :depth]).all(1)
            if bool(mask.any()): break
        else:
            raise ValueError('SNAP_EMPTY_REGION')
        index = mask.nonzero()[:, 0]; distance = 0.
        for n in self.roster:
            x = sample[n].mean(0)  # a placed multi-window sample is compared by its window mean
            distance = distance+((self.x[n][index]-x[None])**2).sum(1)/(x.numel()*float(variances[n]))
        best = int(index[distance.argmin()])
        return {n: self.x[n][best:best+1] for n in self.roster}, depth, best


def rollout(model, prefix, request, target, proposal, seed, device, pool):
    placement = model.forecaster.placement[proposal]; placement.check_target(target)
    original, select, readout = model._stream(proposal); variances = placement.variances()
    stream = bind_concat(original, model.request_projection, request)
    noise_rng = torch.Generator(device=device).manual_seed(seed)
    choice = torch.Generator(device=device).manual_seed(seed+7919)
    state = hidden = None; offset = 0; codes = []; depths = []; picks = []
    with torch.no_grad():
        for frame in prefix:
            hidden, state = stream.step((select(frame),), context='snapped', offset=offset, state=state, detach_history=True)
            offset += 1
        while len(codes) < CAP:
            head, value = readout(hidden); p = model.stop_logits(value, proposal).softmax(-1)[0, 1]
            if bool(torch.rand((), generator=choice, device=device) < p): return codes, False, depths, picks
            forecast = head.forecast(value, generator=choice)
            codes.append(forecast['codes'][0].cpu())
            noise = torch.randn(1, 1, placement.noise_width, generator=noise_rng, device=device)
            sample = placement(value, forecast['codes'], forecast['counts'], noise, target=target)[0]
            frame = {n: sample[n][0].detach() for n in model.roster}
            if pool is not None:
                frame, depth, pick = pool.snap(frame, forecast['codes'][0], variances); depths.append(depth); picks.append(pick)
            hidden, state = stream.step((select(frame),), context='snapped', offset=offset, state=state, detach_history=True)
            offset += 1
    return codes, True, depths, picks


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True); p.add_argument('--pool', type=int, default=2000)
    p.add_argument('--pool-seed', type=int, default=20261105)
    a = p.parse_args(); need(not a.output.exists(), 'SNAP_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(PRIOR/'report.json') == PRIOR_PIN, 'SNAP_PRIOR_PIN'); prior = json.loads((PRIOR/'report.json').read_bytes())
    sampled = {(r['document'], r['architecture'], r['proposal']): r['length'] for r in prior['rows'] if r['rule'] == 'sampled'}
    gpu_ready(a.output); take_lease('29', 'snapped-decoding'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        need(file_sha(PIPE/'request.json') == prior['request'], 'SNAP_REQUEST_CHANGED')
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        loaded = {n: EvaluationCheckpoint(r['reference']['path'], r['reference'], r['metadata'], runtime, target,
                                          target_pin, device=device) for n, r in m['checkpoints'].items()}
        corpus, *_ = prepare(ROOT); roster = tuple(next(iter(loaded.values())).model.roster)
        train = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
        pool_docs = sorted(map(int, np.random.default_rng(a.pool_seed).choice(train, size=a.pool, replace=False)))
        pool = Pool(corpus, pool_docs, roster, device)
        result = dict(schema='snapped-decoding-v1', prior=PRIOR_PIN, documents=prior['documents'], pool=pool.census,
                      pool_documents=pool_docs, pool_seed=a.pool_seed, cap=CAP, request=prior['request'],
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/snapped_decoding.py', 'audit/decoding_rule_comparison.py', 'model/concat_prefix_stream.py')},
                      rows=[])
        print(json.dumps(dict(pool=pool.census)), flush=True)
        with (a.output/'rows.jsonl').open('w') as f:
            for d in prior['documents']:
                item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'SNAP_SIDE')
                prefix = transfer(item['context'], device)
                for arch, ck in loaded.items():
                    model = ck.model; model.eval()
                    for proposal in model.proposals:
                        for rule, use in (('sampled', None), ('sampled_snap', pool)):
                            t = time.perf_counter()
                            codes, capped, depths, picks = rollout(model, prefix, request, target, proposal, 20261104+d, device, use)
                            if rule == 'sampled':
                                need(len(codes) == sampled[(d, arch, proposal)], 'SNAP_SAMPLED_NOT_REPRODUCED')
                            row = dict(document=d, architecture=arch, proposal=proposal, rule=rule, capped=capped,
                                       seconds=time.perf_counter()-t, snap_depths=depths, snap_atoms=picks,
                                       first_code_match=None if not codes or not len(item['codes']) else
                                       [int(codes[0][l] == item['codes'][0, l]) for l in range(len(codes[0]))],
                                       **shape(torch.stack(codes).numpy() if codes else []))
                            result['rows'].append(row); f.write(json.dumps(row)+'\n'); f.flush()
                print(json.dumps(dict(document=d)), flush=True)
        result.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True, seconds=result['seconds'])))
    finally:
        release_lease()


if __name__ == '__main__':
    main()
