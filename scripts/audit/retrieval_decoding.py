"""Context-weighted retrieval placement inside generation, and its predeclared gate (#29).

Written 2026-11-05 after retrieval-placement-pilot-v1 (report 104fef83...) measured, teacher
forced on 38,500 held-out transitions, that its trained scorer's categorical distribution over
real TRAIN atoms of the true region (exact expected energy 1.1540) beats the uniform region
sampler (1.1848), the w128-full placement (1.2167) and its own shuffled-context control (1.2000).
Retriever: the frozen scorer of that pilot (pinned scorer.pt) over the same candidate sets
(snap pool atoms of the deepest non-empty prefix of the region code, capped at CAP by the same
code-seeded subset). In generation (model/wide_answer_trace, decoding sampled_retrieval) one
atom is drawn from the scorer's softmax with the rollout's own seeded generator; it is both the
emitted slots and the atom fed back. Nothing is trained here.

Gate (this script, fail closed, CUDA, under the lease), before any cohort uses the retriever:
  0 pins: the pilot report, its scorer.pt sha256 and the snap pool are the pinned ones.
  1 candidates: on doc 5796 (3,210 atoms) the first 256 answer codes give exactly the candidate
    indices of retrieval_placement_pilot.Candidates.
  2 weights: on those transitions the retriever's softmax equals that of an independently loaded
    pilot scorer (Retrieval constructed as in the pilot, scorer.pt loaded) on the pilot's candidates
    (max abs 0).
  3 determinism: two sampled_retrieval rollouts of one development document with one seed emit
    identical event streams; the emitted slots of every event are a pool atom of the drawn index.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import torch
from text.constellation_corpus import file_sha, need

PILOT = (Path('/zfs/archive/mnlm/evidence/fsv/29/retrieval-placement-pilot-v1-20261105-r2'),
         '104fef83bf2b11c16b0b6eb49a38e9c6e85d5a0701097e38c7d9786072a86352')


class Retriever:
    """Frozen pilot scorer over pinned region candidates; pick() draws one real pool atom."""
    def __init__(self, report_dir, report_pin, target, pool, width, device):
        from audit.retrieval_placement_pilot import Retrieval
        need(file_sha(report_dir/'report.json') == report_pin, 'RETRIEVER_REPORT_PIN')
        report = json.loads((report_dir/'report.json').read_bytes())
        need(report['complete'] and report['schema'] == 'retrieval-placement-pilot-v1' and report['pool'] == pool_report_pin(),
             'RETRIEVER_REPORT')
        path = report_dir/'scorer.pt'; need(file_sha(path) == report['scorer'], 'RETRIEVER_SCORER_PIN')
        self.pool, self.roster, self.pin, self.cache = pool, tuple(pool.roster), report['scorer'], {}
        rng = torch.random.get_rng_state()  # Retrieval seeds the global generator in its constructor
        self.scorer = Retrieval(target, pool, self.roster, width).to(device)
        torch.random.set_rng_state(rng)
        self.scorer.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=True)
        self.scorer.eval().requires_grad_(False)

    def indices(self, code):
        from audit.retrieval_placement_pilot import CAP
        for depth in range(len(code), 0, -1):
            idx = (self.pool.codes[:, :depth] == code[None, :depth]).all(1).nonzero()[:, 0]
            if len(idx): break
        else:
            raise ValueError('WIDE_TRACE_SNAP_EMPTY_REGION')
        key = (depth, *map(int, code[:depth]))
        if key not in self.cache:
            if len(idx) > CAP:
                g = torch.Generator().manual_seed(int.from_bytes(json.dumps(key).encode(), 'little') % (1 << 62))
                idx = idx[torch.randperm(len(idx), generator=g)[:CAP].sort().values.to(idx.device)]
            self.cache[key] = (idx, depth)
        return self.cache[key]

    def weights(self, hidden, code):
        idx, depth = self.indices(code); return idx, depth, self.scorer.logits(hidden, idx).softmax(0)

    def pick(self, hidden, code, generator):
        idx, depth, w = self.weights(hidden, code)
        best = int(idx[torch.multinomial(w, 1, generator=generator)[0]])
        return {n: self.pool.x[n][best:best+1] for n in self.roster}, depth, best


def pool_report_pin():
    from audit.retrieval_placement_pilot import POOL
    return POOL[1]


def main():
    from audit.complete_answer_device_cohort import gpu_ready, validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.retrieval_placement_pilot import BASE, POOL, ARM, Candidates, Retrieval, transitions
    from audit.wide_capacity_pilot import PIPE, ROOT
    from audit.wide_decoding_check import wide
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.task_answer_training import extension
    from model.wide_answer_trace import SnapPool, collect, replay
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); need(not a.output.exists(), 'RETRIEVER_GATE_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    need(file_sha(BASE[0]/'report.json') == BASE[1] and file_sha(POOL[0]/'report.json') == POOL[1], 'RETRIEVER_GATE_PINS')
    gpu_ready(a.output); take_lease('29', 'retrieval-decoding-gate'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)
        m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
        target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
        base = json.loads((BASE[0]/'report.json').read_bytes()); ck = base['final_checkpoint']
        model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device); roster = tuple(target.roster)
        pool_ref = json.loads((POOL[0]/'report.json').read_bytes())['pool']
        pool = SnapPool(Path(pool_ref['path']), pool_ref['sha256'], roster, device)
        retriever = Retriever(PILOT[0], PILOT[1], target, pool, ARM['width'], device)
        result = dict(schema='retrieval-decoding-gate-v1', pilot=PILOT[1], scorer=retriever.pin, base=BASE[1], pool=POOL[1],
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in
                            ('audit/retrieval_decoding.py', 'audit/retrieval_placement_pilot.py', 'model/wide_answer_trace.py')})
        result['gate0'] = dict(report=PILOT[1], scorer=retriever.pin, pool=POOL[1])
        # Gates 1 and 2 on doc 5796 against the pilot's own Candidates and scorer computation.
        corpus, *_ = prepare(ROOT); item, request, _ = corpus.example(5796, fitting=True)
        need(len(item['context'])+len(item['answers']) == 3210, 'RETRIEVER_GATE_DOC')
        rows, _ = transitions(model, item, request, device)
        cands = Candidates(pool, model.placement['assembled'].variances(), roster); same = 0; gap = 0.
        reference = Retrieval(target, pool, roster, ARM['width']).to(device)
        reference.load_state_dict(torch.load(PILOT[0]/'scorer.pt', map_location='cpu', weights_only=True), strict=True)
        with torch.no_grad():
            for h, code, _y in rows[:256]:
                ref_idx = cands(code)[0]; idx, _, w = retriever.weights(h, code)
                same += int(torch.equal(idx, ref_idx))
                gap = max(gap, float((w-reference.logits(h, ref_idx).softmax(0)).abs().max()))
                cands.cache.clear()
        result['gate1'] = dict(document=5796, transitions=256, identical_candidates=same)
        result['gate2'] = dict(document=5796, transitions=256, max_abs_weight=gap)
        print(json.dumps(dict(gate1=result['gate1'], gate2=result['gate2'])), flush=True)
        need(same == 256, 'RETRIEVER_GATE1_CANDIDATES'); need(gap == 0., 'RETRIEVER_GATE2_WEIGHTS')
        # Gate 3: determinism of a sampled_retrieval rollout, and every emitted atom is the drawn pool atom.
        d = json.loads((ROOT/'wide-decoding-check-v1-20261104'/'report.json').read_bytes())['documents'][0]
        item, request, _ = corpus.example(d, fitting=False); need(item['side'] == 'development', 'RETRIEVER_GATE_SIDE')
        prefix = list(item['context']); pins = []; streams = []
        for k in range(2):
            out = a.output/f'rollout-{k}'
            pins.append(collect(model, prefix, request=request, target=target, context='retrieval-gate', seed=20261104+d,
                                output=out, authority=dict(gate='retrieval-decoding'), pool=pool, retriever=retriever))
            streams.append(json.loads((out/'report.json').read_bytes())['chain'])
            atoms = 0
            for event in replay(out, pins[-1]):
                if event['kind'] != 'constellation': continue
                i = event['history']['pool_index']; atoms += 1
                need(all(torch.equal(event['slots'][n], pool.x[n][i:i+1].cpu()) for n in roster), 'RETRIEVER_GATE3_SLOTS')
        result['gate3'] = dict(document=d, chains=streams, generated=atoms, identical=streams[0] == streams[1])
        print(json.dumps(dict(gate3=result['gate3'])), flush=True)
        need(streams[0] == streams[1], 'RETRIEVER_GATE3_NOT_DETERMINISTIC')
        result.update(complete=True, seconds=time.perf_counter()-began, acceptance='author-checked')
        write_committed(a.output/'report.json', result); print(json.dumps(dict(complete=True)), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
