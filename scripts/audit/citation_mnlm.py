"""The MNLM's next-citation answers for the #30 citation head-to-head (events: audit/citation_events.py).

Written 2026-11-11, before any system is scored on the task. The predictor is the deployed w128-l2-e3
(CONT), frozen; it is stepped through the true document (teacher forcing) and at each event it answers as
the model answers everywhere else: recognise the region, place the slots, pick a REAL atom. Only the pool
it picks from is narrowed, to the pool rows whose exact text holds a citation (a property of the real atom's
text under the cohort's own citation pattern), and the answer is the citation the picked real atoms hold.

Readout of one event, for a region decision r (sampled | greedy), a depth cap D (1 | 2 | 3) and a shift S
(none | c1 | c2):
  range    the citing rows inside the deepest prefix of r, of depth <= D, that holds at least one citing row;
  query    q_n = window mean of one placement sample under r (seeded per document), plus S_n h_n;
  score    -sum_n w_n ||x_n - q_n||^2, w_n = 1/(768 var_n), x_n the row's int8 index copy (s * q8): the snap's
           own distance on the index the pick scorer was trained on (not the float64-exact snap; a readout);
  answer   the citations of the rows in ascending distance, each citation at its first appearance, ten kept.
Per answer: the model's own confidence features (log-probability of the region prefix used; the share of the
16 nearest citing rows that hold the first citation; the first row's distance), and the first citation when one
sense is blinded at the pick (its term removed) and when one sense picks alone (pick-side leave-one-sense-out).

Stages (CUDA, under the GPU lease):
  features --side cohort   h, both region decisions, their placement queries, for every event.
  features --side train    the same under the TRUE region for TRAIN documents of pick_scorer's seeded order
                           (ORDER_SEED, DOCS): every answer transition whose true next sentence is a citing row.
  train                    shift c2, "train the relation that is asked": zero-initialised A_n as c1, softmax over
                           the citing rows of the true level-1 region, positives = rows of OTHER documents that
                           share a citation with the true next sentence; every row of the event's own document
                           is removed (cohort documents have no row in the pool). EPOCHS passes, seeded order.
  answers                  all 18 readouts for every cohort event.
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
from torch import nn
from text.constellation_corpus import file_sha, need

SCHEMA = 'citation-mnlm-v1'
SEED, WINDOW, CHUNK, WIDTH_M, NEAR, TOP, KEEP = 20261111, 64, 64, 8, 16, 10, 48
BATCH, LR, DECAY, CLIP, EPOCHS, TRAIN_DEPTH = 256, 1e-3, .01, 1., 3, 1
REGIONS, DEPTHS, SHIFTS = ('sampled', 'greedy'), (1, 2, 3), ('none', 'c1', 'c2')
VARIANTS = tuple((r, d, s) for r in REGIONS for d in DEPTHS for s in SHIFTS)
CODE = ('audit/citation_mnlm.py', 'audit/citation_events.py', 'audit/pick_scorer.py', 'model/wide_answer_trace.py', 'model/wide_answer_predictor.py')


def code():
    base = Path(__file__).resolve().parents[1]; return {n: file_sha(base/n) for n in CODE}


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


class Citing:
    """The citing rows of the full snap pool: int8 index copy on the GPU, region keys, citations per row."""
    def __init__(self, events_dir, events_report, pool_dir, roster, device):
        pr = pinned(pool_dir, events_report['pool'], 'CITE_MNLM_POOL_PIN'); pool = json.loads(Path(pr['pool']['path']).read_bytes())
        need(tuple(pool['roster']) == tuple(roster), 'CITE_MNLM_POOL_ROSTER'); v, ix = Path(pool['vectors']['path']), Path(pool['index']['path'])
        need(file_sha(events_dir/'pool-citing.npz') == events_report['files']['pool-citing.npz'], 'CITE_MNLM_CITING_FILE')
        z = np.load(events_dir/'pool-citing.npz'); self.rows = z['rows']; off, ids = z['offsets'], z['citations']; R = len(self.rows)
        for n in ('uids.npy', 'codes.npy'): need(file_sha(v/n) == pool['vectors']['files'][n], 'CITE_MNLM_POOL_FILE')
        self.uids = np.load(v/'uids.npy')[self.rows]; codes = np.load(v/'codes.npy').astype(np.int64)[self.rows]
        self.key = (codes[:, 0] << 16) | (codes[:, 1] << 8) | codes[:, 2]; need(bool((np.diff(self.key) >= 0).all()), 'CITE_MNLM_ORDER')
        self.q8, self.scale, self.norm = [], [], []
        for i in range(len(roster)):
            for n in (f'q8-{i}.npy', f'scale-{i}.npy'): need(file_sha(ix/n) == pool['index']['files'][n], 'CITE_MNLM_INDEX_FILE')
            q = torch.from_numpy(np.ascontiguousarray(np.load(ix/f'q8-{i}.npy', mmap_mode='r')[self.rows])).to(device)
            s = torch.from_numpy(np.load(ix/f'scale-{i}.npy')[self.rows].astype(np.float32)).to(device)
            self.q8.append(q); self.scale.append(s)
            self.norm.append(torch.cat([((q[a:a+(1 << 16)].float()*s[a:a+(1 << 16), None])**2).sum(1) for a in range(0, R, 1 << 16)]))
        n = np.diff(off); pad = np.full((R, WIDTH_M), -1, dtype=np.int64)
        for j in range(WIDTH_M):
            m = n > j; pad[m, j] = ids[off[:-1][m]+j]
        self.cites = torch.from_numpy(pad).to(device); self.truncated = int((n > WIDTH_M).sum())
        self.offsets, self.ids, self.device, self.roster = off, ids, device, tuple(roster)
        order = np.argsort(ids, kind='stable'); self.inv_rows = np.repeat(np.arange(R), n)[order]
        self.inv_off = np.searchsorted(ids[order], np.arange(int(ids.max())+2))

    def holders(self, citation):
        return self.inv_rows[self.inv_off[citation]:self.inv_off[citation+1]]

    def range(self, code, depth):
        shift = 8*(3-depth); p = 0
        for j in range(depth): p |= int(code[j]) << (8*(2-j))
        return int(np.searchsorted(self.key, p, 'left')), int(np.searchsorted(self.key, p+(1 << shift), 'left'))

    def deepest(self, code, cap):
        for depth in range(cap, 0, -1):
            lo, hi = self.range(code, depth)
            if hi > lo: return lo, hi, depth
        return 0, 0, 0

    def distances(self, lo, hi, q, w):
        """(K, B, R): per-sense weighted squared distance of each query to each row of [lo, hi)."""
        out = []
        for i in range(len(self.roster)):
            x = self.q8[i][lo:hi].float()*self.scale[i][lo:hi, None]; qq = q[:, i]
            out.append(w[i]*(self.norm[i][lo:hi][None]-2*qq@x.T+(qq*qq).sum(1, keepdim=True)))
        return torch.stack(out)


class Shift(nn.Module):
    """As audit/pick_scorer.Shift: A_n maps lane n of the predictor state to a shift of sense n's query."""
    def __init__(self, roster, width):
        super().__init__(); self.roster = tuple(roster)
        self.a = nn.ParameterDict({n: nn.Parameter(torch.zeros(768, width)) for n in roster}); self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, h):  # (b, lanes, width) -> (b, lanes, 768)
        return torch.stack([h[:, i]@self.a[n].T for i, n in enumerate(self.roster)], 1)


def setup(device):
    """The deployed predictor, its frozen target and the corpus, loaded as audit/pick_scorer.py loads them."""
    from audit.complete_answer_device_cohort import validate
    from audit.complete_answer_evaluation import artifact
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import CONT
    from audit.wide_capacity_pilot import PIPE, ROOT
    from audit.wide_decoding_check import wide
    from model.task_answer_training import extension
    need(file_sha(CONT[0]/'report.json') == CONT[1], 'CITE_MNLM_CONT_PIN'); full = json.loads((CONT[0]/'report.json').read_bytes()); ck = full['final_checkpoint']
    m = json.loads((PIPE/'request.json').read_bytes()); runtime = artifact(m['runtime'])
    target_pin, _ = validate(m, runtime, device); target, _ = extension(runtime); target.to(device)
    model = wide(Path(ck['path']), ck['sha256'], target, target_pin, device); model.eval().requires_grad_(False)
    corpus, *_ = prepare(ROOT); return model, target, corpus, CONT[1]


def hidden_states(model, item, request, device):
    """The predictor state before each answer atom, stepped through the true document in windows (as pick_scorer.features)."""
    from model.concat_prefix_stream import bind_concat
    from model.native_device_transport import transfer
    frames = transfer((*item['context'], *item['answers']), device); c, a = len(item['context']), len(item['answers'])
    stream = bind_concat(model.stream(), model.request_projection, request); state, hs = None, []
    for start in range(0, len(frames)-1, WINDOW):
        h, state = stream.step(tuple(frames[start:min(start+WINDOW, len(frames)-1)]), context='pick', offset=start, state=state, detach_history=True)
        hs.append(h)
    hidden = torch.cat(hs)[c-1:]; need(len(hidden) == a, 'CITE_MNLM_HIDDEN_ROWS'); return hidden


def queries(model, hidden, codes, counts, noise, target):
    sample = model.placement['assembled'](hidden, codes, counts, noise, target=target)
    return torch.stack([torch.stack([s[n][0].mean(0) for n in model.roster]) for s in sample])


def level_logp(logits, codes):
    return torch.stack([torch.log_softmax(l.double(), -1).gather(1, codes[:, i:i+1])[:, 0] for i, l in enumerate(logits)], 1).float()


def loader(corpus, docs, fitting, ahead=8):
    import queue, threading
    box = queue.Queue(maxsize=ahead)

    def work():
        try:
            for d in docs: box.put(('item', corpus.example(d, fitting=fitting)))
            box.put(('end', None))
        except BaseException as e:
            box.put(('error', e))
    threading.Thread(target=work, name='citation-prefetch', daemon=True).start()
    while True:
        kind, value = box.get()
        if kind == 'end': return
        if kind == 'error': raise value
        yield value


def stage_features(a):
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    from model.legal_complete_answer_plan import SIDES
    ev = pinned(a.events, a.events_pin, 'CITE_MNLM_EVENTS_PIN')
    gpu_ready(a.output); take_lease('30', f'citation-mnlm-features-{a.side}'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); model, target, corpus, cont = setup(device); roster = tuple(model.roster)
        placement = model.placement['assembled']; placement.check_target(target); variances = placement.variances()
        w = [1./(768*float(variances[n])) for n in roster]; out = {}; report = dict(schema=SCHEMA, stage='features', side=a.side, full=cont, events=a.events_pin)
        if a.side == 'cohort':
            need(file_sha(a.events/'events.npz') == ev['files']['events.npz'], 'CITE_MNLM_EVENTS_FILE'); z = np.load(a.events/'events.npz')
            case, index, docs_of = z['case'], z['index'], z['document']; cases = np.unique(case)
            if a.limit: cases = cases[:a.limit]
            need(all(SIDES[int(corpus.rows['side'][int(docs_of[c])])] in ('development', 'query') for c in cases[:64]), 'CITE_MNLM_SIDE')
            starts = np.searchsorted(case, cases, 'left'); stops = np.searchsorted(case, cases, 'right')
            cols = {k: [] for k in ('event', 'h', 'true', 'code_s', 'code_g', 'logp_s', 'logp_g', 'q_s', 'q_g')}; t = time.perf_counter()
            with torch.no_grad():
                for k, (item, request, _) in enumerate(loader(corpus, [int(docs_of[c]) for c in cases], False)):
                    d = int(docs_of[cases[k]]); need(item['document'] == d, 'CITE_MNLM_DOCUMENT'); e = np.arange(starts[k], stops[k]); pos = index[e]
                    hidden = hidden_states(model, item, request, device); need(int(pos.max()) < len(hidden), 'CITE_MNLM_EVENT_INDEX')
                    true = torch.as_tensor(np.asarray(item['codes']), dtype=torch.int64, device=device)
                    gen = torch.Generator(device=device).manual_seed(SEED+d); noise_rng = torch.Generator(device=device).manual_seed(SEED+d+7919)
                    for g in range(0, len(e), CHUNK):
                        idx = torch.as_tensor(pos[g:g+CHUNK], device=device); h = hidden[idx]
                        fs = model.forecast(h, generator=gen); fg = model.forecast(h)
                        noise = torch.randn(len(idx), 1, placement.noise_width, generator=noise_rng, device=device)
                        cols['q_s'].append(queries(model, h, fs['codes'], fs['counts'], noise, target).half().cpu())
                        cols['q_g'].append(queries(model, h, fg['codes'], fg['counts'], noise, target).half().cpu())
                        cols['logp_s'].append(level_logp(fs['logits'], fs['codes']).cpu()); cols['logp_g'].append(level_logp(fg['logits'], fg['codes']).cpu())
                        cols['code_s'].append(fs['codes'].cpu()); cols['code_g'].append(fg['codes'].cpu()); cols['h'].append(h.half().cpu()); cols['true'].append(true[idx].cpu())
                    cols['event'].append(torch.from_numpy(e))
                    if (k+1) % 1000 == 0: print(json.dumps(dict(documents=k+1, of=len(cases), seconds=round(time.perf_counter()-t))), flush=True)
            out = {k: torch.cat(v).numpy() for k, v in cols.items()}; report.update(documents=len(cases), events_done=len(out['event']), smoke=bool(a.limit))
        else:
            from audit.pick_scorer import DOCS, ORDER_SEED
            need(file_sha(a.events/'pool-citing.npz') == ev['files']['pool-citing.npz'], 'CITE_MNLM_CITING_FILE')
            citing = np.load(a.events/'pool-citing.npz')['rows']; pr = pinned(a.pool, ev['pool'], 'CITE_MNLM_POOL_PIN')
            uids = np.load(Path(json.loads(Path(pr['pool']['path']).read_bytes())['vectors']['path'])/'uids.npy')[citing]
            row_of = np.full(int(max(uids.max(), corpus.source.mapping.max()))+1, -1, dtype=np.int64); row_of[uids] = np.arange(len(uids))
            train_side = np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))
            order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train_side)[:a.limit or DOCS]]
            cols = {k: [] for k in ('h', 'q', 'row', 'doc')}; doc_rows, doc_off = [], [0]; seen = 0; t = time.perf_counter()
            gen = torch.Generator(device=device).manual_seed(SEED+1)
            with torch.no_grad():
                for k, (item, request, _) in enumerate(loader(corpus, order, True)):
                    row = corpus.rows[order[k]]; lo, hi, s = int(row['start']), int(row['stop']), int(row['answer_start'])
                    every = row_of[np.asarray(corpus.source.mapping[lo:hi], dtype=np.int64)]; mine = np.unique(every[every >= 0])
                    doc_rows.append(mine); doc_off.append(doc_off[-1]+len(mine)); r = every[s-lo:]; pos = np.flatnonzero(r >= 0); seen += len(r)
                    if len(pos):
                        hidden = hidden_states(model, item, request, device); need(len(hidden) == len(r), 'CITE_MNLM_TRAIN_ROWS')
                        true = torch.as_tensor(np.asarray(item['codes']), dtype=torch.int64, device=device)
                        counts = {n: torch.as_tensor(np.asarray(x), dtype=torch.int64, device=device) for n, x in item['counts'].items()}
                        for g in range(0, len(pos), CHUNK):
                            idx = torch.as_tensor(pos[g:g+CHUNK], device=device); h = hidden[idx]
                            noise = torch.randn(len(idx), 1, placement.noise_width, generator=gen, device=device)
                            cols['q'].append(queries(model, h, true[idx], {n: x[idx] for n, x in counts.items()}, noise, target).half().cpu()); cols['h'].append(h.half().cpu())
                        cols['row'].append(torch.from_numpy(r[pos])); cols['doc'].append(torch.full((len(pos),), k, dtype=torch.int64))
                    if (k+1) % 2000 == 0: print(json.dumps(dict(documents=k+1, of=len(order), transitions=seen, seconds=round(time.perf_counter()-t))), flush=True)
            out = {k: torch.cat(v).numpy() for k, v in cols.items()}; out.update(doc_rows=np.concatenate(doc_rows), doc_offsets=np.array(doc_off, dtype=np.int64))
            report.update(documents=len(order), transitions=seen, events_done=len(out['row']), smoke=bool(a.limit), order_seed=ORDER_SEED,
                          order=__import__('hashlib').sha256(json.dumps(order).encode()).hexdigest())
        need(all(np.isfinite(v).all() for k, v in out.items() if v.dtype.kind == 'f'), 'CITE_MNLM_NONFINITE')
        with (a.output/'features.npz').open('xb') as f: np.savez(f, weights=np.array(w, dtype=np.float64), **out)
        report.update(roster=roster, features=file_sha(a.output/'features.npz'), seconds=time.perf_counter()-began, code=code(), complete=True, acceptance='author-checked')
        from claims.process_conditions import write_committed
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, events=report['events_done'])), flush=True)
    finally:
        release_lease()


def stage_train(a):
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    ev = pinned(a.events, a.events_pin, 'CITE_MNLM_EVENTS_PIN'); fr = pinned(a.features, a.features_pin, 'CITE_MNLM_FEATURES_PIN')
    need(fr['stage'] == 'features' and fr['side'] == 'train' and fr['events'] == a.events_pin and (a.smoke or not fr['smoke'])
         and file_sha(a.features/'features.npz') == fr['features'], 'CITE_MNLM_TRAIN_FEATURES')
    gpu_ready(a.output); take_lease('30', 'citation-mnlm-train'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); roster = tuple(fr['roster']); pool = Citing(a.events, ev, a.pool, roster, device)
        z = np.load(a.features/'features.npz'); w = [float(x) for x in z['weights']]; rows = z['row']; doc = z['doc']; doff, drows = z['doc_offsets'], z['doc_rows']
        H = torch.from_numpy(z['h']); Q = torch.from_numpy(z['q']); width = H.shape[-1]
        codes = np.stack([(pool.key[rows] >> 16) & 255, (pool.key[rows] >> 8) & 255, pool.key[rows] & 255], 1)
        spans = np.array([pool.range(c, TRAIN_DEPTH) for c in codes]); lo_e, hi_e = spans[:, 0], spans[:, 1]

        def positives(e):
            lo, hi = int(lo_e[e]), int(hi_e[e]); r = int(rows[e]); mine = drows[doff[doc[e]]:doff[doc[e]+1]]
            got = np.unique(np.concatenate([pool.holders(int(c)) for c in pool.ids[pool.offsets[r]:pool.offsets[r+1]]]))
            got = got[(got >= lo) & (got < hi)]; return np.setdiff1d(got, mine, assume_unique=True)-lo, mine[(mine >= lo) & (mine < hi)]-lo
        batches = []
        for lo in np.unique(lo_e):
            members = np.flatnonzero(lo_e == lo); size = max(1, min(BATCH, (1 << 25)//max(1, int(hi_e[members[0]]-lo))))
            for g in range(0, len(members), size): batches.append(members[g:g+size])
        biggest = int(np.argmax([hi_e[b[0]]-lo_e[b[0]] for b in batches]))
        shift = Shift(roster, width).to(device); opt = torch.optim.AdamW(shift.parameters(), lr=LR, weight_decay=DECAY)
        log, used, skipped, first, step, t0 = [], 0, 0, None, 0, time.perf_counter(); total, seen = 0., 0
        for epoch in range(EPOCHS):
            order = np.random.default_rng(SEED+epoch).permutation(len(batches))
            if epoch == 0: order = np.concatenate([[biggest], order[order != biggest]])
            for b in order:
                idx = batches[b]; lo, hi = int(lo_e[idx[0]]), int(hi_e[idx[0]])
                if step == 0: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = time.perf_counter()
                pos = torch.zeros(len(idx), hi-lo, dtype=torch.bool, device=device); gone = torch.zeros_like(pos)
                for j, e in enumerate(idx):
                    p, m = positives(int(e)); pos[j, torch.as_tensor(p, device=device)] = True; gone[j, torch.as_tensor(m, device=device)] = True
                keep = pos.any(1); skipped += int((~keep).sum())
                if bool(keep.any()):
                    h = H[idx].to(device).float(); q = Q[idx].to(device).float()+shift(h)
                    logits = (-pool.distances(lo, hi, q, w).sum(0)/shift.log_tau.exp()).masked_fill(gone, -math.inf)
                    loss = (torch.logsumexp(logits, 1)-torch.logsumexp(logits.masked_fill(~pos, -math.inf), 1))[keep].mean()
                    need(bool(torch.isfinite(loss)), 'CITE_MNLM_TRAIN_NONFINITE')
                    opt.zero_grad(set_to_none=True); loss.backward(); norm = torch.nn.utils.clip_grad_norm_(shift.parameters(), CLIP); opt.step()
                    total += float(loss.detach())*int(keep.sum()); seen += int(keep.sum()); used += int(keep.sum())
                if step == 0:
                    torch.cuda.synchronize(); first = dict(rows=hi-lo, batch=len(idx), seconds=time.perf_counter()-ts, peak_gib=torch.cuda.max_memory_allocated()/2**30)
                    print(json.dumps(dict(largest_range=first)), flush=True)
                step += 1
                if step % 200 == 0 or step == EPOCHS*len(batches):
                    row = dict(step=step, of=EPOCHS*len(batches), epoch=epoch, events=seen, mean_loss=total/max(seen, 1), tau=float(shift.log_tau.exp()), seconds=time.perf_counter()-t0)
                    log.append(row); print(json.dumps(row), flush=True); total, seen = 0., 0
        need(not all(bool((p == 0).all()) for p in shift.a.values()), 'CITE_MNLM_SHIFT_UNTRAINED')
        torch.save(shift.state_dict(), a.output/'shift.pt')
        report = dict(schema=SCHEMA, stage='train', events=a.events_pin, features=a.features_pin, smoke=a.smoke, depth=TRAIN_DEPTH, epochs=EPOCHS, batch=BATCH, lr=LR, decay=DECAY,
                      clip=CLIP, seed=SEED, transitions=int(len(rows)), batches=len(batches), events_used=used, events_without_positive=skipped, largest_range=first, log=log,
                      own_document_rows='removed from candidates and positives', shift=file_sha(a.output/'shift.pt'), seconds=time.perf_counter()-began,
                      code=code(), complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, used=used, skipped=skipped)), flush=True)
    finally:
        release_lease()


def stage_answers(a):
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.pick_scorer import CONT
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    ev = pinned(a.events, a.events_pin, 'CITE_MNLM_EVENTS_PIN'); fr = pinned(a.features, a.features_pin, 'CITE_MNLM_FEATURES_PIN')
    need(fr['stage'] == 'features' and fr['side'] == 'cohort' and fr['events'] == a.events_pin and fr['full'] == CONT[1]
         and file_sha(a.features/'features.npz') == fr['features'], 'CITE_MNLM_ANSWER_FEATURES')
    c1 = pinned(a.c1, a.c1_pin, 'CITE_MNLM_C1_PIN'); need(c1['verdict'] == 'C1_REPLACES_SNAP' and c1['full'] == CONT[1] and file_sha(a.c1/'shift.pt') == c1['shift'], 'CITE_MNLM_C1')
    c2 = pinned(a.c2, a.c2_pin, 'CITE_MNLM_C2_PIN'); need(c2['stage'] == 'train' and c2['events'] == a.events_pin and (fr['smoke'] or not c2['smoke'])
                                                           and file_sha(a.c2/'shift.pt') == c2['shift'], 'CITE_MNLM_C2')
    gpu_ready(a.output); take_lease('30', 'citation-mnlm-answers'); began = time.perf_counter()
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); roster = tuple(fr['roster']); K = len(roster); pool = Citing(a.events, ev, a.pool, roster, device)
        z = np.load(a.features/'features.npz'); w = [float(x) for x in z['weights']]; E = len(z['event']); H = torch.from_numpy(z['h']); width = H.shape[-1]
        shifts = {'none': Shift(roster, width).to(device)}
        for name, path in (('c1', a.c1), ('c2', a.c2)):
            s = Shift(roster, width); s.load_state_dict(torch.load(path/'shift.pt', map_location='cpu', weights_only=True)); shifts[name] = s.to(device)
        top = np.full((len(VARIANTS), E, TOP), -1, dtype=np.int32); feats = np.zeros((len(VARIANTS), E, 3), dtype=np.float32)
        loso = np.full((len(VARIANTS), E, 2*K), -1, dtype=np.int32); used = np.zeros((len(VARIANTS), E), dtype=np.int8); t = time.perf_counter()
        with torch.no_grad():
            for v, (region, cap, sname) in enumerate(VARIANTS):
                tag = region[0]; codes = z['code_'+tag]; Q = torch.from_numpy(z['q_'+tag]); logp = np.cumsum(z['logp_'+tag], 1)
                spans = np.array([pool.deepest(c, cap) for c in codes]); used[v] = spans[:, 2]
                keys = spans[:, 0]*(len(pool.key)+1)+spans[:, 1]
                for key in np.unique(keys[spans[:, 2] > 0]):
                    members = np.flatnonzero(keys == key); lo, hi = int(spans[members[0], 0]), int(spans[members[0], 1]); R = hi-lo
                    size = max(1, min(1024, (1 << 24)//R)); k = min(KEEP, R)
                    for g in range(0, len(members), size):
                        idx = members[g:g+size]; h = H[idx].to(device).float(); q = Q[idx].to(device).float()+shifts[sname](h)
                        d = pool.distances(lo, hi, q, w); total = d.sum(0); best, order = torch.topk(total, k, dim=1, largest=False)
                        cites = pool.cites[lo:hi][order]; first = cites[:, 0, 0]
                        share = (cites[:, :NEAR] == first[:, None, None]).any(-1).float().mean(1)
                        feats[v, idx, 0] = logp[idx, spans[idx, 2]-1]; feats[v, idx, 1] = share.cpu().numpy(); feats[v, idx, 2] = -best[:, 0].cpu().numpy()
                        flat = cites.flatten(1).cpu().numpy()
                        for j, e in enumerate(idx):
                            got = list(dict.fromkeys(x for x in flat[j].tolist() if x >= 0))[:TOP]; top[v, e, :len(got)] = got
                        blind = (total[None]-d).argmin(2); alone = d.argmin(2)  # (K, B): one sense removed; one sense alone
                        loso[v, idx, :K] = pool.cites[lo:hi][blind, 0].T.cpu().numpy(); loso[v, idx, K:] = pool.cites[lo:hi][alone, 0].T.cpu().numpy()
                print(json.dumps(dict(variant=[region, cap, sname], answered=int((top[v, :, 0] >= 0).sum()), of=E, seconds=round(time.perf_counter()-t))), flush=True)
        need(np.array_equal(top[:, :, 0] >= 0, used > 0), 'CITE_MNLM_ANSWER_ROWS')
        with (a.output/'answers.npz').open('xb') as f:
            np.savez(f, event=z['event'], top=top, features=feats, loso=loso, depth=used, variants=np.array(['|'.join(map(str, x)) for x in VARIANTS]),
                     feature_names=np.array(['region_logp', 'near_share', 'neg_distance']))
        report = dict(schema=SCHEMA, stage='answers', events=a.events_pin, features=a.features_pin, c1=a.c1_pin, c2=a.c2_pin, full=CONT[1], smoke=fr['smoke'],
                      variants=['|'.join(map(str, x)) for x in VARIANTS], events_done=E, citing_rows=int(len(pool.rows)), rows_with_truncated_citations=pool.truncated,
                      answered={'|'.join(map(str, x)): int((top[v, :, 0] >= 0).sum()) for v, x in enumerate(VARIANTS)}, answers=file_sha(a.output/'answers.npz'),
                      distance='int8 index copy (s*q8) of the citing rows; not the float64-exact snap', seconds=time.perf_counter()-began, code=code(),
                      complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin)), flush=True)
    finally:
        release_lease()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--stage', choices=('features', 'train', 'answers'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--side', choices=('cohort', 'train')); p.add_argument('--features', type=Path); p.add_argument('--features-pin')
    p.add_argument('--c1', type=Path); p.add_argument('--c1-pin'); p.add_argument('--c2', type=Path); p.add_argument('--c2-pin')
    p.add_argument('--limit', type=int, default=0, help='smoke only: the first N documents'); p.add_argument('--smoke', action='store_true')
    a = p.parse_args(); need(not a.output.exists(), 'CITE_MNLM_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    dict(features=stage_features, train=stage_train, answers=stage_answers)[a.stage](a)


if __name__ == '__main__':
    main()
