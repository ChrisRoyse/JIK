"""A query model over the context's own typed readings for the #30 next-citation task (after citation-oracle-v1).

Written 2026-11-11 after citation-oracle-v1 (05ce9125...) returned PREDICTOR_IS_THE_GAP: on the same events, pool
and pick, the last context sentence's raw six readings reach recall@1 7.75% and the true next sentence's reach
51.6%, against 1.36% for the query built from the deployed predictor's 128-wide state. Here the query is built
from the readings themselves, kept typed and in order, and trained on the relation that is asked.

Model (from scratch; frozen lenses; no pretrained weight; never a generative LM):
  input    the last CONTEXT context sentences, each as its six frozen unit readings (window mean re-normalised,
           read from the native bank as the pool's rows were). One token per (sentence, sense): a per-sense linear
           768 -> WIDTH, plus a sense embedding and a position-from-the-end embedding. Slots are never averaged or
           concatenated into one vector.
  encoder  LAYERS pre-norm transformer layers over the CONTEXT x 6 tokens (padding masked).
  query    per sense n: q_n = (last sentence's own reading of sense n) + A_n(state of token (last sentence, n)),
           A_n zero-initialised. At initialisation the model IS the oracle run's prev1 (the floor).
  pick     over all citing pool rows (no region): score(x) = -sum_n exp(a_n) ||x_n - q_n||^2 / tau, a_n learned per
           sense and initialised to the snap's weights (log), tau learned. Rows are the int8 index copy, held in fp16.
Training (the first DOCS TRAIN documents of pick_scorer's seeded order, which begin with the 24,000 of C1 and C2;
the reading table of DOCS documents is what fits the host's free memory): every answer transition
whose true next sentence is a citing row; softmax over all citing rows; positives = rows of OTHER documents that
share a citation with the true next sentence; every row of the event's own document removed. EPOCHS passes,
AdamW, warmup then cosine, seeded. A checkpoint is kept after every pass (and the zero-initialised model as pass 0).
Amendment (2026-11-11, before any query event was scored; see #30): the first run (lr 3e-4 for every parameter,
dropout 0.1, warmup 200) did not train: its loss rose above its initial value and stayed there. Cause: Adam moves
each weight of A_n by about its learning rate per step whatever the gradient's size, and A_n's output is added
straight to a unit reading whose informative differences are about 1e-2, so 3e-4 on 256 x 768 weights moved the
query by more than the readings differ. Now: A_n has its own learning rate OUT_LR, the rest LR, warmup WARMUP,
no dropout. The loss of the untrained model is measured first (eval mode, the first INIT_BATCHES batches) so a
training curve has its own floor beside it.
Answers (every scored event of audit/citation_scored.py), per checkpoint, two readouts:
  nearest  citations of the rows in ascending distance, each at its first appearance, ten kept;
  mass     citations ranked by the softmax mass of the KEEP nearest rows that hold them (a meaning asserted by the
           agreement of real atoms), ten kept.
Per answer: the first citation's mass, the share of the 16 nearest rows holding it, the first row's distance; and
the first citation with one sense's term removed from the pick, and with one sense picking alone.
The scorer is audit/citation_head_to_head.py unchanged; it chooses one readout on the development sample only.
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

SCHEMA = 'citation-query-v1'
CONTEXT, WIDTH, LAYERS, HEADS, DROPOUT = 16, 256, 4, 8, 0.
DOCS, EPOCHS, BATCH, LR, OUT_LR, DECAY, CLIP, WARMUP, SEED = 40000, 6, 64, 1e-4, 1e-6, .01, 1., 1000, 20261111
TOP, KEEP, NEAR, WIDTH_M, INIT_BATCHES = 10, 128, 16, 8, 50
CODE = ('audit/citation_query.py', 'audit/citation_mnlm.py', 'audit/citation_events.py', 'audit/citation_scored.py', 'audit/full_snap_pool.py')


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


def readings(reader, roster, uids):
    """Sorted unique uids -> float16 (U, K, 768): each sense's unit reading (a multi-window sentence is its window mean, re-normalised)."""
    from audit.full_snap_pool import SHARD
    uids = np.unique(uids); out = np.empty((len(uids), len(roster), 768), dtype=np.float16); starts = uids//SHARD*SHARD; bounds = np.flatnonzero(np.diff(starts))+1
    groups = np.split(np.arange(len(uids)), bounds)
    for i, name in enumerate(roster):
        for g in groups:
            us = uids[g]; start = int(starts[g[0]]); d = reader.descriptor(name, start); off = d['offsets']; lo, hi = off[us-start], off[us-start+1]
            v = np.load(d['root']/'vectors.npy', mmap_mode='r', allow_pickle=False); need(bool((hi > lo).all()), 'CITE_QUERY_NO_WINDOW')
            block = np.array(v[lo], dtype=np.float32)
            for j in np.flatnonzero(hi-lo > 1):
                m = np.asarray(v[lo[j]:hi[j]], dtype=np.float64).mean(0); block[j] = (m/np.linalg.norm(m)).astype(np.float32)
            v._mmap.close(); reader.data.native.descriptor_fresh(d); out[g, i] = block
    need(bool(np.isfinite(out).all()), 'CITE_QUERY_NONFINITE'); return uids, out


class QueryModel(nn.Module):
    def __init__(self, senses, weights):
        super().__init__(); K = senses; self.K = K
        self.inp = nn.ModuleList(nn.Linear(768, WIDTH) for _ in range(K)); self.sense = nn.Parameter(torch.randn(K, WIDTH)*.02); self.pos = nn.Parameter(torch.randn(CONTEXT, WIDTH)*.02)
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 4*WIDTH, DROPOUT, batch_first=True, norm_first=True, activation='gelu')
        self.encoder = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False); self.norm = nn.LayerNorm(WIDTH)
        self.out = nn.ModuleList(nn.Linear(WIDTH, 768, bias=False) for _ in range(K))
        for o in self.out: nn.init.zeros_(o.weight)
        self.log_w = nn.Parameter(torch.tensor(weights, dtype=torch.float32).log()); self.log_tau = nn.Parameter(torch.zeros(()))

    def forward(self, x, mask):
        """x (B, CONTEXT, K, 768), the last sentence at index CONTEXT-1; mask (B, CONTEXT) True where a sentence is present. -> q (B, K, 768)."""
        B = len(x); t = torch.stack([self.inp[i](x[:, :, i]) for i in range(self.K)], 2)+self.sense[None, None]+self.pos[None, :, None]
        h = self.norm(self.encoder(t.flatten(1, 2), src_key_padding_mask=~mask.repeat_interleave(self.K, 1))).view(B, CONTEXT, self.K, WIDTH)[:, -1]
        return x[:, -1]+torch.stack([self.out[i](h[:, i]) for i in range(self.K)], 1)


class Rows:
    """The citing rows in fp16 on the GPU (the int8 index copy, s * q8), their squared norms and citations."""
    def __init__(self, citing):
        self.x = [(q.float()*s[:, None]).half() for q, s in zip(citing.q8, citing.scale)]; self.norm = citing.norm; self.cites = citing.cites; self.R = len(citing.rows)

    def distances(self, q):
        """(K, B, R) unweighted squared distances."""
        return torch.stack([self.norm[i][None]-2*(q[:, i].half()@self.x[i].T).float()+(q[:, i]*q[:, i]).sum(1, keepdim=True) for i in range(len(self.x))])


def batch_inputs(table, index, ctx, device):
    """ctx (B, CONTEXT) uids, -1 padded on the left -> x (B, CONTEXT, K, 768) float32, mask."""
    mask = ctx >= 0; rows = index(np.where(mask, ctx, ctx[:, -1:])); x = torch.from_numpy(table[rows]).to(device).float()
    return x, torch.from_numpy(mask).to(device)


def stage_train(a):
    from audit.citation_mnlm import Citing
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.legal_complete_answer_plan import SIDES
    ev = pinned(a.events, a.events_pin, 'CITE_QUERY_EVENTS_PIN'); fr = json.loads((a.features/'report.json').read_bytes()); roster = tuple(fr['roster'])
    need(file_sha(a.features/'features.npz') == fr['features'] and fr['events'] == a.events_pin, 'CITE_QUERY_FEATURES'); w0 = [float(x) for x in np.load(a.features/'features.npz')['weights']]
    began = time.perf_counter(); corpus, *_ = prepare(ROOT); need(tuple(corpus.cache.roster) == roster, 'CITE_QUERY_ROSTER')
    pc = np.load(a.events/'pool-citing.npz'); pool = json.loads(Path(json.loads((a.pool/'report.json').read_bytes())['pool']['path']).read_bytes())
    row_uids = np.load(Path(pool['vectors']['path'])/'uids.npy')[pc['rows']]; mapping = corpus.source.mapping
    row_of = np.full(int(max(row_uids.max(), mapping.max()))+1, -1, dtype=np.int64); row_of[row_uids] = np.arange(len(row_uids))
    train_side = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train_side)[:a.limit or DOCS]]
    ctx, target, doc, doc_rows, doc_off, every = [], [], [], [], [0], []
    for k, d in enumerate(order):
        row = corpus.rows[d]; lo, hi, s = int(row['start']), int(row['stop']), int(row['answer_start']); u = np.asarray(mapping[lo:hi], dtype=np.int64); r = row_of[u]
        mine = np.unique(r[r >= 0]); doc_rows.append(mine); doc_off.append(doc_off[-1]+len(mine)); every.append(u)
        for p in np.flatnonzero(r[s-lo:] >= 0)+(s-lo):
            c = np.full(CONTEXT, -1, dtype=np.int64); got = u[max(0, p-CONTEXT):p]; c[CONTEXT-len(got):] = got; ctx.append(c); target.append(r[p]); doc.append(k)
    ctx = np.stack(ctx); target = np.array(target); doc = np.array(doc); doc_rows = np.concatenate(doc_rows); doc_off = np.array(doc_off); E = len(target)
    t = time.perf_counter(); uids, table = readings(corpus.reader, roster, np.concatenate(every)); index = lambda u: np.searchsorted(uids, u); read_seconds = time.perf_counter()-t
    print(json.dumps(dict(events=E, documents=len(order), sentences=len(uids), table_gib=table.nbytes/2**30, read_seconds=round(read_seconds))), flush=True)
    gpu_ready(a.output); take_lease('30', 'citation-query-train')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEED); citing = Citing(a.events, ev, a.pool, roster, device); rows = Rows(citing); need(np.array_equal(citing.uids, row_uids), 'CITE_QUERY_ROWS')
        model = QueryModel(len(roster), w0).to(device); params = sum(p.numel() for p in model.parameters())
        torch.save(model.state_dict(), a.output/'epoch-0.pt')
        outs = [p for n, p in model.named_parameters() if n.startswith('out.')]
        decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith('out.')]; plain = [p for n, p in model.named_parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=DECAY, base=LR), dict(params=plain, weight_decay=0., base=LR), dict(params=outs, weight_decay=0., base=OUT_LR)], lr=LR)
        steps = a.epochs*math.ceil(E/BATCH); step = 0; log = []; skipped = 0; first = None; t0 = time.perf_counter(); init_loss = None

        def positives(e):
            r = int(target[e]); mine = doc_rows[doc_off[doc[e]]:doc_off[doc[e]+1]]
            got = np.unique(np.concatenate([citing.holders(int(c)) for c in citing.ids[citing.offsets[r]:citing.offsets[r+1]]])); return np.setdiff1d(got, mine, assume_unique=True), mine
        def batch_loss(idx):
            pos = torch.zeros(len(idx), rows.R, dtype=torch.bool, device=device); gone = torch.zeros_like(pos)
            for j, e in enumerate(idx):
                pr, mine = positives(int(e)); pos[j, torch.as_tensor(pr, device=device)] = True; gone[j, torch.as_tensor(mine, device=device)] = True
            keep = pos.any(1)
            if not bool(keep.any()): return None, keep
            x, mask = batch_inputs(table, index, ctx[idx], device)
            with torch.autocast('cuda', dtype=torch.bfloat16): q = model(x, mask)
            d = rows.distances(q.float()); logits = (-(model.log_w.exp()[:, None, None]*d).sum(0)/model.log_tau.exp()).masked_fill(gone, -math.inf)
            return (torch.logsumexp(logits, 1)-torch.logsumexp(logits.masked_fill(~pos, -math.inf), 1))[keep].mean(), keep
        model.eval(); probe = np.random.default_rng(SEED-1).permutation(E)[:INIT_BATCHES*BATCH]; tot, n = 0., 0
        with torch.no_grad():
            for g in range(0, len(probe), BATCH):
                l, keep = batch_loss(probe[g:g+BATCH])
                if l is not None: tot += float(l)*int(keep.sum()); n += int(keep.sum())
        init_loss = tot/max(n, 1); print(json.dumps(dict(untrained_loss=init_loss, events=n)), flush=True)
        for epoch in range(a.epochs):
            model.train(); perm = np.random.default_rng(SEED+epoch).permutation(E); total, seen = 0., 0
            for g in range(0, E, BATCH):
                idx = perm[g:g+BATCH]
                if step == 0: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts = time.perf_counter()
                for gr in opt.param_groups: gr['lr'] = gr['base']*min(1., (step+1)/WARMUP)*(.1+.9*.5*(1+math.cos(math.pi*step/steps)))
                loss, keep = batch_loss(idx); skipped += int((~keep).sum())
                if loss is not None:
                    need(bool(torch.isfinite(loss)), 'CITE_QUERY_NONFINITE_LOSS')
                    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step()
                    total += float(loss.detach())*int(keep.sum()); seen += int(keep.sum())
                if step == 0:
                    torch.cuda.synchronize(); first = dict(batch=len(idx), rows=rows.R, seconds=time.perf_counter()-ts, peak_gib=torch.cuda.max_memory_allocated()/2**30); print(json.dumps(dict(first_step=first)), flush=True)
                step += 1
                if step % 200 == 0:
                    rec = dict(step=step, of=steps, epoch=epoch, mean_loss=total/max(seen, 1), tau=float(model.log_tau.detach().exp()), seconds=round(time.perf_counter()-t0)); log.append(rec); print(json.dumps(rec), flush=True); total, seen = 0., 0
            torch.save(model.state_dict(), a.output/f'epoch-{epoch+1}.pt')
        files = {f'epoch-{e}.pt': file_sha(a.output/f'epoch-{e}.pt') for e in range(a.epochs+1)}
        report = dict(schema=SCHEMA, stage='train', events=a.events_pin, features=fr['features'], roster=roster, smoke=bool(a.limit), parameters=params, context=CONTEXT, width=WIDTH, layers=LAYERS,
                      heads=HEADS, epochs=a.epochs, batch=BATCH, lr=LR, out_lr=OUT_LR, warmup=WARMUP, dropout=DROPOUT, untrained_loss=init_loss, seed=SEED, documents=len(order), transitions=E, event_passes_without_positive=skipped, steps=step, first_step=first,
                      sense_weights=dict(initial=w0, final=[float(x) for x in model.log_w.exp()]), tau=float(model.log_tau.exp()), log=log, files=files,
                      own_document_rows='removed from candidates and positives', seconds=dict(read=read_seconds, total=time.perf_counter()-began),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, complete=True, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, parameters=params, weights=report['sense_weights']['final'])), flush=True)
    finally:
        release_lease()


def stage_answers(a):
    from audit.citation_mnlm import Citing
    from audit.citation_scored import scored
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    ev = pinned(a.events, a.events_pin, 'CITE_QUERY_EVENTS_PIN'); tr = pinned(a.train, a.train_pin, 'CITE_QUERY_TRAIN_PIN'); roster = tuple(tr['roster'])
    need(tr['stage'] == 'train' and tr['events'] == a.events_pin and all(file_sha(a.train/n) == s for n, s in tr['files'].items()), 'CITE_QUERY_TRAIN_FILES')
    began = time.perf_counter(); z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); need(file_sha(a.checkable/'report.json') == ev['checkable'], 'CITE_QUERY_CHECKABLE')
    events = scored(z)
    if a.limit: events = events[:a.limit]
    E = len(events); po, ro = cases['prefix_offsets'], cases['reference_offsets']; ctx = np.full((E, CONTEXT), -1, dtype=np.int64)
    for i, e in enumerate(events):
        c = int(z['case'][e]); s = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]])[-CONTEXT:]; ctx[i, CONTEXT-len(s):] = s
    corpus, *_ = prepare(ROOT); need(tuple(corpus.cache.roster) == roster, 'CITE_QUERY_ROSTER'); uids, table = readings(corpus.reader, roster, ctx[ctx >= 0]); index = lambda u: np.searchsorted(uids, u)
    epochs = list(range(tr['epochs']+1)); variants = [f'e{e}|{r}' for e in epochs for r in ('nearest', 'mass')]; K = len(roster)
    top = np.full((len(variants), E, TOP), -1, dtype=np.int32); feats = np.zeros((len(variants), E, 3), dtype=np.float32); loso = np.full((len(variants), E, 2*K), -1, dtype=np.int32)
    gpu_ready(a.output); take_lease('30', 'citation-query-answers')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); citing = Citing(a.events, ev, a.pool, roster, device); rows = Rows(citing); model = QueryModel(K, tr['sense_weights']['initial']).to(device).eval(); t = time.perf_counter()
        with torch.no_grad():
            for ei, e in enumerate(epochs):
                model.load_state_dict(torch.load(a.train/f'epoch-{e}.pt', map_location='cpu', weights_only=True)); wts = model.log_w.exp()[:, None, None]; tau = model.log_tau.exp()
                for g in range(0, E, 32):
                    x, mask = batch_inputs(table, index, ctx[g:g+32], device)
                    with torch.autocast('cuda', dtype=torch.bfloat16): q = model(x, mask)
                    d = wts*rows.distances(q.float()); total = d.sum(0); best, order = torch.topk(total, KEEP, dim=1, largest=False); cites = rows.cites[order]
                    p = torch.softmax(-best/tau, 1); first = cites[:, 0, 0]; share = (cites[:, :NEAR] == first[:, None, None]).any(-1).float().mean(1)
                    mass_first = (p*(cites == first[:, None, None]).any(-1)).sum(1); flat = cites.cpu().numpy(); pc_ = p.cpu().numpy(); sl = slice(g, g+len(flat))
                    feats[2*ei, sl, 0] = mass_first.cpu().numpy(); feats[2*ei, sl, 1] = share.cpu().numpy(); feats[2*ei, sl, 2] = -best[:, 0].cpu().numpy()
                    bl = best[:, 0].tolist()
                    for j in range(len(flat)):
                        fl, pl = flat[j].tolist(), pc_[j].tolist()
                        near = list(dict.fromkeys(x_ for row_ in fl for x_ in row_ if x_ >= 0))[:TOP]; top[2*ei, g+j, :len(near)] = near
                        acc = {}
                        for row_, m_ in zip(fl, pl):
                            for c_ in row_:
                                if c_ >= 0: acc[c_] = acc.get(c_, 0.)+m_
                        ranked = sorted(acc, key=lambda c_: -acc[c_])[:TOP]; top[2*ei+1, g+j, :len(ranked)] = ranked
                        c0 = ranked[0]; feats[2*ei+1, g+j] = (acc[c0], sum(c0 in row_ for row_ in fl[:NEAR])/NEAR, -bl[j])
                    blind = (total[None]-d).argmin(2); alone = d.argmin(2); lo = np.concatenate([rows.cites[blind, 0].T.cpu().numpy(), rows.cites[alone, 0].T.cpu().numpy()], 1)
                    loso[2*ei, sl] = lo; loso[2*ei+1, sl] = lo
                print(json.dumps(dict(epoch=e, seconds=round(time.perf_counter()-t))), flush=True)
    finally:
        release_lease()
    with (a.output/'answers.npz').open('xb') as f:
        np.savez(f, event=events, top=top, features=feats, loso=loso, variants=np.array(variants), feature_names=np.array(['first_mass', 'near_share', 'neg_distance']))
    report = dict(schema=SCHEMA, stage='answers', events=a.events_pin, train=a.train_pin, roster=roster, smoke=bool(a.limit) or tr['smoke'], variants=variants, events_done=E,
                  answers=file_sha(a.output/'answers.npz'), distance='fp16 copy of the int8 index rows; no region; learned sense weights', seconds=time.perf_counter()-began,
                  code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, complete=True, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('train', 'answers'), required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--features', type=Path); p.add_argument('--checkable', type=Path)
    p.add_argument('--train', type=Path); p.add_argument('--train-pin'); p.add_argument('--limit', type=int, default=0); p.add_argument('--epochs', type=int, default=EPOCHS)
    a = p.parse_args(); need(not a.output.exists(), 'CITE_QUERY_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    dict(train=stage_train, answers=stage_answers)[a.stage](a)


if __name__ == '__main__':
    main()
