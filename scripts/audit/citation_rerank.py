"""Second stage for the #30 next-citation task: re-score the first stage's real candidates, and say when to answer.

Written 2026-11-12 after citation-head-to-head-v2 (b76c001c...): the query model (audit/citation_query.py) holds the
right citation among its ten as often as the matched token LM (20.48% against 20.30%), but ranks it first half as
often (8.90% against 17.95%), and its three confidence features separate right from wrong poorly (AUROC 0.786
against 0.933). Nothing here adds a sense, a pretrained weight or a per-citation parameter: every input is a
measurement, by the six frozen lenses, of real TRAIN atoms against the event's context.

First stage (unchanged model; one checkpoint, chosen on the DEVELOPMENT sample by recall@1 of its mass readout):
  FINAL view  the chosen checkpoint's query; E0 view: the same model untrained (the last context sentence's own
  readings, the oracle run's prev1). In each view seven rankings of the citing rows: all six senses together
  (learned weights), and each sense alone. Each ranking keeps its KEEP nearest rows and a softmax mass over them.
Candidates    the CAND citations with the most FINAL mass (all senses). Every candidate is held by a real TRAIN atom.
Per candidate (F numbers): in each view, its mass under the seven rankings, the share of the KEEP rows holding it and
  the reciprocal rank of its nearest holder; the log count of pool rows holding it; its place among the candidates;
  the distance gap of its nearest holder to the nearest row. Per event: the nearest row's distance, the share of
  context present, the entropy of the candidate masses.
Reranker (from scratch): a 2-layer set transformer over the CAND candidates and one NONE token; softmax over
  CAND+1. Trained on NEW transitions (no citation of the true next sentence earlier in the document) of TRAIN
  documents the first stage never trained on (HOLD_DOCS documents after its DOCS in the seeded order), with every
  row of the event's own document removed from the pick; target = the candidates the true next sentence cites, or
  NONE when it cites none of them. The last tenth of those documents is held out and reported.
Answer        candidates in descending reranker score, ten kept. Confidence features handed to the unchanged scorer:
  the first candidate's logit against the rest, its margin over the second, log P(NONE), its FINAL and E0 mass, its
  mean single-sense mass, the nearest row's distance.
Leave-one-sense-out is the first stage pick's (nearest row with one sense's term removed, and one sense alone), as
in citation_query.py; it does not re-run the reranker.
Amendment (2026-11-12, before any query event was scored; see #30): the first run removed own-document rows by
setting each sense term to 1e4, but real weighted distances are about 6.4e4 in total, so those rows became the
nearest instead of absent and the reranker trained on leaked targets (held-out TRAIN 29% first, development no
gain). BIG is now 1e9, and the train-side features report the nearest kept distance so the removal can be read.
Stages: select (development only) -> features --side train -> features --side cohort -> rerank (train, answers,
development reading). The scorer is audit/citation_head_to_head.py unchanged.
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
from audit.citation_query import CONTEXT, DOCS, QueryModel, Rows, batch_inputs, pinned, readings

SCHEMA = 'citation-rerank-v1'
CAND, KEEP, TOP, HOLD_DOCS, BIG = 20, 128, 10, 12000, 1e9
WIDTH, LAYERS, HEADS, EPOCHS, BATCH, LR, DECAY, SEED = 128, 2, 4, 20, 256, 1e-3, .01, 20261112
VIEW = 9; F = 2*VIEW+3; MASS = [v*VIEW+j for v in (0, 1) for j in (0, 3, 4, 5, 6, 7, 8)]
CODE = ('audit/citation_rerank.py', 'audit/citation_query.py', 'audit/citation_mnlm.py', 'audit/citation_events.py', 'audit/citation_scored.py', 'audit/full_snap_pool.py')


def rank(dw, tau):
    best, order = torch.topk(dw, KEEP, dim=1, largest=False); return best, order, torch.softmax(-(best-best[:, :1])/tau, 1)


def candidates(cites, p):
    """cites (B, KEEP, M) citation ids (-1 padded) of the kept rows, p (B, KEEP) -> the CAND ids of most mass (B, CAND; -1 padded) and their mass."""
    ids = cites.flatten(1); m = p[:, :, None].expand(-1, -1, cites.shape[2]).flatten(1); ids, o = ids.sort(1); m = m.gather(1, o)*(ids >= 0)
    new = torch.ones_like(ids, dtype=torch.bool); new[:, 1:] = ids[:, 1:] != ids[:, :-1]; grp = new.cumsum(1)-1
    mass = torch.zeros_like(m).scatter_add_(1, grp, m); gid = torch.full_like(ids, -1).scatter_(1, grp, ids)
    top, j = mass.masked_fill(gid < 0, -1.).topk(CAND, 1); return gid.gather(1, j), top.clamp(min=0.)


def held(cites, cand):
    """(B, KEEP, M), (B, CAND) -> (B, CAND, KEEP): which kept rows hold each candidate."""
    return ((cites[:, None] == cand[:, :, None, None]) & (cand[:, :, None, None] >= 0)).any(-1)


@torch.no_grad()
def measure(models, rows, nhold, x, mask, gone=None):
    """models = (FINAL, E0) or (FINAL,). -> cand (B, CAND), feat (B, CAND, VIEW*len(models)+3), evf (B, 3), loso (B, 2K) of the FINAL pick."""
    K = len(rows.x); per = []
    for m in models:
        with torch.autocast('cuda', dtype=torch.bfloat16): q = m(x, mask)
        d = m.log_w.exp()[:, None, None]*rows.distances(q.float())
        if gone is not None: d = d.masked_fill(gone[None], BIG)
        tau = m.log_tau.exp(); total = d.sum(0); per.append((d, total, tau, [rank(total, tau)]+[rank(d[i], tau) for i in range(K)]))
    d, total, tau, rk = per[0]; best, order, p = rk[0]; cand, cmass = candidates(rows.cites[order], p); valid = cand >= 0; cols = []; gap = None
    for v, (_, _, tau_v, rk_v) in enumerate(per):
        for j, (b, o, pp) in enumerate(rk_v):
            h = held(rows.cites[o], cand); cols.append((h*pp[:, None]).sum(-1))
            if j == 0:
                first = h.float().argmax(-1); cols += [h.float().mean(-1), h.any(-1)/(1+first.float())]
                if v == 0: gap = (b.gather(1, first)-b[:, :1])/tau_v
    place = torch.arange(CAND, device=cand.device)[None].expand_as(cand)/CAND
    feat = torch.stack(cols+[torch.log1p(nhold[cand.clamp(min=0)].float())/10, place, gap], 2)*valid[:, :, None]
    pm = cmass/cmass.sum(1, keepdim=True).clamp(min=1e-9); ent = -(pm*torch.log(pm.clamp(min=1e-9))).sum(1)
    evf = torch.stack([-best[:, 0], mask.float().mean(1), ent], 1)
    loso = torch.cat([rows.cites[(total[None]-d).argmin(2), 0].T, rows.cites[d.argmin(2), 0].T], 1)
    return cand, feat, evf, loso


def load_views(train, tr, epoch, K, device):
    out = []
    for e in (epoch, 0):
        m = QueryModel(K, tr['sense_weights']['initial']).to(device).eval(); m.load_state_dict(torch.load(train/f'epoch-{e}.pt', map_location='cpu', weights_only=True)); out.append(m)
    return out


def cohort_contexts(a, ev, z, events):
    cases = np.load(a.checkable/'cases.npz'); need(file_sha(a.checkable/'report.json') == ev['checkable'], 'CITE_RERANK_CHECKABLE')
    po, ro = cases['prefix_offsets'], cases['reference_offsets']; ctx = np.full((len(events), CONTEXT), -1, dtype=np.int64)
    for i, e in enumerate(events):
        c = int(z['case'][e]); s = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]])[-CONTEXT:]; ctx[i, CONTEXT-len(s):] = s
    return ctx


def targets_of(z):
    toff, tids = z['target_offsets'], z['targets']; tmax = int(np.diff(toff).max()); T = np.full((len(z['case']), tmax), -2, dtype=np.int64)
    for j in range(tmax):
        m = np.diff(toff) > j; T[m, j] = tids[toff[:-1][m]+j]
    return T


def hits(top, T):
    return (top[:, :, None] == T[:, None, :]).any(2) & (top >= 0)


def recalls(top, T):
    h = hits(top, T); return float(h[:, 0].mean()), float(h[:, :TOP].any(1).mean())


def gpu(a, name):
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease
    gpu_ready(a.output); take_lease('30', name); torch.cuda.set_device(0); return 'cuda:0'


def code():
    return {n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}


def stage_select(a):
    """Development only: recall@1/@10 of the first stage's mass readout for each offered checkpoint; the highest recall@1 is chosen (ties: the first offered)."""
    from audit.citation_mnlm import Citing
    from audit.citation_scored import groups
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from claims.process_conditions import write_committed
    from lenscommon import release_lease
    ev = pinned(a.events, a.events_pin, 'CITE_RERANK_EVENTS_PIN'); z = np.load(a.events/'events.npz'); dev = groups(z)['development_new']
    if a.limit: dev = dev[:a.limit]
    offered = []
    for item in a.offer.split(','):
        path, epoch = item.rsplit(':', 1); path = Path(path); tr = json.loads((path/'report.json').read_bytes()); need(tr['stage'] == 'train' and tr['events'] == a.events_pin and tr['complete'], 'CITE_RERANK_OFFER')
        need(file_sha(path/f'epoch-{epoch}.pt') == tr['files'][f'epoch-{epoch}.pt'], 'CITE_RERANK_OFFER_FILE'); offered.append((path, int(epoch), tr))
    roster = tuple(offered[0][2]['roster']); ctx = cohort_contexts(a, ev, z, dev); T = targets_of(z)[dev]; corpus, *_ = prepare(ROOT)
    uids, table = readings(corpus.reader, roster, ctx[ctx >= 0]); index = lambda u: np.searchsorted(uids, u)
    device = gpu(a, 'citation-rerank-select'); out = []
    try:
        citing = Citing(a.events, ev, a.pool, roster, device); rows = Rows(citing); nhold = torch.from_numpy(np.diff(citing.inv_off)).to(device)
        for path, epoch, tr in offered:
            models = load_views(path, tr, epoch, len(roster), device)[:1]; top = np.empty((len(dev), CAND), dtype=np.int64)
            for g in range(0, len(dev), 32):
                x, mask = batch_inputs(table, index, ctx[g:g+32], device); top[g:g+32] = measure(models, rows, nhold, x, mask)[0].cpu().numpy()
            r1, r10 = recalls(top, T); out.append(dict(train=str(path), train_pin=file_sha(path/'report.json'), epoch=epoch, recall_at_1=r1, recall_at_10=r10)); print(json.dumps(out[-1]), flush=True)
    finally:
        release_lease()
    best = max(range(len(out)), key=lambda i: (out[i]['recall_at_1'], -i))
    report = dict(schema=SCHEMA, stage='select', events=a.events_pin, development_events=int(len(dev)), smoke=bool(a.limit), offered=out, chosen=out[best],
                  rule='highest development recall@1 of the mass readout; ties to the first offered', code=code(), complete=True, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, chosen=out[best])), flush=True)


def stage_features(a):
    from audit.citation_mnlm import Citing
    from audit.citation_scored import scored
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from claims.process_conditions import write_committed
    from lenscommon import release_lease
    from model.legal_complete_answer_plan import SIDES
    ev = pinned(a.events, a.events_pin, 'CITE_RERANK_EVENTS_PIN'); sel = pinned(a.select, a.select_pin, 'CITE_RERANK_SELECT_PIN'); need(sel['stage'] == 'select' and sel['events'] == a.events_pin, 'CITE_RERANK_SELECT')
    ch = sel['chosen']; train = Path(ch['train']); tr = pinned(train, ch['train_pin'], 'CITE_RERANK_TRAIN_PIN'); roster = tuple(tr['roster']); K = len(roster); need(tr['documents'] <= DOCS, 'CITE_RERANK_STAGE1_DOCS')
    began = time.perf_counter(); corpus, *_ = prepare(ROOT); need(tuple(corpus.cache.roster) == roster, 'CITE_RERANK_ROSTER'); pc = np.load(a.events/'pool-citing.npz'); off, ids = pc['offsets'], pc['citations']
    extra = {}; left_out = 0; order = []
    if a.side == 'cohort':
        z = np.load(a.events/'events.npz'); events = scored(z)
        if a.limit: events = events[:a.limit]
        ctx = cohort_contexts(a, ev, z, events); extra['event'] = events
    else:
        pool = json.loads(Path(json.loads((a.pool/'report.json').read_bytes())['pool']['path']).read_bytes()); row_uids = np.load(Path(pool['vectors']['path'])/'uids.npy')[pc['rows']]; mapping = corpus.source.mapping
        row_of = np.full(int(max(row_uids.max(), mapping.max()))+1, -1, dtype=np.int64); row_of[row_uids] = np.arange(len(row_uids))
        train_side = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); order = [int(d) for d in np.random.default_rng(ORDER_SEED).permutation(train_side)[DOCS:DOCS+(a.limit or HOLD_DOCS)]]
        ctx, target, doc, doc_rows, doc_off = [], [], [], [], [0]
        for k, d in enumerate(order):
            row = corpus.rows[d]; lo, hi, s = int(row['start']), int(row['stop']), int(row['answer_start']); u = np.asarray(mapping[lo:hi], dtype=np.int64); r = row_of[u]
            mine = np.unique(r[r >= 0]); doc_rows.append(mine); doc_off.append(doc_off[-1]+len(mine)); seen = set()
            for p in np.flatnonzero(r >= 0):
                cs = ids[off[r[p]]:off[r[p]+1]].tolist()
                if p >= s-lo and p > 0:
                    if seen.intersection(cs): left_out += 1
                    else:
                        c = np.full(CONTEXT, -1, dtype=np.int64); got = u[max(0, p-CONTEXT):p]; c[CONTEXT-len(got):] = got; ctx.append(c); target.append(r[p]); doc.append(k)
                seen.update(cs)
        ctx = np.stack(ctx); target = np.array(target); doc = np.array(doc); doc_rows = np.concatenate(doc_rows); doc_off = np.array(doc_off); extra.update(doc=doc, documents=np.array(order))
    E = len(ctx); uids, table = readings(corpus.reader, roster, ctx[ctx >= 0]); index = lambda u: np.searchsorted(uids, u)
    cand = np.empty((E, CAND), dtype=np.int32); feat = np.empty((E, CAND, F), dtype=np.float32); evf = np.empty((E, 3), dtype=np.float32); loso = np.empty((E, 2*K), dtype=np.int32); pos = np.zeros((E, CAND), dtype=bool)
    device = gpu(a, f'citation-rerank-features-{a.side}')
    try:
        citing = Citing(a.events, ev, a.pool, roster, device); rows = Rows(citing); nhold = torch.from_numpy(np.diff(citing.inv_off)).to(device); models = load_views(train, tr, ch['epoch'], K, device); t = time.perf_counter()
        if a.side == 'train': need(np.array_equal(citing.uids, row_uids), 'CITE_RERANK_ROWS')
        for g in range(0, E, 32):
            x, mask = batch_inputs(table, index, ctx[g:g+32], device); gone = None; n = len(x)
            if a.side == 'train':
                gone = torch.zeros(n, rows.R, dtype=torch.bool, device=device)
                for j in range(n): gone[j, torch.as_tensor(doc_rows[doc_off[doc[g+j]]:doc_off[doc[g+j]+1]], device=device)] = True
            c, f, e, l = measure(models, rows, nhold, x, mask, gone)
            if a.side == 'train':
                tc = rows.cites[torch.as_tensor(target[g:g+n], device=device)]; pos[g:g+n] = ((c[:, :, None] == tc[:, None, :]) & (c[:, :, None] >= 0)).any(-1).cpu().numpy()
            cand[g:g+n] = c.cpu().numpy(); feat[g:g+n] = f.cpu().numpy(); evf[g:g+n] = e.cpu().numpy(); loso[g:g+n] = l.cpu().numpy()
            if g % 6400 == 0: print(json.dumps(dict(done=g, of=E, seconds=round(time.perf_counter()-t))), flush=True)
    finally:
        release_lease()
    need(bool(np.isfinite(feat).all() and np.isfinite(evf).all()), 'CITE_RERANK_NONFINITE')
    with (a.output/'features.npz').open('xb') as fh: np.savez(fh, cand=cand, feat=feat, evf=evf, loso=loso, pos=pos, **extra)
    report = dict(schema=SCHEMA, stage='features', side=a.side, events=a.events_pin, select=a.select_pin, stage1=ch, roster=roster, smoke=bool(a.limit), events_done=E, candidates=CAND, keep=KEEP, features=F,
                  files={'features.npz': file_sha(a.output/'features.npz')}, seconds=time.perf_counter()-began, code=code(), complete=True, acceptance='author-checked')
    if a.side == 'train':
        report.update(documents=len(order), documents_from=DOCS, repeat_transitions_left_out=left_out, positive_among_candidates=float(pos.any(1).mean()), positive_first=float(pos[:, 0].mean()), own_document_rows='removed from the pick', nearest_distance=dict(median=float(np.median(-evf[:, 0])), maximum=float((-evf[:, 0]).max())))
        need(float((-evf[:, 0]).max()) < BIG/10, 'CITE_RERANK_OWN_ROWS_KEPT')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, events=E)), flush=True)


class Reranker(nn.Module):
    def __init__(self, fin, gin):
        super().__init__(); self.inp = nn.Sequential(nn.Linear(fin+gin, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)); self.none = nn.Parameter(torch.zeros(WIDTH)); self.ev = nn.Linear(gin, WIDTH)
        layer = nn.TransformerEncoderLayer(WIDTH, HEADS, 4*WIDTH, 0., batch_first=True, norm_first=True, activation='gelu')
        self.enc = nn.TransformerEncoder(layer, LAYERS, enable_nested_tensor=False); self.norm = nn.LayerNorm(WIDTH); self.head = nn.Linear(WIDTH, 1)

    def forward(self, feat, evf, valid):
        """-> logits (B, 1+CAND); index 0 is NONE; absent candidates are -inf."""
        B, C, _ = feat.shape; t = torch.cat([(self.none+self.ev(evf))[:, None], self.inp(torch.cat([feat, evf[:, None].expand(B, C, -1)], 2))], 1)
        m = torch.cat([torch.ones(B, 1, dtype=torch.bool, device=feat.device), valid], 1); return self.head(self.norm(self.enc(t, src_key_padding_mask=~m))).squeeze(-1).masked_fill(~m, -math.inf)


def widen(feat):
    return np.concatenate([feat, np.log(feat[:, :, MASS]+1e-4)], 2)


def stage_rerank(a):
    from audit.citation_scored import groups
    from claims.process_conditions import write_committed
    from lenscommon import release_lease
    from sklearn.metrics import roc_auc_score
    ft = pinned(a.train_features, a.train_features_pin, 'CITE_RERANK_TF_PIN'); fc = pinned(a.cohort_features, a.cohort_features_pin, 'CITE_RERANK_CF_PIN'); pinned(a.events, a.events_pin, 'CITE_RERANK_EVENTS_PIN')
    need(ft['side'] == 'train' and fc['side'] == 'cohort' and ft['select'] == fc['select'] and ft['events'] == fc['events'] == a.events_pin, 'CITE_RERANK_FEATURES')
    for d, r in ((a.train_features, ft), (a.cohort_features, fc)): need(file_sha(d/'features.npz') == r['files']['features.npz'], 'CITE_RERANK_FEATURES_FILE')
    began = time.perf_counter(); zt = np.load(a.train_features/'features.npz'); zc = np.load(a.cohort_features/'features.npz')
    X = widen(zt['feat']); G = zt['evf']; V = zt['cand'] >= 0; P = zt['pos']; doc = zt['doc']; cut = int(.9*(int(doc.max())+1)); fit = np.flatnonzero(doc < cut); val = np.flatnonzero(doc >= cut)
    mu, sd = X[fit][V[fit]].mean(0), X[fit][V[fit]].std(0)+1e-6; gmu, gsd = G[fit].mean(0), G[fit].std(0)+1e-6
    device = gpu(a, 'citation-rerank'); torch.manual_seed(SEED)
    try:
        def ten(f, g, v):
            return (torch.from_numpy(((f-mu)/sd*v[:, :, None]).astype(np.float32)).to(device), torch.from_numpy(((g-gmu)/gsd).astype(np.float32)).to(device), torch.from_numpy(v).to(device))
        model = Reranker(X.shape[2], G.shape[1]).to(device); params = sum(p.numel() for p in model.parameters()); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
        steps = EPOCHS*math.ceil(len(fit)/BATCH); step = 0; log = []

        def logits_of(idx, Xs, Gs, Vs):
            out = []
            with torch.no_grad():
                for g in range(0, len(idx), 2048):
                    i = idx[g:g+2048]; out.append(model(*ten(Xs[i], Gs[i], Vs[i])).float().cpu())
            return torch.cat(out).numpy()

        def loss_of(lg, pos):
            tgt = torch.cat([~pos.any(1, keepdim=True), pos], 1); return (torch.logsumexp(lg, 1)-torch.logsumexp(lg.masked_fill(~tgt, -math.inf), 1)).mean()

        def held_out():
            model.eval(); lg = logits_of(val, X, G, V); pos = P[val]; first = lg[:, 1:].argmax(1); r1 = pos[np.arange(len(val)), first]
            l = float(loss_of(torch.from_numpy(lg), torch.from_numpy(pos))); model.train()
            return dict(held_out_loss=l, stage1_first=float(pos[:, 0].mean()), reranked_first=float(r1.mean()), among_candidates=float(pos.any(1).mean()))
        log.append(dict(epoch=0, **held_out())); print(json.dumps(log[-1]), flush=True)
        for epoch in range(EPOCHS):
            perm = np.random.default_rng(SEED+epoch).permutation(fit); total = 0.
            for g in range(0, len(perm), BATCH):
                i = perm[g:g+BATCH]
                for gr in opt.param_groups: gr['lr'] = LR*min(1., (step+1)/200)*.5*(1+math.cos(math.pi*step/steps))
                loss = loss_of(model(*ten(X[i], G[i], V[i])), torch.from_numpy(P[i]).to(device)); need(bool(torch.isfinite(loss)), 'CITE_RERANK_NONFINITE_LOSS')
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); step += 1; total += float(loss.detach())*len(i)
            log.append(dict(epoch=epoch+1, train_loss=total/len(perm), **held_out())); print(json.dumps(log[-1]), flush=True)
        model.eval(); torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, gmu=gmu, gsd=gsd), a.output/'reranker.pt')
        Xc = widen(zc['feat']); cand = zc['cand'].astype(np.int64); E = len(cand); lg = logits_of(np.arange(E), Xc, zc['evf'], cand >= 0)
    finally:
        release_lease()
    cl = lg[:, 1:]; order = np.argsort(-cl, 1, kind='stable'); ranked = np.take_along_axis(cand, order, 1); sl = np.take_along_axis(cl, order, 1); top = ranked[:, :TOP].astype(np.int32)

    def lse(x):
        m = x.max(1); return np.log(np.exp(x-m[:, None]).sum(1))+m
    fx = zc['feat'][np.arange(E), order[:, 0]]; second = np.where(np.isfinite(sl[:, 1]), sl[:, 1], sl[:, 0]-20.)
    conf = np.stack([sl[:, 0]-lse(np.concatenate([lg[:, :1], sl[:, 1:]], 1)), sl[:, 0]-second, lg[:, 0]-lse(lg), fx[:, 0], fx[:, VIEW], fx[:, 3:VIEW].mean(1), zc['evf'][:, 0]], 1).astype(np.float32)
    need(bool((top[:, 0] >= 0).all() and np.isfinite(conf).all()), 'CITE_RERANK_ANSWER')
    names = ['first_logit_vs_rest', 'margin_over_second', 'log_p_none', 'final_mass', 'e0_mass', 'mean_sense_mass', 'neg_distance']
    with (a.output/'answers.npz').open('xb') as fh:
        np.savez(fh, event=zc['event'], top=top[None], features=conf[None], loso=zc['loso'][None], variants=np.array(['rerank']), feature_names=np.array(names))
    # development reading only: no query event is read here
    z = np.load(a.events/'events.npz'); dev = groups(z)['development_new']; where = np.full(len(z['case']), -1, dtype=np.int64); where[zc['event']] = np.arange(E); w = where[dev]; w = w[w >= 0]; T = targets_of(z)[zc['event'][w]]
    s1, s10 = recalls(cand[w], T); r1, r10 = recalls(top[w].astype(np.int64), T); right = hits(top[w].astype(np.int64), T)[:, 0]
    development = dict(events=int(len(w)), stage1=dict(recall_at_1=s1, recall_at_10=s10), reranked=dict(recall_at_1=r1, recall_at_10=r10), among_candidates=float(hits(cand[w], T).any(1).mean()),
                       auroc_first_logit=float(roc_auc_score(right, conf[w, 0])) if right.min() != right.max() else None)
    report = dict(schema=SCHEMA, stage='answers', events=a.events_pin, train_features=a.train_features_pin, cohort_features=a.cohort_features_pin, stage1=fc['stage1'], roster=fc['roster'], smoke=bool(ft['smoke'] or fc['smoke']),
                  variants=['rerank'], events_done=E, parameters=params, width=WIDTH, layers=LAYERS, epochs=EPOCHS, batch=BATCH, lr=LR, seed=SEED, fit_events=int(len(fit)), held_out_events=int(len(val)), log=log,
                  development=development, answers=file_sha(a.output/'answers.npz'), reranker=file_sha(a.output/'reranker.pt'), feature_names=names, seconds=time.perf_counter()-began, code=code(), complete=True, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, development=development)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('select', 'features', 'rerank'), required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--pool', type=Path); p.add_argument('--checkable', type=Path); p.add_argument('--offer'); p.add_argument('--select', type=Path); p.add_argument('--select-pin')
    p.add_argument('--side', choices=('train', 'cohort')); p.add_argument('--train-features', type=Path); p.add_argument('--train-features-pin')
    p.add_argument('--cohort-features', type=Path); p.add_argument('--cohort-features-pin'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'CITE_RERANK_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    dict(select=stage_select, features=stage_features, rerank=stage_rerank)[a.stage](a)


if __name__ == '__main__':
    main()
