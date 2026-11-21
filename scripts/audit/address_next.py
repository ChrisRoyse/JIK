"""Five further senses for the address model (#30), built on what v11 and the kernel runs measured. Written 2026-11-13, before
any reading.

What was learned first: (a) a counted sense only works when it compares like with like, and the one thing training buys is the
step from what was just said to what is cited next; (b) no subset of rows answers like the whole store, with or without
counts, so a small memory must be a different kind of memory; (c) the answer is among the candidates on 70% of events but
first on 45%; (d) the constellation's loss disagreed with its own ranking. Outside reading the same day: label prototypes
with a decoupled softmax match per-label classifiers in extreme classification; a trained re-ranker over retrieved candidates
is where citation benchmarks find their gains; nearest-neighbour datastores compress about twofold by merging and no further,
while supervised residual codes keep quality at tens of bytes; closed-form (ridge) learning needs no backward pass.

stage proto     idea 1: the context step is trained to land on AUTHORITY ATOMS, one learned point per authority per lens, in
                place of rows (decoupled softmax over every authority; the epoch of record is the best first answer on
                held-out TRAIN events). The atoms are the whole memory of this sense: a kernel by construction.
                idea 2 (sense `atom-rerank`): the same atoms re-read the candidates the other senses listed, so every
                candidate gets direct evidence instead of only the ranks of the senses that happened to list it.
                idea 5 (in the report): the atoms are residual-quantised (LEVELS codes of CODES per lens) and the sense
                answers development events from the codes alone: memory in bytes against first answer.
stage ridge     idea 3: the same step without gradient descent. Per lens, one ridge solve maps the reading of the sentence
                before a citation onto the reading of the citing sentence; rows are then ranked in the mapped space.
stage document  idea 4: like with like at the scale of the document. A stored document is read as the mean of the sentences
                before its citations; an event is read as the mean of what its document has said so far; the documents
                nearest to it vote with the authorities they cite.
Lenses: the six the v10 measure admitted. Every stage writes senses in the layout the address run reads.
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
import torch.nn.functional as F
from text.constellation_corpus import file_sha, need
from audit.address_ideas import ADMITTED, LMAX, SHRINK, TAU, empty, setup, write_sense

DP, HP, BP, EPOCHS, LRP, SEEDP, HELD, LEVELS, CODES, KDOC = 128, 512, 256, 8, 2e-3, 20261120, 4096, 8, 256, 64


class Proto(nn.Module):
    """Per lens: a tower for context sentences and one point per authority. Standing = lenses added, best context sentence."""
    def __init__(self, widths, T):
        super().__init__(); self.f = nn.ModuleList([nn.Sequential(nn.Linear(w, HP), nn.GELU(), nn.Linear(HP, DP)) for w in widths]); self.A = nn.ParameterList([nn.Parameter(torch.randn(T, DP)*.02) for _ in widths]); self.log_t = nn.Parameter(torch.tensor(math.log(TAU)))

    def forward(self, xs, mask, atoms=None):  # xs per lens (B, l, w), mask (B, l) -> (B, T)
        s = 0.
        for i, x in enumerate(xs):
            A = F.normalize(self.A[i], dim=-1) if atoms is None else atoms[i]; s = s+(F.normalize(self.f[i](x), dim=-1)@A.T).masked_fill(~mask[:, :, None], -2.).amax(1)
        return s/len(xs)


def stage_proto(a):
    from audit.address_whole import answers, load, readings
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.address_model import A as AN
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a, ADMITTED); L, T = c['L'], c['total']+1; tctx, ttgt, _ = c['tr']; pu = c['pool_uids']; tc = tctx[:, -LMAX:]; tp = L.places(np.where(tc >= 0, pu[np.maximum(tc, 0)], -1), tc >= 0); keep = (tp >= 0).any(1); tp, tt = tp[keep], c['pad'][ttgt[keep]]
    Sn = load(a.sense, a.sense_pin, a, 'NEXT_SENSE'); names = list(Sn); nh = len(c['htgt']); events = c['events']; widths = [x.shape[1] for x in L.X]; gpu_ready(a.output); take_lease('30', 'address-next-proto')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEEDP); m = Proto(widths, T).to(device); opt = torch.optim.Adam(m.parameters(), lr=LRP); rng = np.random.default_rng(SEEDP); hc_, _ = readings([answers(Sn[n], n=nh) for n in names], device); cc_, _ = readings([answers(Sn[n], events) for n in names], device)
        off, ids = c['st']['auth_off'], c['st']['auth_ids']; hp3, cp3 = c['hp'][:, -LMAX:], c['cp'][:, -LMAX:]

        def batch(pl):
            mk = torch.from_numpy(pl >= 0).to(device); return [L.take(i, np.where(pl >= 0, pl, 0).ravel(), device).view(len(pl), pl.shape[1], -1) for i in range(L.K)], mk

        @torch.no_grad()
        def answer(pl, cand=None, atoms=None):  # -> lists over every authority, and over the candidates the other senses listed
            n = len(pl); res, rer = empty(n), empty(n); m.eval(); t = float(m.log_t.exp())
            for g in range(0, n, 512):
                xs, mk = batch(pl[g:g+512]); s = m(xs, mk, atoms); B = len(s); has = mk.any(1).cpu().numpy()[:, None]; v, j = torch.topk(s, AN, dim=1)
                res[0][g:g+B] = np.where(has, j.cpu().numpy(), -1); res[1][g:g+B] = np.where(has, (v/t).cpu().numpy(), -1e9); res[2][g:g+B] = np.where(has, v.cpu().numpy(), -2.)
                if cand is not None:
                    cd = torch.from_numpy(cand[g:g+512]).to(device); sc = s.gather(1, cd.clamp(min=0)).masked_fill(cd < 0, -9.); k = min(AN, sc.shape[1]); v, j = torch.topk(sc, k, dim=1); ok = (v > -5).cpu().numpy() & has
                    rer[0][g:g+B, :k] = np.where(ok, cd.gather(1, j).cpu().numpy(), -1); rer[1][g:g+B, :k] = np.where(ok, (v/t).cpu().numpy(), -1e9); rer[2][g:g+B, :k] = np.where(ok, v.cpu().numpy(), -2.)
            m.train(); return res, rer

        def first(auth, rows): return float(np.mean([int(x) in ids[off[r]:off[r+1]] for x, r in zip(auth[:, 0], rows)]))
        hs = rng.permutation(nh)[:HELD]; log = []; best = None; n = len(tp) if not a.limit else min(len(tp), a.limit*20); epochs = EPOCHS if not a.limit else 1
        for ep in range(epochs):
            o = rng.permutation(n); tot = 0.
            for g in range(0, n-BP+1, BP):
                b = o[g:g+BP]; xs, mk = batch(tp[b]); s = m(xs, mk)/m.log_t.exp(); tg = torch.from_numpy(tt[b]).to(device); pos = torch.zeros_like(s, dtype=torch.bool); bi, ji = torch.nonzero(tg >= 0, as_tuple=True); pos[bi, tg[bi, ji]] = True
                neg = torch.logsumexp(s.masked_fill(pos, -math.inf), 1, keepdim=True); loss = F.softplus(neg-s)[pos].mean()  # decoupled softmax: each positive is contrasted with the negatives only
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += float(loss)
            hf = first(answer(hp3[hs])[0][0], c['htgt'][hs]); log.append(dict(epoch=ep+1, loss=tot/max(1, n//BP), held_first=hf)); print(json.dumps(log[-1]), flush=True)
            if best is None or hf > best[0]: best = (hf, ep+1, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()})
        m.load_state_dict(best[2]); hold, hrer = answer(hp3, hc_); coh, crer = answer(cp3, cc_); dev = np.flatnonzero(np.isin(events, c['G']['development_new'])); z = c['z']; toff, tids = z['target_offsets'], z['targets']
        dfirst = lambda auth: float(np.mean([int(x) in tids[toff[e]:toff[e+1]] for x, e in zip(auth[:, 0], events[dev])])); quant = []
        with torch.no_grad():  # idea 5: the atoms as residual codes; the sense answers development events from the codes alone
            atoms = [F.normalize(p, dim=-1) for p in m.A]; rec = [torch.zeros_like(x) for x in atoms]; gen = torch.Generator(device=device).manual_seed(SEEDP)
            for lv in range(LEVELS):
                for i, x in enumerate(atoms):
                    r = x-rec[i]; cb = r[torch.randperm(len(r), generator=gen, device=device)[:CODES]].clone()
                    for _ in range(10):
                        asg = torch.cat([(r[g:g+65536]@cb.T-.5*(cb*cb).sum(1)).argmax(1) for g in range(0, len(r), 65536)]); cnt = torch.bincount(asg, minlength=CODES).float(); new = torch.zeros_like(cb).index_add_(0, asg, r)/cnt.clamp(min=1)[:, None]; cb = torch.where(cnt[:, None] > 0, new, cb)
                    rec[i] = rec[i]+cb[asg]
                if lv+1 in (1, 2, 4, 8):
                    q = answer(cp3[dev], atoms=[F.normalize(x, dim=-1) for x in rec])[0]; quant.append(dict(levels=lv+1, bytes_per_authority=(lv+1)*L.K, memory_megabytes=((lv+1)*L.K*T+LEVELS*CODES*DP*2*L.K)/1e6, development_first_answer=dfirst(q[0]))); print(json.dumps(quant[-1]), flush=True)
        torch.save(best[2], a.output/'proto.pt'); params = sum(p.numel() for p in m.parameters()); mem = T*DP*L.K*2/1e6
    finally:
        release_lease()
    common = dict(lenses=L.names, epochs=log, selected_epoch=best[1], selected_by='best first answer on held-out TRAIN events', parameters=params, atoms=int(T), trained_by_gradient_descent_note='towers and atoms are trained; the rows are not kept')
    write_sense(a, c, 'atom-constellation', hold, coh, began, subdir=True, memory_megabytes_float16=mem, residual_codes=quant, weights=file_sha(a.output/'proto.pt'), **common)
    write_sense(a, c, 'atom-rerank', hrer, crer, began, subdir=True, reads_candidates_of=names, sense_reports=list(a.sense_pin), **common)


def stage_ridge(a):
    from audit.address_answers import Engine
    from audit.address_model import KEEP
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a, ADMITTED); L, S = c['L'], c['S']; tctx, ttgt, _ = c['tr']; pu = c['pool_uids']; ok = tctx[:, -1] >= 0; xp = L.where(pu[tctx[ok, -1]]); yp = c['srow'][ttgt[ok]]
    if a.limit: xp, yp = xp[:a.limit*100], yp[:a.limit*100]
    gpu_ready(a.output); take_lease('30', 'address-next-ridge')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); pad = torch.from_numpy(c['pad']).to(device); W, R = [], []; doff, drows = c['st']['doc_off'], c['st']['doc_rows']
        with torch.no_grad():
            for i in range(L.K):
                w = L.X[i].shape[1]; G = torch.zeros(w, w, device=device, dtype=torch.float64); H = torch.zeros(w, w, device=device, dtype=torch.float64)
                for g in range(0, len(xp), 1 << 16): x = L.take(i, xp[g:g+(1 << 16)], device).double(); G += x.T@x; H += x.T@L.take(i, yp[g:g+(1 << 16)], device).double()
                W.append(torch.linalg.solve(G+SHRINK*torch.trace(G)/w*torch.eye(w, device=device, dtype=torch.float64), H).float()); R.append(torch.cat([L.take(i, c['srow'][g:g+(1 << 17)], device).half() for g in range(0, S, 1 << 17)]))
            eng = Engine.__new__(Engine); eng.device = device; eng.auth = pad; eng.VT = c['total']+1

            def answer(places, own):
                n = len(places); res = empty(n)
                for g in range(0, n, 32):
                    r = places[g:g+32]; B = len(r); mk = torch.from_numpy(r >= 0).to(device); s = sum((F.normalize(L.take(i, np.where(r >= 0, r, 0).ravel(), device)@W[i], dim=-1).half()@R[i].T).float() for i in range(L.K))/L.K
                    s = s.view(B, r.shape[1], S).masked_fill(~mk[:, :, None], -2.).amax(1)
                    if own is not None:
                        lists = [drows[doff[d]:doff[d+1]] for d in own[g:g+32]]; s[torch.from_numpy(np.repeat(np.arange(B), [len(x) for x in lists])).to(device), torch.from_numpy(np.concatenate(lists)).to(device)] = -2.
                    v, rows = torch.topk(s, KEEP, dim=1); au, lm, be, _ = eng.aggregate(v, rows, TAU); res[0][g:g+B] = au.cpu().numpy(); res[1][g:g+B] = lm.cpu().numpy(); res[2][g:g+B] = be.cpu().numpy()
                return res
            hold, coh = answer(c['hp'], c['hdp']), answer(c['cp'], None)
    finally:
        release_lease()
    write_sense(a, c, 'ridge-step', hold, coh, began, pairs=int(len(xp)), lenses=L.names, shrink=SHRINK, trained_by_gradient_descent_note='one closed-form solve per lens', parameters=int(sum(x.numel() for x in W)))


def stage_document(a):
    from audit.address_model import A as AN
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a, ADMITTED); L, T = c['L'], c['total']+1; tctx, ttgt, tdp = c['tr']; pu = c['pool_uids']; mctx = np.concatenate([tctx, c['hctx_all']]); mtgt = np.concatenate([ttgt, c['htgt_all']]); st = c['st']
    mdoc = np.concatenate([tdp, c['hdp_all']]); mp = L.places(np.where(mctx >= 0, pu[np.maximum(mctx, 0)], -1), mctx >= 0); D = len(st['docs']); z, events = c['z'], c['events']
    gpu_ready(a.output); take_lease('30', 'address-next-document')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0)

        @torch.no_grad()
        def means(i, places):  # per event: the sum of the unit readings of its context sentences
            out = torch.zeros(len(places), L.X[i].shape[1], device=device)
            for g in range(0, len(places), 4096):
                r = places[g:g+4096]; x = L.take(i, np.where(r >= 0, r, 0).ravel(), device).view(len(r), r.shape[1], -1); out[g:g+4096] = (x*torch.from_numpy(r >= 0).to(device)[:, :, None]).sum(1)
            return out

        def so_far(v, group, order):  # running sum inside each document, in reading order
            o = np.lexsort((order, group)); g = torch.from_numpy(group[o]).to(device); cs = torch.cumsum(v[torch.from_numpy(o).to(device)], 0); first = torch.from_numpy(np.r_[True, group[o][1:] != group[o][:-1]]).to(device)
            base = torch.zeros_like(cs); idx = torch.nonzero(first).squeeze(1); start = idx[torch.cumsum(first.long(), 0)-1]; base = torch.where((start > 0)[:, None], cs[(start-1).clamp(min=0)], base); out = torch.empty_like(v); out[torch.from_numpy(o).to(device)] = cs-base; return out
        pad = c['pad'][mtgt]; ok = pad >= 0; di = torch.from_numpy(np.repeat(mdoc, ok.sum(1))).to(device); ai = torch.from_numpy(pad[ok]).to(device); M = torch.sparse_coo_tensor(torch.stack([ai, di]), torch.ones(len(ai), device=device), (T, D)).coalesce()
        tot = torch.zeros(D, device=device).index_add_(0, di, torch.ones(len(di), device=device)).clamp(min=1); hgrp, hord = c['hdp'], np.arange(len(c['hdp'])); cgrp, cord = z['case'][events], z['index'][events]; Dn, Hq, Cq = [], [], []
        with torch.no_grad():
            for i in range(L.K):
                v = means(i, mp); Dn.append(F.normalize(torch.zeros(D, v.shape[1], device=device).index_add_(0, torch.from_numpy(mdoc).to(device), v), dim=-1).half()); del v
                Hq.append(F.normalize(so_far(means(i, c['hp']), hgrp, hord), dim=-1).half()); Cq.append(F.normalize(so_far(means(i, c['cp']), cgrp, cord), dim=-1).half())

            def answer(Q, own):
                n = len(Q[0]); res = empty(n)
                for g in range(0, n, 256):
                    s = sum((Q[i][g:g+256]@Dn[i].T).float() for i in range(L.K))/L.K; B = len(s)
                    if own is not None: s[torch.arange(B, device=device), torch.from_numpy(own[g:g+256]).to(device)] = -2.
                    v, d = torch.topk(s, KDOC, dim=1); wt = torch.zeros(B, D, device=device).scatter_(1, d, torch.softmax(v/TAU, 1)/tot[d]); sc = torch.sparse.mm(M, wt.T).T; v, j = torch.topk(sc, AN, dim=1); okk = (v > 0).cpu().numpy()
                    res[0][g:g+B] = np.where(okk, j.cpu().numpy(), -1); res[1][g:g+B] = np.where(okk, v.clamp(min=1e-30).log().cpu().numpy(), -1e9); res[2][g:g+B] = np.where(okk, v.cpu().numpy(), -2.)
                return res
            hold, coh = answer(Hq, c['hdp']), answer(Cq, None)
    finally:
        release_lease()
    write_sense(a, c, 'document-neighbours', hold, coh, began, documents=int(D), nearest_documents=KDOC, lenses=L.names, memory='per stored document, one mean reading per lens and the authorities it cites')


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('proto', 'ridge', 'document'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--embed', type=Path, action='append'); p.add_argument('--embed-pin', action='append')
    p.add_argument('--sense', type=Path, action='append'); p.add_argument('--sense-pin', action='append'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'NEXT_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(proto=stage_proto, ridge=stage_ridge, document=stage_document)[a.stage](a)


if __name__ == '__main__':
    main()
