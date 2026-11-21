"""The model trained on authority atoms, v13 (#30). Written 2026-11-20, before any reading.

Operator, 2026-11-13: "we should be training the model on the atoms". v12 measured that a model whose whole memory is atoms
carries the claim (32.7% first answer against the token model's 17.9%) but (a) its atoms were still improving at the last of
eight epochs, (b) they were trained on six of the eighteen lenses, (c) residual codes fitted after training kept only 71% of
its first answer, and (d) at the strict cutoff (S at 0.8) it fell below the token model: it is right more often but knows it
less well, and the lookup that gives the whole-memory model its confident answers has no atom-side counterpart.

stage train   (a, b) The step of audit/address_next.py (one tower per lens, one learned point per authority per lens,
              decoupled softmax over every authority) on every lens the panel read, trained until the held-out first
              answer has not improved for PATIENCE epochs (at most EPOCHS); the epoch of record is the best one.
              (d) Per lens, the same atoms answer alone (senses `atom-lens-<lens>`): the agreement of eighteen separately
              trained readings is the atom-side evidence of being sure; no flattening, each lens stays a typed reading.
              The `best` entry of every atom sense is the share of probability over all authorities at the trained
              temperature, not a cosine.
              (c) Sense `atom-codes`: each lens's atoms become LEVELS one-byte residual codes; the codebooks (not the
              codes) and a copy of the towers are then trained by the same loss, epoch of record by held-out first
              answer. Its memory is LEVELS bytes per lens per authority plus the codebooks and towers.
              Sense `atom-rerank`: the trained atoms re-read the candidates the other senses listed.
Constants were set once, before any reading, and are not tuned.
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
from audit.address_ideas import LMAX, empty, setup, write_sense
from audit.address_next import BP, CODES, DP, HELD, LEVELS, LRP, Proto

EPOCHS, PATIENCE, EPOCHS_Q, SEEDA = 30, 3, 12, 20261121


def stage_train(a):
    from audit.address_whole import answers, load, readings
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.address_model import A as AN
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); c = setup(a); L, T = c['L'], c['total']+1; tctx, ttgt, _ = c['tr']; pu = c['pool_uids']; tc = tctx[:, -LMAX:]; tp = L.places(np.where(tc >= 0, pu[np.maximum(tc, 0)], -1), tc >= 0); keep = (tp >= 0).any(1); tp, tt = tp[keep], c['pad'][ttgt[keep]]
    need(L.K == 18 or a.limit, 'ATOMS_LENSES_NOT_EIGHTEEN'); Sn = load(a.sense, a.sense_pin, a, 'ATOMS_SENSE'); names = list(Sn); nh = len(c['htgt']); events = c['events']; widths = [x.shape[1] for x in L.X]; gpu_ready(a.output); take_lease('30', 'address-atoms-v13')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEEDA); m = Proto(widths, T).to(device); rng = np.random.default_rng(SEEDA); hc_, _ = readings([answers(Sn[n], n=nh) for n in names], device); cc_, _ = readings([answers(Sn[n], events) for n in names], device)
        off, ids = c['st']['auth_off'], c['st']['auth_ids']; hp3, cp3 = c['hp'][:, -LMAX:], c['cp'][:, -LMAX:]; dev = np.flatnonzero(np.isin(events, c['G']['development_new'])); z = c['z']; toff, tids = z['target_offsets'], z['targets']

        def batch(pl):
            mk = torch.from_numpy(pl >= 0).to(device); return [L.take(i, np.where(pl >= 0, pl, 0).ravel(), device).view(len(pl), pl.shape[1], -1) for i in range(L.K)], mk

        def top(s, t, has, out, g, cand=None):  # one reading -> (auth, log mass, share of probability over every authority)
            B = len(s); ls = torch.log_softmax(s/t, 1)
            if cand is None: v, j = torch.topk(s, AN, dim=1); ok = has
            else:
                cd = torch.from_numpy(cand).to(device); sc = s.gather(1, cd.clamp(min=0)).masked_fill(cd < 0, -9.); k = min(AN, sc.shape[1]); v, jj = torch.topk(sc, k, dim=1); j = cd.gather(1, jj); ok = (v > -5).cpu().numpy() & has
            k = v.shape[1]; out[0][g:g+B, :k] = np.where(ok, j.cpu().numpy(), -1); out[1][g:g+B, :k] = np.where(ok, (v/t).cpu().numpy(), -1e9); out[2][g:g+B, :k] = np.where(ok, ls.gather(1, j.clamp(min=0)).exp().cpu().numpy(), -2.)

        @torch.no_grad()
        def answer(net, pl, cand=None, atoms=None, lenses=False):  # -> the reading over every lens, its rerank of cand, and per lens alone
            n = len(pl); res, rer = empty(n), empty(n); per = [empty(n) for _ in range(L.K)] if lenses else []; net.eval(); t = float(net.log_t.exp())
            for g in range(0, n, 512):
                xs, mk = batch(pl[g:g+512]); has = mk.any(1).cpu().numpy()[:, None]; tot = 0.
                for i, x in enumerate(xs):
                    A = F.normalize(net.A[i], dim=-1) if atoms is None else atoms[i]; s = (F.normalize(net.f[i](x), dim=-1)@A.T).masked_fill(~mk[:, :, None], -2.).amax(1); tot = tot+s
                    if lenses: top(s, t, has, per[i], g)
                tot = tot/L.K; top(tot, t, has, res, g)
                if cand is not None: top(tot, t, has, rer, g, cand[g:g+512])
            net.train(); return res, rer, per

        def first(auth, rows): return float(np.mean([int(x) in ids[off[r]:off[r+1]] for x, r in zip(auth[:, 0], rows)]))
        def dfirst(auth): return float(np.mean([int(x) in tids[toff[e]:toff[e+1]] for x, e in zip(auth[:, 0], events[dev])]))
        hs = rng.permutation(nh)[:HELD]; n = len(tp) if not a.limit else min(len(tp), a.limit*20)

        def fit(net, params, atoms_of, epochs, tag):  # train until held-out first answer stalls for PATIENCE epochs; keep the best epoch
            opt = torch.optim.Adam(params, lr=LRP); log, best, stall = [], None, 0
            for ep in range(epochs):
                o = rng.permutation(n); tot = 0.; t0 = time.perf_counter()
                for g in range(0, n-BP+1, BP):
                    b = o[g:g+BP]; xs, mk = batch(tp[b]); s = net(xs, mk, atoms_of())/net.log_t.exp(); tg = torch.from_numpy(tt[b]).to(device); pos = torch.zeros_like(s, dtype=torch.bool); bi, ji = torch.nonzero(tg >= 0, as_tuple=True); pos[bi, tg[bi, ji]] = True
                    neg = torch.logsumexp(s.masked_fill(pos, -math.inf), 1, keepdim=True); loss = F.softplus(neg-s)[pos].mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); tot += loss.item()
                with torch.no_grad(): at = atoms_of()
                hf = first(answer(net, hp3[hs], atoms=at)[0][0], c['htgt'][hs]); log.append(dict(model=tag, epoch=ep+1, loss=tot/max(1, n//BP), held_first=hf, seconds=time.perf_counter()-t0)); print(json.dumps(log[-1]), flush=True)
                if best is None or hf > best[0]: best, stall = (hf, ep+1, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}), 0
                else: stall += 1
                if stall >= PATIENCE: break
            net.load_state_dict(best[2]); return log, best
        log, best = fit(m, m.parameters(), lambda: None, EPOCHS if not a.limit else 1, 'atoms'); torch.save(best[2], a.output/'atoms.pt')
        hold, hrer, hper = answer(m, hp3, hc_, lenses=True); coh, crer, cper = answer(m, cp3, cc_, lenses=True); full_dev = dfirst(coh[0][dev])

        class Coded(nn.Module):  # the atoms as LEVELS one-byte codes per lens; codebooks trained, codes fixed at their k-means assignment
            def __init__(self):
                super().__init__(); self.cb = nn.ParameterList(); self.codes = []; gen = torch.Generator(device=device).manual_seed(SEEDA)
                with torch.no_grad():
                    for i in range(L.K):
                        x = F.normalize(m.A[i], dim=-1); rec = torch.zeros_like(x); cs = []
                        for _ in range(LEVELS):
                            r = x-rec; cb = r[torch.randperm(len(r), generator=gen, device=device)[:CODES]].clone()
                            for _ in range(10):
                                asg = torch.cat([(r[g:g+65536]@cb.T-.5*(cb*cb).sum(1)).argmax(1) for g in range(0, len(r), 65536)]); cnt = torch.bincount(asg, minlength=CODES).float(); new = torch.zeros_like(cb).index_add_(0, asg, r)/cnt.clamp(min=1)[:, None]; cb = torch.where(cnt[:, None] > 0, new, cb)
                            asg = torch.cat([(r[g:g+65536]@cb.T-.5*(cb*cb).sum(1)).argmax(1) for g in range(0, len(r), 65536)]); rec = rec+cb[asg]; cs.append(asg.to(torch.uint8)); self.cb.append(nn.Parameter(cb))
                        self.codes.append(torch.stack(cs, 1))

                self.idx = [(x.long()+torch.arange(LEVELS, device=device)*CODES) for x in self.codes]

            def atoms(self): return [F.normalize(F.embedding(self.idx[i], torch.cat(list(self.cb[i*LEVELS:(i+1)*LEVELS]))).sum(1), dim=-1) for i in range(L.K)]
        q = Coded(); mq = Proto(widths, 1).to(device); sd = {k: v for k, v in best[2].items() if not k.startswith('A.')}; mq.load_state_dict(sd, strict=False); mq.q = q  # the codebooks belong to the coded model, so its best epoch restores them
        with torch.no_grad(): before = dfirst(answer(mq, cp3[dev], atoms=q.atoms())[0][0])
        qlog, qbest = fit(mq, list(mq.f.parameters())+[mq.log_t]+list(q.cb.parameters()), q.atoms, EPOCHS_Q if not a.limit else 1, 'codes')
        qatoms = q.atoms(); qhold, _, _ = answer(mq, hp3, atoms=qatoms); qcoh, _, _ = answer(mq, cp3, atoms=qatoms); coded_dev = dfirst(qcoh[0][dev])
        params = sum(p.numel() for p in m.parameters()); tower = sum(p.numel() for p in m.f.parameters()); qbytes = LEVELS*L.K*T+LEVELS*CODES*DP*2*L.K+tower*2
    finally:
        release_lease()
    common = dict(lenses=L.names, epochs=log, selected_epoch=best[1], selected_by='best first answer on held-out TRAIN events', parameters=params, atoms=int(T), trained_by_gradient_descent_note='towers and atoms are trained; the rows are not kept')
    write_sense(a, c, 'atom-constellation', hold, coh, began, subdir=True, memory_megabytes_float16=T*DP*L.K*2/1e6, weights=file_sha(a.output/'atoms.pt'), **common)
    write_sense(a, c, 'atom-rerank', hrer, crer, began, subdir=True, reads_candidates_of=names, sense_reports=list(a.sense_pin), **common)
    for i, l in enumerate(L.names): write_sense(a, c, f'atom-lens-{l}', hper[i], cper[i], began, subdir=True, lens=l, memory_megabytes_float16=T*DP*2/1e6, selected_epoch=best[1])
    write_sense(a, c, 'atom-codes', qhold, qcoh, began, subdir=True, lenses=L.names, epochs=qlog, selected_epoch=qbest[1], levels=LEVELS, codes=CODES, bytes_per_authority=LEVELS*L.K, memory_megabytes=qbytes/1e6,
                development_first_answer_full_atoms=full_dev, development_first_answer_codes_before_training=before, development_first_answer_codes=coded_dev, share_of_full_atoms=coded_dev/max(full_dev, 1e-9))


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('train',), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--embed', type=Path, action='append'); p.add_argument('--embed-pin', action='append')
    p.add_argument('--sense', type=Path, action='append'); p.add_argument('--sense-pin', action='append'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(not a.output.exists(), 'ATOMS_OUTPUT_EXISTS'); a.output.mkdir(parents=True); stage_train(a)


if __name__ == '__main__':
    main()
