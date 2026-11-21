"""Constellation sense for the address model (#30 v8): the panel's lenses answer together, not one at a time.

Operator, 2026-11-12: "a single vector is an index, an array or group of vectors like constellation is where meaning is
derived." Until v7 each lens had its own towers and its own loss, answered alone, and the ranked lists were fused afterwards,
so every lens learned the same answers from the same transitions. Here one loss is put on the whole constellation:

  typed branches  one context tower and one row tower per lens (audit/address_model.py Tower), as before; nothing is averaged
                  or concatenated across lenses before a branch has read its own slot;
  landing         for a context and a stored row, lens i's reading is the best cosine between the context's last C sentences
                  and the row in lens i's space: a K-vector, one typed entry per lens (where the row lands in every lens);
  joint standing  softmax-weighted sum of the K entries plus a bounded interaction term over the K-vector
                  (0.5*tanh(MLP)), so the standing depends on the pattern across lenses, in [-1.5, 1.5];
  training        from scratch, one InfoNCE loss on the joint standing over the same TRAIN transitions, own document removed.
                  The weights of record are those of the epoch with the best first answer on held-out TRAIN events (the
                  whole store ranked, own document removed; v10). v8 kept the last epoch; v9 kept the lowest held-out loss,
                  which ranked worse. No cohort event is read in training or in that choice.
Answers are aggregated over the store exactly as a single sense's are (Engine.aggregate) and written in the extra-sense
format, sense name `constellation`. The readings come from the pinned embed stages of audit/address_panel.py (several
--embed/--embed-pin; their sentence tables must be identical). GPU; one lease.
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

SCHEMA = 'address-joint-v3'
NEG_J, HJ, NAME, QB, RC = 16384, 16, 'constellation', 16, 1 << 17
CODE = ('audit/address_joint.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/citation_scored.py')


def code(): return {n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}


class Banks:
    """Several embed stages read as one panel."""
    def __init__(self, a, st, pool_uids, device):
        from audit.address_panel import Bank
        self.b = [Bank(argparse.Namespace(**{**vars(a), 'embed': e, 'embed_pin': p}), st, pool_uids, device) for e, p in zip(a.embed, a.embed_pin)]
        need(all(len(x.uids) == len(self.b[0].uids) and bool((x.uids == self.b[0].uids).all()) for x in self.b), 'JOINT_SENTENCE_TABLES_DIFFER')
        self.names = [n for x in self.b for n in x.names]; self.widths = [w for x in self.b for w in x.widths]; self.R = [r for x in self.b for r in x.R]; need(len(set(self.names)) == len(self.names), 'JOINT_LENS_TWICE')
        self.S, self.kind, self.auth, self.places = self.b[0].S, self.b[0].kind, self.b[0].auth, self.b[0].places

    def ctx(self, where, B): return [v for x in self.b for v in x.ctx(where, B)]


class Joint(nn.Module):
    def __init__(self, widths):
        from audit.address_panel import Panel
        super().__init__(); K = len(widths); self.panel = Panel(widths); self.a = nn.Parameter(torch.zeros(K)); self.h1 = nn.Linear(K, HJ); self.h2 = nn.Linear(HJ, 1); self.log_t = nn.Parameter(torch.tensor(math.log(.05)))
        nn.init.zeros_(self.h2.weight); nn.init.zeros_(self.h2.bias)

    def standing(self, L):  # (..., K) landings -> (...) joint standing
        return (L*torch.softmax(self.a, 0)).sum(-1)+.5*torch.tanh(self.h2(F.gelu(self.h1(L))).squeeze(-1))


def stage_train(a):
    from audit.address_model import BATCH, CLIP, DECAY, EPOCHS, LR, POS, SEED, WA, WARMUP
    from audit.address_panel import sources
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, (ctx, tgt, dp), (hctx, htgt, hdp) = sources(a); E = len(tgt); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']
    gpu_ready(a.output); take_lease('30', 'address-joint-train')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEED); bank = Banks(a, st, pool_uids, device); K = len(bank.names); S = bank.S; model = Joint(bank.widths).to(device); P = model.panel
        with torch.no_grad():
            probe = torch.from_numpy(np.random.default_rng(SEED).choice(S, min(S, 100000), replace=False)).to(device)
            for i in range(K): xs = bank.R[i][probe].float(); P.mu[i].copy_(xs.mean(0)); P.sd[i] = (xs-xs.mean(0)).pow(2).mean().sqrt()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad); decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]; plain = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=DECAY), dict(params=plain, weight_decay=0.)], lr=LR); epochs = 1 if a.limit else EPOCHS; steps = epochs*math.ceil(E/BATCH)
        off, ids = st['auth_off'], st['auth_ids']; docflag = np.full(S, -1, dtype=np.int64); doff, drows = st['doc_off'], st['doc_rows']; order = np.argsort(ids, kind='stable'); inv_rows = np.repeat(np.arange(S), np.diff(off))[order]; inv_off = np.searchsorted(ids[order], np.arange(total+1))
        cw = bank.places(pool_uids[np.maximum(ctx, 0)], ctx >= 0); hw = bank.places(pool_uids[np.maximum(hctx, 0)], hctx >= 0)

        def loss(idx, ectx, etgt, edp, rng):
            B = len(idx); dps = edp[idx]
            for d in np.unique(dps): docflag[drows[doff[d]:doff[d+1]]] = d
            pos_rows, tg = [], np.full((B, WA), -9, dtype=np.int64)
            for j, e in enumerate(idx):
                au = ids[off[etgt[e]]:off[etgt[e]+1]][:WA]; tg[j, :len(au)] = au; h = np.concatenate([inv_rows[inv_off[x]:inv_off[x+1]] for x in au])
                if len(h) > 4*POS: h = h[rng.integers(0, len(h), 4*POS)]
                h = np.unique(h[docflag[h] != dps[j]]); pos_rows.append(rng.permutation(h)[:POS])
            cand = np.unique(np.concatenate(pos_rows+[rng.integers(0, S, NEG_J)])); flag = torch.from_numpy(docflag[cand]).to(device)
            for d in np.unique(dps): docflag[drows[doff[d]:doff[d+1]]] = -1
            cg = torch.from_numpy(cand).to(device); own = flag[None] == torch.from_numpy(dps).to(device)[:, None]; ap = bank.auth[cg]; tgt_g = torch.from_numpy(tg).to(device)
            pos = torch.cat([(ap[None, :, :, None] == tgt_g[g:g+32, None, None, :]).any(3).any(2) for g in range(0, B, 32)]) & ~own; keep = pos.any(1)
            r = ectx[idx]; m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                L = torch.stack([torch.einsum('bcd,nd->bcn', P.ctx(i, xs[i]), P.row(i, bank.R[i][cg], bank.kind[cg])).masked_fill(~mask[:, :, None], -2.).amax(1) for i in range(K)], -1); j = model.standing(L)
            sim = (j.float()/model.log_t.exp()).masked_fill(own, -math.inf)
            return (torch.logsumexp(sim, 1)-torch.logsumexp(sim.masked_fill(~pos, -math.inf), 1))[keep].mean(), int(keep.sum())

        def held_out():
            model.eval(); rng = np.random.default_rng(SEED-2); tot, n = 0., 0
            with torch.no_grad():
                for g in range(0, min(len(htgt), 8*BATCH), BATCH):
                    l, k = loss(np.arange(g, min(g+BATCH, len(htgt))), hw, htgt, hdp, rng)
                    if k: tot += float(l)*k; n += k
            model.train(); return tot/max(n, 1)

        def held_first():  # first answer on the held-out TRAIN events the loss is read on: the whole store ranked, own document removed
            from audit.address_answers import Engine
            from audit.address_model import KEEP, C, D
            model.eval(); eng = Engine.__new__(Engine); eng.device = device; eng.auth = bank.auth; eng.VT = total+1; n = min(len(htgt), 8*BATCH); hit = 0; torch.cuda.empty_cache()
            with torch.no_grad():
                with torch.autocast('cuda', dtype=torch.bfloat16): Gm = [torch.cat([P.row(i, bank.R[i][g:g+65536], bank.kind[g:g+65536]) for g in range(0, S, 65536)]).half() for i in range(K)]
                for g in range(0, n, QB):
                    r = hw[g:g+QB]; B = len(r); m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device); sc = torch.empty(B, S, device=device)
                    with torch.autocast('cuda', dtype=torch.bfloat16): pts = [P.ctx(i, xs[i]).reshape(B*C, D).half() for i in range(K)]
                    for q in range(0, S, RC):
                        L = torch.stack([(pts[i]@Gm[i][q:q+RC].T).view(B, C, -1).masked_fill(~mask[:, :, None], -2.).amax(1) for i in range(K)], -1)
                        with torch.autocast('cuda', dtype=torch.bfloat16): sc[:, q:q+RC] = model.standing(L).float()
                    lists = [drows[doff[d]:doff[d+1]] for d in hdp[g:g+QB]]; sc[torch.from_numpy(np.repeat(np.arange(B), [len(x) for x in lists])).to(device), torch.from_numpy(np.concatenate(lists)).to(device)] = -2.
                    vals, rows = torch.topk(sc, KEEP, dim=1); au = eng.aggregate(vals, rows, float(model.log_t.exp()))[0][:, 0].cpu().numpy(); hit += sum(int(au[j] in ids[off[htgt[g+j]]:off[htgt[g+j]+1]]) for j in range(B))
            del Gm; torch.cuda.empty_cache(); model.train(); return hit/n
        log = [dict(epoch=0, held_out=held_out())]; print(json.dumps(log[-1]), flush=True); step = 0; t0 = time.perf_counter(); best = None; torch.cuda.reset_peak_memory_stats()
        for epoch in range(epochs):
            rng = np.random.default_rng(SEED+epoch); perm = rng.permutation(E); run, seen = 0., 0
            for g in range(0, E, BATCH):
                for gr in opt.param_groups: gr['lr'] = LR*min(1., (step+1)/WARMUP)*(.05+.95*.5*(1+math.cos(math.pi*step/steps)))
                l, k = loss(perm[g:g+BATCH], cw, tgt, dp, rng)
                if k: need(bool(torch.isfinite(l)), 'JOINT_NONFINITE_LOSS'); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP*math.sqrt(K)); opt.step(); run += float(l); seen += 1
                step += 1
                if step % 500 == 0: print(json.dumps(dict(step=step, of=steps, epoch=epoch, loss=round(run/max(seen, 1), 4), seconds=round(time.perf_counter()-t0))), flush=True); run, seen = 0., 0
                if a.limit and step >= max(60, a.limit//10): break
            log.append(dict(epoch=epoch+1, held_out=held_out(), held_first=held_first(), peak_gib=round(torch.cuda.max_memory_allocated()/2**30, 2))); print(json.dumps(log[-1]), flush=True)
            if best is None or log[-1]['held_first'] > best[0]: best = (log[-1]['held_first'], epoch+1, {k: v.detach().clone() for k, v in model.state_dict().items()})
        model.load_state_dict(best[2]); torch.save(model.state_dict(), a.output/'joint.pt')
        report = dict(schema=SCHEMA, stage='train', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, embed=list(a.embed_pin), lenses=bank.names, widths=bank.widths, parameters=params, interaction_hidden=HJ,
                      epochs=epochs, selected_epoch=best[1], selected_by='best first answer on held-out TRAIN events (earliest on a tie)', batch=BATCH, negatives=NEG_J, positives=POS, lr=LR, seed=SEED, transitions=E, steps=step, log=log, tau=float(model.log_t.exp()), lens_weights=dict(zip(bank.names, torch.softmax(model.a, 0).tolist())),
                      file=file_sha(a.output/'joint.pt'), own_document_rows='removed from candidates and positives', seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, parameters=params, lens_weights=report['lens_weights'])), flush=True)
    finally:
        release_lease()


def stage_answer(a):
    from audit.address_answers import Engine
    from audit.address_model import A, KEEP, TOP, C, D, pinned
    from audit.address_panel import cohort, sources
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, _, (hctx, htgt, hdp) = sources(a); z, G, events, cctx = cohort(a); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']
    tr = pinned(a.train, a.train_pin, 'JOINT_TRAIN_PIN'); need(tr['stage'] == 'train' and tr['embed'] == list(a.embed_pin) and tr['store'] == a.store_pin and file_sha(a.train/'joint.pt') == tr['file'] and (a.limit or not tr['smoke']), 'JOINT_TRAIN')
    if a.limit: hctx, htgt, hdp = hctx[:a.limit], htgt[:a.limit], hdp[:a.limit]
    gpu_ready(a.output); take_lease('30', 'address-joint-answer')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); bank = Banks(a, st, pool_uids, device); K = len(bank.names); model = Joint(bank.widths).to(device).eval(); model.load_state_dict(torch.load(a.train/'joint.pt', map_location=device, weights_only=True)); P = model.panel
        eng = Engine.__new__(Engine); eng.device = device; eng.auth = bank.auth; eng.VT = total+1; doff, drows = st['doc_off'], st['doc_rows']; toff, tids = z['target_offsets'], z['targets']; off, ids = st['auth_off'], st['auth_ids']; S = bank.S
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            Gm = [torch.cat([P.row(i, bank.R[i][g:g+65536], bank.kind[g:g+65536]) for g in range(0, S, 65536)]).half() for i in range(K)]
        bank.R = None
        for x in bank.b: x.R = None
        torch.cuda.empty_cache(); tau = float(model.log_t.exp())

        def sweep(places, own_docs, tag):
            n = len(places); au_, lm_, be_ = np.full((n, A), -1, dtype=np.int32), np.full((n, A), -1e9, dtype=np.float32), np.full((n, A), -2., dtype=np.float32); t = time.perf_counter()
            with torch.no_grad():
                for g in range(0, n, QB):
                    r = places[g:g+QB]; B = len(r); m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device); sc = torch.empty(B, S, device=device)
                    with torch.autocast('cuda', dtype=torch.bfloat16): pts = [P.ctx(i, xs[i]).reshape(B*C, D).half() for i in range(K)]
                    for q in range(0, S, RC):
                        L = torch.stack([(pts[i]@Gm[i][q:q+RC].T).view(B, C, -1).masked_fill(~mask[:, :, None], -2.).amax(1) for i in range(K)], -1)
                        with torch.autocast('cuda', dtype=torch.bfloat16): sc[:, q:q+RC] = model.standing(L).float()
                    if own_docs is not None:
                        lists = [drows[doff[d]:doff[d+1]] for d in own_docs[g:g+QB]]; sc[torch.from_numpy(np.repeat(np.arange(B), [len(x) for x in lists])).to(device), torch.from_numpy(np.concatenate(lists)).to(device)] = -2.
                    vals, rows = torch.topk(sc, KEEP, dim=1); au, lm, be, _ = eng.aggregate(vals, rows, tau); au_[g:g+B] = au.cpu().numpy(); lm_[g:g+B] = lm.cpu().numpy(); be_[g:g+B] = be.cpu().numpy()
            print(json.dumps(dict(swept=tag, events=n, seconds=round(time.perf_counter()-t))), flush=True); return au_, lm_, be_
        hw = bank.places(pool_uids[np.maximum(hctx, 0)], hctx >= 0); cw = bank.places(cctx, cctx >= 0); rh = sweep(hw, hdp, 'held-out-train'); rc = sweep(cw, None, 'cohort'); dev = np.isin(events, G['development_new'])

        def recall(auth, targets):
            return dict(events=int(len(auth)), recall_at_1=float(np.mean([int(x[0]) in t_ for x, t_ in zip(auth, targets)])), recall_at_10=float(np.mean([bool(set(x[:TOP].tolist()) & t_) for x, t_ in zip(auth, targets)])))
        with (a.output/'answers.npz').open('xb') as f: np.savez(f, hold_auth=rh[0], hold_lmass=rh[1], hold_best=rh[2], event=events, auth=rc[0], lmass=rc[1], best=rc[2])
        rep = dict(schema=SCHEMA, stage='sense', sense=NAME, answers_file='answers.npz', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, embed=list(a.embed_pin), train=a.train_pin, lenses=bank.names, file=file_sha(a.output/'answers.npz'),
                   held_out_train=recall(rh[0], [set(ids[off[r]:off[r+1]].tolist()) for r in htgt]), development_new=recall(rc[0][dev], [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]), cohort_events_answered_not_scored=int((~dev).sum()),
                   temperature=tau, lens_weights=tr['lens_weights'], seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    finally:
        release_lease()
    pin = write_committed(a.output/'report.json', rep); print(json.dumps(dict(complete=True, report=pin, held_out_train=rep['held_out_train'], development_new=rep['development_new'])), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('train', 'answer'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--embed', type=Path, action='append', required=True); p.add_argument('--embed-pin', action='append', required=True)
    p.add_argument('--train', type=Path); p.add_argument('--train-pin'); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(len(a.embed) == len(a.embed_pin), 'JOINT_EMBED_PINS'); need(not a.output.exists(), 'JOINT_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(train=stage_train, answer=stage_answer)[a.stage](a)


if __name__ == '__main__':
    main()
