"""Whole-constellation sense for the address model (#30 v9): every sense reads every candidate and one standing is read
from all of the readings together. Written 2026-11-12, before it answered any query event.

Operator, 2026-11-12: "a single vector is an index, an array or group of vectors like constellation is where meaning is
derived", and "everything should go through all embedders". Through v8 the lookup sense answered alone and overrode the
fused answer, and the association walk and the sparse and late-interaction senses were lists fused by rank. Here no sense
answers alone:

  candidates  for an event, every authority that any sense lists (each sense's A answers; the union);
  readings    per candidate and per sense, four typed entries: present or silent, the sense's log mass for it, the sense's
              best reading for it, and its reciprocal rank RRF/(RRF+rank). Mass and best are standardised with constants
              taken from the held-out TRAIN events only. A silent sense is typed silent, never averaged in as a number;
  standing    a weighted sum of the entries plus a bounded interaction across them (Readout), so a candidate's standing
              depends on the pattern across senses; rank fusion is one setting of it;
  training    from scratch on held-out TRAIN events only (the events every sense's cutoff is calibrated on; no cohort
              event), by contrast among the event's own candidates. Held-out TRAIN events are answered out of fold
              (documents split by parity), cohort events by the instrument fitted on all held-out TRAIN events.
The lists come from the pinned sense files (--sense/--sense-pin, extra-sense layout; several files of one sense are read
in the order given). Output is in the same layout, sense name `whole-constellation`: `lmass` is the standing, `best` the
candidate's share of the event's standing. Also reported: development first answer with each sense blinded (refit without
it). GPU for the arithmetic only; one lease.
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

SCHEMA = 'address-whole-v1'
NAME, HR, STEPS, LRW, SEEDW, FEATS, CLIPF = 'whole-constellation', 32, 500, .02, 20261116, 4, 8.
ENTRIES = ('present', 'log_mass', 'best', 'reciprocal_rank')
CODE = ('audit/address_whole.py', 'audit/address_joint.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/citation_scored.py')


def code(): return {n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}


class Readout(nn.Module):
    """Standing of a candidate from its typed readings: a weighted sum of the columns it is given plus a bounded interaction across them."""
    def __init__(self, cols, hidden):
        super().__init__(); n = len(cols); self.register_buffer('cols', torch.as_tensor(list(cols), dtype=torch.long)); self.w = nn.Parameter(torch.full((n,), 1./n)); self.h1 = nn.Linear(n, hidden); self.h2 = nn.Linear(hidden, 1)
        self.gain = nn.Parameter(torch.tensor(.5)); self.log_a = nn.Parameter(torch.zeros(())); nn.init.zeros_(self.h2.weight); nn.init.zeros_(self.h2.bias)

    def forward(self, X):  # (..., F) -> (...)
        x = X[..., self.cols]; return self.log_a.exp()*((x*self.w).sum(-1)+self.gain*torch.tanh(self.h2(F.gelu(self.h1(x))).squeeze(-1)))


def load(dirs, pins, a, tag):
    """Pinned sense files -> {sense: [arrays of each file, in the order given]}."""
    from audit.address_model import pinned
    out = {}
    for d, p in zip(dirs, pins):
        r = pinned(d, p, tag+'_PIN'); fn = r.get('answers_file', 'continuation.npz')
        need(r['stage'] in ('continuation', 'sense') and r['store'] == a.store_pin and r['events'] == a.events_pin and (a.limit or not r['smoke']) and file_sha(Path(d)/fn) == r['file'], tag+'_FILES')
        out.setdefault(r.get('sense', 'continuation'), []).append(dict(np.load(Path(d)/fn)))
    return out


def answers(files, events=None, n=None):
    """One sense's lists: the first n held-out TRAIN events (by position) or these cohort events."""
    if events is None:
        f = next(f for f in files if len(f['hold_auth'])); need(len(f['hold_auth']) >= n, 'WHOLE_HELD_OUT_SHORT'); return f['hold_auth'][:n], f['hold_lmass'][:n], f['hold_best'][:n]
    w_ = files[0]['auth'].shape[1]; au = np.full((len(events), w_), -1, dtype=np.int32); lm = np.full((len(events), w_), -1e9, dtype=np.float32); be = np.full((len(events), w_), -2., dtype=np.float32); got = np.zeros(len(events), dtype=bool)
    for f in files:
        ev = f['event']
        if not len(ev): continue
        w = np.minimum(np.searchsorted(ev, events), len(ev)-1); m = (ev[w] == events) & ~got; au[m] = f['auth'][w[m]]; lm[m] = f['lmass'][w[m]]; be[m] = f['best'][w[m]]; got |= m
    need(bool(got.all()), 'WHOLE_SENSE_EVENTS'); return au, lm, be


def readings(lists, device):
    """Per sense (auth, lmass, best) for the same events -> candidates (E, M; -1 padded) and raw typed readings (E, M, S, FEATS)."""
    from audit.address_model import RRF
    E = len(lists[0][0]); s_ = -np.sort(-np.concatenate([l[0] for l in lists], 1).astype(np.int64), 1); s_[:, 1:][s_[:, 1:] == s_[:, :-1]] = -1; s_ = -np.sort(-s_, 1)
    M = max(int((s_ >= 0).sum(1).max()), 1); cand = np.ascontiguousarray(s_[:, :M]); X = np.zeros((E, M, len(lists), FEATS), dtype=np.float32)
    for g in range(0, E, 8192):
        c = torch.from_numpy(cand[g:g+8192]).to(device); z = torch.zeros((), device=device)
        for s, (au, lm, be) in enumerate(lists):
            hit = (c[:, :, None] == torch.from_numpy(au[g:g+8192]).to(device).long()[:, None, :]) & (c[:, :, None] >= 0); pres = hit.any(2); r = hit.float().argmax(2)
            lm_ = torch.from_numpy(np.ascontiguousarray(lm[g:g+8192])).to(device).float().gather(1, r); be_ = torch.from_numpy(np.ascontiguousarray(be[g:g+8192])).to(device).float().gather(1, r)
            X[g:g+8192, :, s] = torch.stack([pres.float(), torch.where(pres, lm_, z), torch.where(pres, be_, z), torch.where(pres, RRF/(RRF+r.float()), z)], -1).cpu().numpy()
    return cand, X


def stats(X):
    """Standardising constants of the log mass and best entries, per sense, over the entries that are present."""
    out = np.zeros((X.shape[2], 2, 2), dtype=np.float64)
    for s in range(X.shape[2]):
        p = X[:, :, s, 0] > 0
        for j in (1, 2):
            v = X[:, :, s, j][p].astype(np.float64); out[s, j-1] = (v.mean(), v.std()+1e-6) if len(v) else (0., 1.)
    return out


def typed(X, st):
    """Raw readings -> (E, M, S*FEATS) columns: mass and best standardised and clipped where present, 0 where the sense is silent."""
    X = X.copy(); p = X[..., 0] > 0
    for j in (1, 2): X[..., j] = np.where(p, np.clip((X[..., j]-st[None, None, :, j-1, 0])/st[None, None, :, j-1, 1], -CLIPF, CLIPF), 0.)
    return X.reshape(X.shape[0], X.shape[1], -1).astype(np.float32)


def fit(X, valid, tg, cols, seed):
    """Contrast among each event's own candidates; events whose answer no sense lists teach nothing."""
    torch.manual_seed(seed); m = Readout(cols, HR).to(X.device); opt = torch.optim.Adam(m.parameters(), lr=LRW); k = (tg & valid).any(1); Xk, vk, tk = X[k], valid[k], tg[k]; loss = torch.zeros(())
    for _ in range(STEPS):
        s = m(Xk).masked_fill(~vk, -math.inf); loss = (torch.logsumexp(s, 1)-torch.logsumexp(s.masked_fill(~tk, -math.inf), 1)).mean(); opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m.eval(), float(loss), int(k.sum())


@torch.no_grad()
def rank(m, X, valid, cand):
    """-> auth, standing, share (E, A): candidates by standing; an event no sense answers stays empty."""
    from audit.address_model import A
    E = len(X); n = min(A, X.shape[1]); au = np.full((E, A), -1, dtype=np.int32); lm = np.full((E, A), -1e9, dtype=np.float32); be = np.full((E, A), -2., dtype=np.float32)
    for g in range(0, E, 16384):
        s = m(X[g:g+16384]).masked_fill(~valid[g:g+16384], -math.inf); sh = torch.softmax(s, 1).nan_to_num(0.); v, i = torch.topk(s, n, dim=1); ok = torch.isfinite(v).cpu().numpy()
        au[g:g+16384, :n] = np.where(ok, cand[g:g+16384].gather(1, i).cpu().numpy(), -1); lm[g:g+16384, :n] = np.where(ok, v.cpu().numpy(), -1e9); be[g:g+16384, :n] = np.where(ok, sh.gather(1, i).cpu().numpy(), -2.)
    return au, lm, be


def main():
    from audit.address_model import A, TOP, WA
    from audit.address_panel import sources
    from audit.citation_scored import groups
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True); p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True)
    p.add_argument('--sense', type=Path, action='append', required=True); p.add_argument('--sense-pin', action='append', required=True); p.add_argument('--limit', type=int, default=0)
    a = p.parse_args(); need(len(a.sense) == len(a.sense_pin), 'WHOLE_SENSE_PINS'); need(not a.output.exists(), 'WHOLE_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    S = load(a.sense, a.sense_pin, a, 'WHOLE_SENSE'); names = list(S); need(len(names) >= 2, 'WHOLE_ONE_SENSE'); ev, st, _, _, (_, htgt, hdp) = sources(a); off, ids = st['auth_off'], st['auth_ids']
    nh = min(len(f['hold_auth']) for fs in S.values() for f in fs if len(f['hold_auth'])); need(a.limit or nh == len(htgt), 'WHOLE_HELD_OUT_EVENTS'); htgt, hdp = htgt[:nh], hdp[:nh]
    events = S[names[0]][0]['event']; z = np.load(a.events/'events.npz'); G = groups(z); toff, tids = z['target_offsets'], z['targets']
    gpu_ready(a.output); take_lease('30', 'address-whole')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); hl = [answers(S[n], n=nh) for n in names]; hc, hx = readings(hl, device); sc = stats(hx); cl = [answers(S[n], events) for n in names]; cc, cx = readings(cl, device)
        g = lambda v: torch.from_numpy(v).to(device); HX, HC, CX, CC = g(typed(hx, sc)), g(hc), g(typed(cx, sc)), g(cc); HT = np.full((nh, WA), -2, dtype=np.int64)
        for j, r in enumerate(htgt): au = ids[off[r]:off[r+1]][:WA]; HT[j, :len(au)] = au
        hv = HC >= 0; cv = CC >= 0; tg = (HC[:, :, None] == g(HT)[:, None, :]).any(2) & hv; par = g(hdp % 2); cols = list(range(len(names)*FEATS)); fits = {}
        ha = [np.full((nh, A), -1, dtype=np.int32), np.full((nh, A), -1e9, dtype=np.float32), np.full((nh, A), -2., dtype=np.float32)]
        for f_ in (0, 1):  # held-out TRAIN events are answered by the instrument fitted on the other half of the documents
            tr_ = par != f_; m, l, k = fit(HX[tr_], hv[tr_], tg[tr_], cols, SEEDW+f_); fits[f'answers-documents-of-parity-{f_}'] = dict(loss=l, events=k); te = (par == f_).cpu().numpy(); res = rank(m, HX[par == f_], hv[par == f_], HC[par == f_])
            for o_, r_ in zip(ha, res): o_[te] = r_
        m, l, k = fit(HX, hv, tg, cols, SEEDW+2); fits['all'] = dict(loss=l, events=k); ca = rank(m, CX, cv, CC); dev = np.isin(events, G['development_new']); dt = [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]; dg = g(dev)

        def recall(auth, targets):
            return dict(events=int(len(auth)), answered=float((auth[:, 0] >= 0).mean()), recall_at_1=float(np.mean([int(x[0]) in t_ for x, t_ in zip(auth, targets)])), recall_at_10=float(np.mean([bool(set(x[:TOP].tolist()) & t_) for x, t_ in zip(auth, targets)])))
        blind = {}
        for s, n in enumerate(names):  # leave one sense out: the instrument is refitted without the sense's four entries
            mb, _, _ = fit(HX, hv, tg, [c for c in cols if c//FEATS != s], SEEDW+2); blind[n] = recall(rank(mb, CX[dg], cv[dg], CC[dg])[0], dt)
        w = (m.log_a.exp()*m.w).detach().cpu().numpy().reshape(len(names), FEATS); reach = float(np.mean([bool(set(c_[c_ >= 0].tolist()) & t_) for c_, t_ in zip(cc[dev], dt)])); params = sum(p_.numel() for p_ in m.parameters())
    finally:
        release_lease()
    with (a.output/'answers.npz').open('xb') as f: np.savez(f, hold_auth=ha[0], hold_lmass=ha[1], hold_best=ha[2], event=events, auth=ca[0], lmass=ca[1], best=ca[2])
    rep = dict(schema=SCHEMA, stage='sense', sense=NAME, answers_file='answers.npz', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, senses=names, sense_reports=list(a.sense_pin), file=file_sha(a.output/'answers.npz'),
               entries=list(ENTRIES), standardising=dict(zip(names, sc.tolist())), interaction_hidden=HR, steps=STEPS, lr=LRW, seed=SEEDW, parameters=params, fits=fits,
               linear_weights={n: dict(zip(ENTRIES, w[s].tolist())) for s, n in enumerate(names)}, candidates=dict(most=int(cc.shape[1]), development_answer_listed=reach),
               held_out_train=recall(ha[0], [set(ids[off[r]:off[r+1]].tolist()) for r in htgt]), development_new=recall(ca[0][dev], dt), development_with_sense_blinded=blind, cohort_events_answered_not_scored=int((~dev).sum()),
               seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    pin = write_committed(a.output/'report.json', rep); print(json.dumps(dict(complete=True, report=pin, held_out_train=rep['held_out_train'], development_new=rep['development_new'], blinded={n: v['recall_at_1'] for n, v in blind.items()})), flush=True)


if __name__ == '__main__':
    main()
