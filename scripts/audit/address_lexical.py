"""Learned-sparse and late-interaction senses for the address model (#30 v6): sparse recall, then a late-interaction
re-ranking of what the sparse senses recalled (the Calyx Sextant pipeline). GPU. Written 2026-11-12, before any of these
senses answered a query event. No relation is trained here: every reading is the frozen instrument's own similarity.

Families and instruments (Leapable Law legal-v1 slots 5, 3 and 4; same weights family, transformers runtime, float16):
  splade-pp-v1       prithivida/Splade_PP_en_v1: a sentence's reading is max over tokens of log(1+relu(MLM logit)), the
                     TERMS heaviest terms kept, unit length;
  bge-m3-sparse      BAAI/bge-m3 sparse head: relu(sparse_linear(hidden)) per token, max per token id, special tokens
                     dropped, the TERMS heaviest kept, unit length;
  colbert-v2-rerank  colbert-ir/colbertv2.0: token vectors (linear 768->128, unit length; [Q]/[D] markers; punctuation
                     dropped on the row side; no [MASK] query padding). It ranks only the rows the two sparse senses put
                     in their SHORT nearest. The panel's slot 4 is BGE-M3's ColBERT head (1024 per token); ColBERT v2 is
                     the same family at 128 per token and is declared as a substitute.
Chunk-preserving, as every sense of the address model: a context is its last C sentences kept apart and a row is scored by
its best context sentence (sparse: cosine of the two readings; late interaction: mean over the context sentence's tokens of
the best row token). An authority's standing is the mass of its rows among the KEEP nearest (temperature TAU, the value
every trained sense starts from; it is not fitted). Held-out TRAIN events never see their own document's rows.
Answers are written in the layout the address run reads with --extra; cutoffs, admission and fusion are decided there.
"""
import argparse
import json
from pathlib import Path
import string
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
import torch.nn.functional as F
from text.constellation_corpus import file_sha, need

SCHEMA = 'address-lexical-v1'
TERMS, SHORT, TAU, SPTOK, CBTOK, EB = 64, 64, .05, 128, 64, 256
REPOS = {'splade-pp-v1': 'prithivida/Splade_PP_en_v1', 'bge-m3-sparse': 'BAAI/bge-m3', 'colbert-v2-rerank': 'colbert-ir/colbertv2.0'}
CODE = ('audit/address_lexical.py', 'audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/citation_scored.py')


def snapshot(repo):
    snap = sorted((Path.home()/'.cache/huggingface/hub'/('models--'+repo.replace('/', '--'))/'snapshots').iterdir())[-1]
    wf = next(snap/n for n in ('model.safetensors', 'pytorch_model.bin') if (snap/n).exists()); return snap, dict(repository=repo, snapshot=snap.name, weights=wf.name, weights_sha256=file_sha(wf))


def by_length(text):
    order = np.argsort([-len(t) for t in text], kind='stable')
    for g in range(0, len(text), EB): yield order[g:g+EB]


@torch.no_grad()
def sparse_readings(name, text, device):
    """-> term ids (n, TERMS) int32 (-1 padded), weights (n, TERMS) float16 unit length, vocabulary size, weights pin."""
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer
    snap, pin = snapshot(REPOS[name]); tok = AutoTokenizer.from_pretrained(snap); n = len(text); ids = torch.full((n, TERMS), -1, dtype=torch.int32, device=device); wts = torch.zeros((n, TERMS), dtype=torch.float16, device=device)
    if name == 'splade-pp-v1': model = AutoModelForMaskedLM.from_pretrained(snap, torch_dtype=torch.float16).to(device).eval(); V = model.config.vocab_size
    else:
        model = AutoModel.from_pretrained(snap, torch_dtype=torch.float16).to(device).eval(); V = model.config.vocab_size; head = torch.load(snap/'sparse_linear.pt', map_location=device, weights_only=True)
        W, b = head['weight'].float(), head['bias'].float(); special = torch.tensor([x for x in (tok.cls_token_id, tok.eos_token_id, tok.pad_token_id, tok.unk_token_id) if x is not None], device=device)
    for idx in by_length(text):
        enc = tok([text[i] for i in idx], padding=True, truncation=True, max_length=SPTOK, return_tensors='pt').to(device); m = enc['attention_mask']
        if name == 'splade-pp-v1': w = (torch.log1p(torch.relu(model(**enc).logits))*m[:, :, None]).amax(1).float()
        else:
            tw = torch.relu(model(**enc).last_hidden_state.float()@W.T+b).squeeze(-1)*m*~torch.isin(enc['input_ids'], special)
            w = torch.zeros((len(idx), V), device=device).scatter_reduce_(1, enc['input_ids'], tw, 'amax')
        v, t = torch.topk(w, TERMS, dim=1); v = F.normalize(v, dim=1); need(bool(torch.isfinite(v).all()), 'LEXICAL_NONFINITE_READING'); j = torch.from_numpy(idx).to(device); ids[j] = torch.where(v > 0, t, -1).int(); wts[j] = v.half()
    del model; torch.cuda.empty_cache(); return ids, wts, V, pin


@torch.no_grad()
def token_readings(text, marker, drop_punctuation, device):
    """ColBERT v2 token vectors -> flat (tokens, 128) float16 on the GPU and offsets (n+1)."""
    from safetensors.torch import load_file
    from transformers import AutoModel, AutoTokenizer
    snap, pin = snapshot(REPOS['colbert-v2-rerank']); tok = AutoTokenizer.from_pretrained(snap); model = AutoModel.from_pretrained(snap, torch_dtype=torch.float16).to(device).eval()
    lin = load_file(snap/'model.safetensors')['linear.weight'].to(device).float(); mk = tok.convert_tokens_to_ids(marker); skip = torch.tensor(sorted({tok.convert_tokens_to_ids(c) for c in string.punctuation}), device=device)
    n = len(text); lens = np.zeros(n, dtype=np.int64); parts = []; where = []
    for idx in by_length(text):
        enc = tok([text[i] for i in idx], padding=True, truncation=True, max_length=CBTOK-1, return_tensors='pt').to(device); B = len(idx); col = torch.full((B, 1), mk, device=device)
        ii = torch.cat([enc['input_ids'][:, :1], col, enc['input_ids'][:, 1:]], 1); m = torch.cat([enc['attention_mask'][:, :1], torch.ones_like(col), enc['attention_mask'][:, 1:]], 1)
        v = F.normalize(model(input_ids=ii, attention_mask=m).last_hidden_state.float()@lin.T, dim=-1); keep = m.bool() & ~(torch.isin(ii, skip) if drop_punctuation else torch.zeros_like(m, dtype=torch.bool))
        lens[idx] = keep.sum(1).cpu().numpy(); parts.append(v[keep].half()); where.append(idx)
    flat = torch.cat(parts); del parts, model; torch.cuda.empty_cache(); idx = np.concatenate(where); start = np.zeros(n, dtype=np.int64); start[idx] = np.concatenate([[0], np.cumsum(lens[idx])[:-1]])
    return flat, torch.from_numpy(start).to(device), torch.from_numpy(lens).to(device), pin


def padded(flat, start, lens, which, width):
    """Token vectors of the named sentences -> (..., width, 128) and a mask (..., width); -1 names nothing."""
    ok = which >= 0; w = which.clamp(min=0); pos = start[w][..., None]+torch.arange(width, device=flat.device); m = (torch.arange(width, device=flat.device) < lens[w][..., None]) & ok[..., None]
    return flat[pos.clamp(max=len(flat)-1)], m


def main():
    from audit.address_answers import Engine
    from audit.address_model import A, KEEP, TOP, WA, C
    from audit.address_panel import cohort, sources
    from audit.checkable_cohort import Texts
    from audit.citation_events import REUSE
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True)
    p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True); p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--limit', type=int, default=0)
    p.add_argument('--masks', type=Path, help='kernels of audit/address_kernel.py: answer only its test events, from the whole store and from each row set'); p.add_argument('--masks-pin')
    a = p.parse_args(); need(not a.output.exists(), 'LEXICAL_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    ev, st, pool_uids, _, (hctx, htgt, hdp) = sources(a); z, G, events, cctx = cohort(a); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']; S = len(st['pool_row'])
    if a.limit: hctx, htgt, hdp = hctx[:a.limit], htgt[:a.limit], hdp[:a.limit]
    if a.masks:
        from audit.address_kernel import PARTS, key, masks, test_events
        mr, mnames, alive, weight = masks(a); test = test_events(z, G, events); cctx = cctx[np.searchsorted(events, test)]; events = test; hctx, htgt, hdp = hctx[:0], htgt[:0], hdp[:0]
    hu = np.where(hctx >= 0, pool_uids[np.maximum(hctx, 0)], -1); ru = pool_uids[st['pool_row']]; cu = np.unique(np.concatenate([hu[hu >= 0], cctx[cctx >= 0]])); texts = Texts(REUSE); uq = np.unique(np.concatenate([ru, cu])); text = []
    for g in range(0, len(uq), 1 << 18): text.extend(texts.take(uq[g:g+(1 << 18)]))
    rtext = [text[i] if not a.limit or k < a.limit*100 else '' for k, i in enumerate(np.searchsorted(uq, ru))];  # smoke: only the first rows are read
    ctext = [text[i] for i in np.searchsorted(uq, cu)]; del text
    hw = np.where(hu >= 0, np.searchsorted(cu, np.maximum(hu, 0)), -1); cw = np.where(cctx >= 0, np.searchsorted(cu, np.maximum(cctx, 0)), -1)
    print(json.dumps(dict(rows=S, context_sentences=len(cu), held_out_events=len(htgt), cohort_events=len(events))), flush=True)
    gpu_ready(a.output); take_lease('30', 'address-lexical')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); pins = {}; sparse = {}; t = time.perf_counter()
        for name in ('splade-pp-v1', 'bge-m3-sparse'):
            ri, rw, V, pins[name] = sparse_readings(name, rtext, device); ci, cwt, _, _ = sparse_readings(name, ctext, device); ok = ri >= 0
            M = torch.sparse_coo_tensor(torch.stack([torch.arange(S, device=device)[:, None].expand_as(ri)[ok], ri[ok].long()]), rw[ok].float(), (S, V)).coalesce().to_sparse_csr(); sparse[name] = (M, ci, cwt, V)
            print(json.dumps(dict(read=name, terms_per_row=float(ok.float().sum(1).mean()), vocabulary=V, seconds=round(time.perf_counter()-t))), flush=True)
        rf, rs, rl, pins['colbert-v2-rerank'] = token_readings(rtext, '[unused1]', True, device); qf, qs, ql, _ = token_readings(ctext, '[unused0]', False, device)
        print(json.dumps(dict(read='colbert-v2-rerank', row_tokens=int(len(rf)), context_tokens=int(len(qf)), seconds=round(time.perf_counter()-t))), flush=True)
        off, ids = st['auth_off'], st['auth_ids']; n = np.diff(off); pad = np.full((S, WA), -1, dtype=np.int64); doff, drows = st['doc_off'], st['doc_rows']
        for j in range(WA):
            m = n > j; pad[m, j] = ids[off[:-1][m]+j]
        eng = Engine.__new__(Engine); eng.device = device; eng.auth = torch.from_numpy(pad).to(device); eng.VT = total+1; names = list(REPOS)

        @torch.no_grad()
        def sweep(places, own_docs, tag, size=32, alive=None, weight=None):
            E = len(places); res = {nm: [np.full((E, A), -1, dtype=np.int32), np.full((E, A), -1e9, dtype=np.float32), np.full((E, A), -2., dtype=np.float32)] for nm in names}; t0 = time.perf_counter()
            for g in range(0, E, size):
                r = torch.from_numpy(places[g:g+size]).to(device); B = len(r); mask = r >= 0; flat = r.clamp(min=0).reshape(-1); short = []
                for nm in names[:2]:
                    M, ci, cwt, V = sparse[nm]; ti = ci[flat].long(); Q = torch.zeros((B*C, V+1), device=device).scatter_(1, torch.where(ti >= 0, ti, V), cwt[flat].float())[:, :V]
                    sc = (M@Q.T.contiguous()).T.reshape(B, C, S).masked_fill(~mask[:, :, None], -2.).amax(1)
                    if own_docs is not None:
                        lists = [drows[doff[d]:doff[d+1]] for d in own_docs[g:g+size]]; sc[torch.from_numpy(np.repeat(np.arange(B), [len(x) for x in lists])).to(device), torch.from_numpy(np.concatenate(lists)).to(device)] = -2.
                    if weight is not None: sc = torch.where(sc > 0, sc+TAU*weight.clamp(min=1.).log()[None], sc)  # a kernel row stands for `weight` rows
                    if alive is not None: sc = sc.masked_fill(~alive[None], -2.)  # the rerank then sees only what the sparse senses recall from these rows
                    vals, rows = torch.topk(sc, KEEP, dim=1); au, lm, be, _ = eng.aggregate(vals, rows, TAU); res[nm][0][g:g+B] = au.cpu().numpy(); res[nm][1][g:g+B] = lm.cpu().numpy(); res[nm][2][g:g+B] = be.cpu().numpy()
                    short.append(torch.where(vals[:, :SHORT] > 0, rows[:, :SHORT], -1))
                cand, _ = torch.sort(torch.cat(short, 1), dim=1, descending=True); cand[:, 1:][cand[:, 1:] == cand[:, :-1]] = -1
                dv, dm = padded(rf, rs, rl, cand, CBTOK); qv, qm = padded(qf, qs, ql, torch.where(mask, r, -1), CBTOK)
                sim = torch.einsum('bcqd,bktd->bckqt', qv, dv).float().masked_fill(~dm[:, None, :, None, :], -1.).amax(-1); sim = (sim*qm[:, :, None, :]).sum(-1)/qm.sum(-1).clamp(min=1)[:, :, None]
                sv = sim.masked_fill(~mask[:, :, None], -2.).amax(1).masked_fill(cand < 0, -2.); sv, o = torch.sort(sv, dim=1, descending=True); au, lm, be, _ = eng.aggregate(sv, torch.gather(cand, 1, o), TAU)
                nm = names[2]; res[nm][0][g:g+B] = au.cpu().numpy(); res[nm][1][g:g+B] = lm.cpu().numpy(); res[nm][2][g:g+B] = be.cpu().numpy()
            print(json.dumps(dict(swept=tag, events=E, seconds=round(time.perf_counter()-t0))), flush=True); return res
        if a.masks:
            out = dict(event=events)
            for mk, al, ww in [('full', None, None)]+list(zip(mnames, alive, weight)):
                res = sweep(cw, None, mk, alive=None if al is None else torch.from_numpy(al).to(device), weight=None if al is None else torch.from_numpy(ww).to(device)); out.update({key(nm, mk, p_): v for nm in names for p_, v in zip(PARTS, res[nm])})
            np.savez(a.output/'kernel.npz', **out)
            rep = dict(schema='address-kernel-v3', stage='kernel-sense', senses=names, complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, masks=a.masks_pin, test_events=int(len(events)), instruments=pins, file=file_sha(a.output/'kernel.npz'),
                       seconds=time.perf_counter()-began, code={n_: file_sha(Path(__file__).resolve().parents[1]/n_) for n_ in CODE+('audit/address_kernel.py',)}, acceptance='author-checked')
            print(json.dumps(dict(complete=True, report=write_committed(a.output/'report.json', rep))), flush=True); return
        rh = sweep(hw, hdp, 'held-out-train'); rc = sweep(cw, None, 'cohort'); dev = np.isin(events, G['development_new']); toff, tids = z['target_offsets'], z['targets']; out = {}

        def recall(auth, targets):
            return dict(events=int(len(auth)), answered=float((auth[:, 0] >= 0).mean()), recall_at_1=float(np.mean([int(x[0]) in t_ for x, t_ in zip(auth, targets)])), recall_at_10=float(np.mean([bool(set(x[:TOP].tolist()) & t_) for x, t_ in zip(auth, targets)])))
        ht = [set(ids[off[r]:off[r+1]].tolist()) for r in htgt]; dt = [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]
        for name in names:
            d = a.output/name; d.mkdir()
            with (d/'answers.npz').open('xb') as f: np.savez(f, hold_auth=rh[name][0], hold_lmass=rh[name][1], hold_best=rh[name][2], event=events, auth=rc[name][0], lmass=rc[name][1], best=rc[name][2])
            rep = dict(schema=SCHEMA, stage='sense', sense=name, answers_file='answers.npz', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, instrument=pins[name], trained_parameters=0,
                       constants=dict(terms=TERMS, shortlist=SHORT, temperature=TAU, sparse_max_tokens=SPTOK, late_interaction_max_tokens=CBTOK, keep=KEEP), file=file_sha(d/'answers.npz'),
                       held_out_train=recall(rh[name][0], ht), development_new=recall(rc[name][0][dev], dt), cohort_events_answered_not_scored=int((~dev).sum()), code={n_: file_sha(Path(__file__).resolve().parents[1]/n_) for n_ in CODE}, acceptance='author-checked')
            out[name] = dict(report=write_committed(d/'report.json', rep), held_out_train=rep['held_out_train']['recall_at_1'], development=rep['development_new']['recall_at_1'], development_top_ten=rep['development_new']['recall_at_10'])
    finally:
        release_lease()
    pin = write_committed(a.output/'report.json', dict(schema=SCHEMA, stage='answer', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, senses=out, runtime=f'transformers {__import__("transformers").__version__}, torch {torch.__version__}, float16',
                                                       seconds=time.perf_counter()-began, code={n_: file_sha(Path(__file__).resolve().parents[1]/n_) for n_ in CODE}, acceptance='author-checked'))
    print(json.dumps(dict(complete=True, report=pin, senses=out)), flush=True)


if __name__ == '__main__':
    main()
