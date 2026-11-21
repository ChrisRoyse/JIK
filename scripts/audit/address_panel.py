"""Panel senses for the address model (#30 v6): the dense lenses of Leapable Law's `legal-v1` panel, each read on
its own and each given its own relation instrument. Written 2026-11-12, before any of these senses answered a query event.

Operator, 2026-11-11: the senses should be the embedders Leapable Law runs (Calyx-Dev docs/lawsearch/06_legal_panel.md).
v5 read six lenses of the old panel; four were NOT_USED. This file adds the panel's dense slots whose weights are on the
host, as senses of the same kind as v4's lens senses and with the same training recipe (audit/address_model.py):

  stage embed   every lens reads every needed sentence alone (a sentence is an atom; nothing is pooled across sentences):
                the store's rows, the context sentences of every TRAIN transition, and the last C sentences before every
                cohort event. Unit vectors, float16. Runtime: transformers, fp16 autocast, MAXTOK tokens. This is not
                Leapable's ONNX/TEI runtime, so each is a lens of the same weights and a different runtime; pinned by
                repository, snapshot and weight-file sha256.
  stage train   one Tower per lens (context sentence -> D, row -> D), trained alone by the same contrast on the same
                transitions, the same held-out documents, the same constants. No lens sees another. Frozen afterwards.
  stage answer  every lens ranks the whole store alone for the held-out TRAIN events (own document removed) and for the
                cohort events, and writes its answers in the layout the address run reads with --extra: an authority's
                standing is the mass of its rows among the KEEP nearest; `best` is its best row's cosine.
The address run then treats each as one more sense: cutoffs, admission (D1/D2), fusion roster and leave-one-sense-out
decide what it is worth. These senses are not in the kernel and not re-measured by the guard in v6 (they carry no row).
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

SCHEMA = 'address-panel-v1'
PANEL = (('multilingual-e5-base', 'intfloat/multilingual-e5-base', 'mean', 'query: ', 768), ('bge-m3-dense', 'BAAI/bge-m3', 'cls', '', 1024),
         ('gte-base', 'thenlper/gte-base', 'mean', '', 768), ('bge-base-en-v1.5', 'BAAI/bge-base-en-v1.5', 'cls', '', 768),
         ('mxbai-embed-large-v1', 'mixedbread-ai/mxbai-embed-large-v1', 'cls', '', 1024), ('qwen3-embedding-0.6b', 'Qwen/Qwen3-Embedding-0.6B', 'last', '', 1024),
         ('legal-bert-base-mean', 'nlpaueb/legal-bert-base-uncased', 'mean', '', 768))
# the panel's remaining dense slots (operator, 2026-11-12: "bump this up to the same 15 embedders"): the real legal lens, nomic, and the three small CPU lenses.
# jina-embeddings-v2-base-code (slot 15) does not run under this transformers version and is left out; finbert (slot 16) is v4's finbert-mean sense.
PANEL_B = (('modernbert-legal', 'freelawproject/modernbert-embed-base_finetune_8192', 'mean', '', 768), ('nomic-embed-text-v1.5', 'nomic-ai/nomic-embed-text-v1.5', 'mean', 'search_document: ', 768),
           ('bge-small-en-v1.5', 'BAAI/bge-small-en-v1.5', 'cls', '', 384), ('all-minilm-l6-v2', 'sentence-transformers/all-MiniLM-L6-v2', 'mean', '', 384), ('potion-base-8m', 'minishlab/potion-base-8M', 'static', '', 256))
PANELS = dict(a=PANEL, b=PANEL_B); REMOTE_CODE = ('nomic-ai/nomic-embed-text-v1.5',)
MAXTOK, EBATCH = 256, 512
CODE = ('audit/address_panel.py', 'audit/address_model.py', 'audit/address_answers.py', 'audit/citation_scored.py')


def code():
    base = Path(__file__).resolve().parents[1]; return {n: file_sha(base/n) for n in CODE}


def shims():
    """nomic's own model file was written for transformers 4; two helpers it calls were removed in 5. Same arithmetic, restored."""
    from transformers import PreTrainedModel

    def extended(self, attention_mask, input_shape=None, device=None, dtype=None):
        dtype = dtype or next(self.parameters()).dtype; return (1.-attention_mask[:, None, None, :].to(dtype))*torch.finfo(dtype).min
    if not hasattr(PreTrainedModel, 'get_extended_attention_mask'): PreTrainedModel.get_extended_attention_mask = extended
    if not hasattr(PreTrainedModel, 'get_head_mask'): PreTrainedModel.get_head_mask = lambda self, head_mask, n, *a_, **k_: [None]*n


def sources(a):
    """Store, TRAIN transitions (train and held-out documents) and the pool's uid tables, as the address model reads them."""
    from audit.address_model import HOLD, load_store, pinned, pool_paths, train_events
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from model.legal_complete_answer_plan import SIDES
    ev = pinned(a.events, a.events_pin, 'PANEL_EVENTS_PIN'); sr, st = load_store(a, a.events_pin); pool, vdir, _ = pool_paths(a.pool); corpus, *_ = prepare(ROOT); pool_uids = np.load(vdir/'uids.npy')
    pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(len(pool_uids))
    order = np.random.default_rng(ORDER_SEED).permutation(np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))); train_docs, hold_docs = order[:-HOLD], order[-HOLD:]
    if a.limit: train_docs = train_docs[:a.limit]; hold_docs = hold_docs[:max(50, a.limit//10)]
    return ev, st, pool_uids, train_events(corpus, st, pool_of, train_docs), train_events(corpus, st, pool_of, hold_docs)


def cohort(a, fresh_too=True):
    """Cohort events answered (development new, query new, the query repeat sample) and their last C sentences (uids, -1 padded)."""
    from audit.address_model import C
    from audit.citation_scored import groups
    z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); G = groups(z); ev = np.unique(np.concatenate(list(G.values())+([groups(z, True)['query_new']] if fresh_too else [])))
    if a.limit: ev = G['development_new'][:a.limit]
    po, ro = cases['prefix_offsets'], cases['reference_offsets']; ctx = np.full((len(ev), C), -1, dtype=np.int64)
    for i, e in enumerate(ev):
        c = int(z['case'][e]); s = np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]])[-C:]; ctx[i, C-len(s):] = s
    return z, G, ev, ctx


def stage_embed(a):
    from audit.checkable_cohort import Texts
    from audit.citation_events import REUSE
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from transformers import AutoModel, AutoTokenizer
    began = time.perf_counter(); ev, st, pool_uids, (ctx, _, _), (hctx, _, _) = sources(a); _, _, _, cctx = cohort(a)
    rows = np.unique(np.concatenate([ctx[ctx >= 0], hctx[hctx >= 0], st['pool_row']])); uids = np.unique(np.concatenate([pool_uids[rows], cctx[cctx >= 0]])); N = len(uids)
    if a.limit: uids = uids[:a.limit*20]; N = len(uids)
    a.vectors.mkdir(parents=True, exist_ok=True); np.save(a.vectors/'uids.npy', uids); texts = Texts(REUSE); text = []
    for g in range(0, N, 1 << 18): text.extend(texts.take(uids[g:g+(1 << 18)]))
    order = np.argsort([-len(t) for t in text], kind='stable'); hub = Path.home()/'.cache/huggingface/hub'; lenses = []
    print(json.dumps(dict(sentences=N, pool_rows=int(len(rows)), cohort_sentences=int(len(np.unique(cctx[cctx >= 0]))))), flush=True)
    gpu_ready(a.output); take_lease('30', 'address-panel-embed')
    try:
        shims()
        for name, repo, pooling, prefix, width in PANELS[a.panel]:
            t = time.perf_counter(); snap = sorted((hub/('models--'+repo.replace('/', '--'))/'snapshots').iterdir())[-1]; wf = next(snap/n for n in ('model.safetensors', 'pytorch_model.bin') if (snap/n).exists())
            rc = repo in REMOTE_CODE; tok = AutoTokenizer.from_pretrained(snap, trust_remote_code=rc); out = np.lib.format.open_memmap(a.vectors/f'x-{name}.npy', mode='w+', dtype=np.float16, shape=(N, width)); cut = 0
            if pooling == 'static': from safetensors.torch import load_file; table = load_file(wf)['embeddings'].to('cuda:0').float(); model = None  # model2vec: a token table, no network
            else: model = AutoModel.from_pretrained(snap, trust_remote_code=rc, torch_dtype=torch.float16).to('cuda:0').eval()
            with torch.no_grad():
                for g in range(0, N, EBATCH):
                    idx = order[g:g+EBATCH]; enc = tok([prefix+text[i] for i in idx], padding=True, truncation=True, max_length=MAXTOK, return_tensors='pt', add_special_tokens=pooling != 'static').to('cuda:0'); m = enc['attention_mask']; cut += int((m.sum(1) >= MAXTOK).sum())
                    if pooling == 'static': m = m*(enc['input_ids'] != tok.unk_token_id); h = table[enc['input_ids']]
                    else: o_ = model(**enc); h = (o_.last_hidden_state if hasattr(o_, 'last_hidden_state') else o_[0]).float()
                    if pooling == 'cls': v = h[:, 0]
                    elif pooling in ('mean', 'static'): v = (h*m[:, :, None]).sum(1)/m.sum(1, keepdim=True).clamp(min=1)
                    else: last = (m*torch.arange(m.shape[1], device=m.device)[None]).argmax(1); v = h[torch.arange(len(idx), device=m.device), last]
                    v = torch.nn.functional.normalize(v, dim=-1); need(bool(torch.isfinite(v).all()), 'PANEL_NONFINITE_READING'); out[np.sort(idx)] = v[np.argsort(idx)].half().cpu().numpy()
            out.flush(); del out, model; torch.cuda.empty_cache()
            lenses.append(dict(name=name, repository=repo, snapshot=snap.name, weights=wf.name, weights_sha256=file_sha(wf), pooling=pooling, prefix=prefix, width=width, cut_at_max_tokens=cut, file=file_sha(a.vectors/f'x-{name}.npy'), seconds=round(time.perf_counter()-t)))
            print(json.dumps(lenses[-1]), flush=True)
    finally:
        release_lease()
    report = dict(schema=SCHEMA, stage='embed', panel=a.panel, complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, vectors=str(a.vectors), sentences=N, uids=file_sha(a.vectors/'uids.npy'), max_tokens=MAXTOK,
                  runtime=f'transformers {__import__("transformers").__version__}, torch {torch.__version__}, float16', reference_panel='Leapable Law legal-v1 (Calyx-Dev docs/lawsearch/06_legal_panel.md); same weights family, different runtime',
                  lenses=lenses, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, sentences=N)), flush=True)


def stage_roster(a):
    """The address model's six roster lenses written in the embed layout for the sentence table of --embed, so they can sit in the
    same constellation: pool sentences from the pool's float bank, the others from the lens cache (the two sources v4 reads). CPU."""
    from audit.address_model import pinned, pool_paths
    from audit.citation_query import readings
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from claims.process_conditions import write_committed
    began = time.perf_counter(); er = pinned(a.embed, a.embed_pin, 'PANEL_EMBED_PIN'); need(er['stage'] == 'embed' and er['store'] == a.store_pin and er['events'] == a.events_pin and not er['smoke'], 'PANEL_EMBED')
    need(file_sha(Path(er['vectors'])/'uids.npy') == er['uids'], 'PANEL_EMBED_FILES'); uids = np.load(Path(er['vectors'])/'uids.npy'); N = len(uids); pool, vdir, _ = pool_paths(a.pool); roster = tuple(pool['roster']); corpus, *_ = prepare(ROOT)
    need(tuple(corpus.cache.roster) == roster, 'PANEL_ROSTER'); pool_uids = np.load(vdir/'uids.npy'); pool_of = np.full(int(max(pool_uids.max(), uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(len(pool_uids)); w = pool_of[uids]; inp = w >= 0
    uq, table = readings(corpus.reader, roster, uids[~inp]); a.vectors.mkdir(parents=True, exist_ok=True); np.save(a.vectors/'uids.npy', uids); lenses = []
    for i, name in enumerate(roster):
        t = time.perf_counter(); x = np.load(vdir/f'x-{i}.npy', mmap_mode='r'); out = np.lib.format.open_memmap(a.vectors/f'x-{name}.npy', mode='w+', dtype=np.float16, shape=(N, 768))
        for g in range(0, N, 1 << 18):
            m = inp[g:g+(1 << 18)]; blk = np.empty((len(m), 768), dtype=np.float16); blk[m] = x[w[g:g+(1 << 18)][m]]; blk[~m] = table[np.searchsorted(uq, uids[g:g+(1 << 18)][~m]), i]; need(bool(np.isfinite(blk).all()), 'PANEL_NONFINITE_READING'); out[g:g+(1 << 18)] = blk
        out.flush(); del out; lenses.append(dict(name=name, width=768, source='pool float bank; lens cache outside the pool', file=file_sha(a.vectors/f'x-{name}.npy'), seconds=round(time.perf_counter()-t))); print(json.dumps(lenses[-1]), flush=True)
    report = dict(schema=SCHEMA, stage='embed', panel='roster', complete=True, smoke=False, events=a.events_pin, store=a.store_pin, vectors=str(a.vectors), sentences=N, uids=file_sha(a.vectors/'uids.npy'), sentence_table_of=a.embed_pin,
                  from_pool_bank=int(inp.sum()), from_lens_cache=int((~inp).sum()), pool=file_sha(a.pool/'report.json'), lenses=lenses, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, sentences=N)), flush=True)


class Bank:
    """The panel's readings in RAM (float16) and the store's rows on the GPU."""
    def __init__(self, a, st, pool_uids, device):
        from audit.address_model import WA, pinned
        self.er = pinned(a.embed, a.embed_pin, 'PANEL_EMBED_PIN'); need(self.er['stage'] == 'embed' and self.er['store'] == a.store_pin and (a.limit or not self.er['smoke']), 'PANEL_EMBED'); vd = Path(self.er['vectors'])
        need(file_sha(vd/'uids.npy') == self.er['uids'], 'PANEL_EMBED_FILES'); self.uids = np.load(vd/'uids.npy'); self.names = [l['name'] for l in self.er['lenses']]; self.widths = [l['width'] for l in self.er['lenses']]
        if not a.limit:
            for l in self.er['lenses']: need(file_sha(vd/f'x-{l["name"]}.npy') == l['file'], 'PANEL_EMBED_FILES')
        self.X = [np.load(vd/f'x-{n}.npy', mmap_mode='r' if a.limit else None) for n in self.names]; self.device = device; self.S = len(st['pool_row']); self.srow = self.where(pool_uids[st['pool_row']])
        self.R = [torch.from_numpy(np.ascontiguousarray(x[self.srow])).to(device) for x in self.X]; self.kind = torch.from_numpy(st['kind'].astype(np.int64)).to(device)
        off, ids = st['auth_off'], st['auth_ids']; n = np.diff(off); pad = np.full((self.S, WA), -1, dtype=np.int64)
        for j in range(WA):
            m = n > j; pad[m, j] = ids[off[:-1][m]+j]
        self.auth = torch.from_numpy(pad).to(device)

    def where(self, uids):
        w = np.minimum(np.searchsorted(self.uids, uids), len(self.uids)-1); need(bool((self.uids[w] == uids).all()), 'PANEL_SENTENCE_NOT_READ'); return w

    def places(self, uids, ok):  # padded places stay -1; only real sentences are looked up
        out = np.full(uids.shape, -1, dtype=np.int64); out[ok] = self.where(uids[ok]); return out

    def ctx(self, where, B):  # (B*C,) places -> per lens (B, C, width) float on the GPU
        from audit.address_model import C
        uq, inv = np.unique(where, return_inverse=True); return [torch.from_numpy(np.asarray(x[uq])[inv]).to(self.device).float().view(B, C, -1) for x in self.X]


class Panel(nn.Module):
    def __init__(self, widths):
        from audit.address_model import Tower
        super().__init__(); self.lens = nn.ModuleList(Tower(w) for w in widths); self.mu = nn.ParameterList(nn.Parameter(torch.zeros(w), requires_grad=False) for w in widths); self.register_buffer('sd', torch.ones(len(widths)))

    def ctx(self, i, x): return self.lens[i].ctx((x-self.mu[i])/self.sd[i])

    def row(self, i, x, kind): return self.lens[i].row((x.float()-self.mu[i])/self.sd[i], kind)


def stage_train(a):
    from audit.address_model import BATCH, CLIP, DECAY, EPOCHS, LR, NEG, POS, SEED, WA, WARMUP, C, D, HID
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, (ctx, tgt, dp), (hctx, htgt, hdp) = sources(a); E = len(tgt); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']
    gpu_ready(a.output); take_lease('30', 'address-panel-train')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEED); bank = Bank(a, st, pool_uids, device); K = len(bank.names); S = bank.S; model = Panel(bank.widths).to(device)
        with torch.no_grad():
            probe = torch.from_numpy(np.random.default_rng(SEED).choice(S, min(S, 100000), replace=False)).to(device)
            for i in range(K): xs = bank.R[i][probe].float(); model.mu[i].copy_(xs.mean(0)); model.sd[i] = (xs-xs.mean(0)).pow(2).mean().sqrt()
        params = sum(p.numel() for p in model.parameters() if p.requires_grad); decay = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]; plain = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=DECAY), dict(params=plain, weight_decay=0.)], lr=LR); epochs = 1 if a.limit else EPOCHS; steps = epochs*math.ceil(E/BATCH)
        off, ids = st['auth_off'], st['auth_ids']; docflag = np.full(S, -1, dtype=np.int64); doff, drows = st['doc_off'], st['doc_rows']; order = np.argsort(ids, kind='stable'); inv_rows = np.repeat(np.arange(S), np.diff(off))[order]; inv_off = np.searchsorted(ids[order], np.arange(total+1))
        cw = bank.places(pool_uids[np.maximum(ctx, 0)], ctx >= 0); hw = bank.places(pool_uids[np.maximum(hctx, 0)], hctx >= 0)

        def losses(idx, ectx, etgt, edp, rng):
            B = len(idx); dps = edp[idx]
            for d in np.unique(dps): docflag[drows[doff[d]:doff[d+1]]] = d
            pos_rows, tg = [], np.full((B, WA), -9, dtype=np.int64)
            for j, e in enumerate(idx):
                au = ids[off[etgt[e]]:off[etgt[e]+1]][:WA]; tg[j, :len(au)] = au; h = np.concatenate([inv_rows[inv_off[x]:inv_off[x+1]] for x in au])
                if len(h) > 4*POS: h = h[rng.integers(0, len(h), 4*POS)]
                h = np.unique(h[docflag[h] != dps[j]]); pos_rows.append(rng.permutation(h)[:POS])
            cand = np.unique(np.concatenate(pos_rows+[rng.integers(0, S, NEG)])); flag = torch.from_numpy(docflag[cand]).to(device)
            for d in np.unique(dps): docflag[drows[doff[d]:doff[d+1]]] = -1
            cg = torch.from_numpy(cand).to(device); own = flag[None] == torch.from_numpy(dps).to(device)[:, None]; ap = bank.auth[cg]; tgt_g = torch.from_numpy(tg).to(device)
            pos = torch.cat([(ap[None, :, :, None] == tgt_g[g:g+32, None, None, :]).any(3).any(2) for g in range(0, B, 32)]) & ~own; keep = pos.any(1)
            r = ectx[idx]; m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device); out = []
            with torch.autocast('cuda', dtype=torch.bfloat16):
                for i in range(K):
                    sim = torch.einsum('bcd,nd->bcn', model.ctx(i, xs[i]), model.row(i, bank.R[i][cg], bank.kind[cg])).masked_fill(~mask[:, :, None], -2.).amax(1).float()/model.lens[i].log_t.exp(); sim = sim.masked_fill(own, -math.inf)
                    out.append((torch.logsumexp(sim, 1)-torch.logsumexp(sim.masked_fill(~pos, -math.inf), 1))[keep].mean())
            return torch.stack(out), int(keep.sum())

        def held_out():
            model.eval(); rng = np.random.default_rng(SEED-2); tot = torch.zeros(K, device=device); n = 0
            with torch.no_grad():
                for g in range(0, min(len(htgt), 8*BATCH), BATCH):
                    l, k = losses(np.arange(g, min(g+BATCH, len(htgt))), hw, htgt, hdp, rng)
                    if k: tot += torch.nan_to_num(l)*k; n += k
            model.train(); return dict(zip(bank.names, (tot/max(n, 1)).tolist()))
        groups_ = [list(t_.parameters()) for t_ in model.lens]; log = [dict(epoch=0, held_out=held_out())]; print(json.dumps(log[-1]), flush=True); step = 0; t0 = time.perf_counter()
        for epoch in range(epochs):
            rng = np.random.default_rng(SEED+epoch); perm = rng.permutation(E); run = torch.zeros(K, device=device); seen = 0
            for g in range(0, E, BATCH):
                for gr in opt.param_groups: gr['lr'] = LR*min(1., (step+1)/WARMUP)*(.05+.95*.5*(1+math.cos(math.pi*step/steps)))
                l, k = losses(perm[g:g+BATCH], cw, tgt, dp, rng)
                if k:
                    need(bool(torch.isfinite(l).all()), 'PANEL_NONFINITE_LOSS'); opt.zero_grad(set_to_none=True); l.sum().backward()
                    for grp in groups_: torch.nn.utils.clip_grad_norm_(grp, CLIP)
                    opt.step(); run += l.detach(); seen += 1
                step += 1
                if step % 500 == 0: print(json.dumps(dict(step=step, of=steps, epoch=epoch, loss={n: round(v, 4) for n, v in zip(bank.names, (run/max(seen, 1)).tolist())}, seconds=round(time.perf_counter()-t0))), flush=True); run.zero_(); seen = 0
                if a.limit and step >= max(60, a.limit//10): break
            log.append(dict(epoch=epoch+1, held_out=held_out())); print(json.dumps(log[-1]), flush=True)
        torch.save(model.state_dict(), a.output/'panel.pt')
        report = dict(schema=SCHEMA, stage='train', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, embed=a.embed_pin, senses=bank.names, widths=bank.widths, parameters=params, context=C, width=D, hidden=HID,
                      epochs=epochs, batch=BATCH, negatives=NEG, positives=POS, lr=LR, seed=SEED, transitions=E, steps=step, log=log, tau={n: float(t_.log_t.exp()) for n, t_ in zip(bank.names, model.lens)},
                      file=file_sha(a.output/'panel.pt'), own_document_rows='removed from candidates and positives', seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, parameters=params)), flush=True)
    finally:
        release_lease()


def stage_answer(a):
    from audit.address_answers import Engine
    from audit.address_model import A, KEEP, TOP, C, D, pinned
    from audit.complete_answer_device_cohort import gpu_ready
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    began = time.perf_counter(); ev, st, pool_uids, _, (hctx, htgt, hdp) = sources(a); z, G, events, cctx = cohort(a); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']
    tr = pinned(a.train, a.train_pin, 'PANEL_TRAIN_PIN'); need(tr['stage'] == 'train' and tr['embed'] == a.embed_pin and tr['store'] == a.store_pin and file_sha(a.train/'panel.pt') == tr['file'] and (a.limit or not tr['smoke']), 'PANEL_TRAIN')
    if a.limit: hctx, htgt, hdp = hctx[:a.limit], htgt[:a.limit], hdp[:a.limit]
    gpu_ready(a.output); take_lease('30', 'address-panel-answer')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); bank = Bank(a, st, pool_uids, device); K = len(bank.names); model = Panel(bank.widths).to(device).eval(); model.load_state_dict(torch.load(a.train/'panel.pt', map_location=device, weights_only=True))
        eng = Engine.__new__(Engine); eng.device = device; eng.auth = bank.auth; eng.VT = total+1; doff, drows = st['doc_off'], st['doc_rows']; toff, tids = z['target_offsets'], z['targets']; off, ids = st['auth_off'], st['auth_ids']
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            Gm = [torch.cat([model.row(i, bank.R[i][g:g+65536], bank.kind[g:g+65536]) for g in range(0, bank.S, 65536)]).half() for i in range(K)]
        taus = [float(t_.log_t.exp()) for t_ in model.lens]

        def sweep(places, own_docs, tag, size=64):
            n = len(places); res = [[np.full((n, A), -1, dtype=np.int32), np.full((n, A), -1e9, dtype=np.float32), np.full((n, A), -2., dtype=np.float32)] for _ in range(K)]; t = time.perf_counter()
            with torch.no_grad():
                for g in range(0, n, size):
                    r = places[g:g+size]; B = len(r); m = r >= 0; xs = bank.ctx(np.where(m, r, 0).ravel(), B); mask = torch.from_numpy(m).to(device); own = None
                    if own_docs is not None:
                        lists = [drows[doff[d]:doff[d+1]] for d in own_docs[g:g+size]]; own = (torch.from_numpy(np.repeat(np.arange(B), [len(x) for x in lists])).to(device), torch.from_numpy(np.concatenate(lists)).to(device))
                    for i in range(K):
                        with torch.autocast('cuda', dtype=torch.bfloat16): pts = model.ctx(i, xs[i])
                        sc = (pts.reshape(B*C, D).half()@Gm[i].T).view(B, C, -1).masked_fill(~mask[:, :, None], -2.).amax(1)
                        if own is not None: sc[own[0], own[1]] = -2.
                        vals, rows = torch.topk(sc.float(), KEEP, dim=1); au, lm, be, _ = eng.aggregate(vals, rows, taus[i]); res[i][0][g:g+B] = au.cpu().numpy(); res[i][1][g:g+B] = lm.cpu().numpy(); res[i][2][g:g+B] = be.cpu().numpy()
            print(json.dumps(dict(swept=tag, events=n, seconds=round(time.perf_counter()-t))), flush=True); return res
        hw = bank.places(pool_uids[np.maximum(hctx, 0)], hctx >= 0); cw = bank.places(cctx, cctx >= 0)
        rh = sweep(hw, hdp, 'held-out-train'); rc = sweep(cw, None, 'cohort'); dev = np.isin(events, G['development_new']); out = {}

        def recall(auth, targets):
            return dict(events=int(len(auth)), recall_at_1=float(np.mean([int(x[0]) in t_ for x, t_ in zip(auth, targets)])), recall_at_10=float(np.mean([bool(set(x[:TOP].tolist()) & t_) for x, t_ in zip(auth, targets)])))
        ht = [set(ids[off[r]:off[r+1]].tolist()) for r in htgt]; dt = [set(tids[toff[e]:toff[e+1]].tolist()) for e in events[dev]]
        for i, name in enumerate(bank.names):
            d = a.output/name; d.mkdir()
            with (d/'answers.npz').open('xb') as f: np.savez(f, hold_auth=rh[i][0], hold_lmass=rh[i][1], hold_best=rh[i][2], event=events, auth=rc[i][0], lmass=rc[i][1], best=rc[i][2])
            rep = dict(schema=SCHEMA, stage='sense', sense=name, answers_file='answers.npz', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, embed=a.embed_pin, train=a.train_pin, file=file_sha(d/'answers.npz'),
                       held_out_train=recall(rh[i][0], ht), development_new=recall(rc[i][0][dev], dt), cohort_events_answered_not_scored=int((~dev).sum()), temperature=taus[i], code=code(), acceptance='author-checked')
            out[name] = dict(report=write_committed(d/'report.json', rep), held_out_train=rep['held_out_train']['recall_at_1'], development=rep['development_new']['recall_at_1'])
    finally:
        release_lease()
    pin = write_committed(a.output/'report.json', dict(schema=SCHEMA, stage='answer', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, train=a.train_pin, senses=out, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked'))
    print(json.dumps(dict(complete=True, report=pin, senses=out)), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('embed', 'roster', 'train', 'answer'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--store', type=Path, required=True); p.add_argument('--store-pin', required=True); p.add_argument('--vectors', type=Path); p.add_argument('--embed', type=Path); p.add_argument('--embed-pin')
    p.add_argument('--train', type=Path); p.add_argument('--train-pin'); p.add_argument('--limit', type=int, default=0); p.add_argument('--panel', choices=tuple(PANELS), default='a')
    a = p.parse_args(); need(not a.output.exists(), 'PANEL_OUTPUT_EXISTS'); a.output.mkdir(parents=True); dict(embed=stage_embed, roster=stage_roster, train=stage_train, answer=stage_answer)[a.stage](a)


if __name__ == '__main__':
    main()
