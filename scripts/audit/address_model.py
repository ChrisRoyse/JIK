"""The address model on the #30 next-citation task: an answer is the address of a real atom, never a predicted vector.

Written 2026-11-11 after citation-head-to-head-v3 (75671db1...) and the Johari reading on #30 (comment 6812829841):
the query model and its re-ranker were a token model rebuilt from MNLM parts (a sequence predictor, a softmax
readout, a learned fusion). This script has none of those. Operator, 2026-11-11: "implement your full proposed
architecture, leave nothing out". Everything below is fixed before any answer of this system is scored.

1. MEMORY (stage store; CPU). The store is rows, each a real TRAIN sentence with a typed edge to authorities:
     kind 0  "is followed by / cites": a pool row whose exact text holds a citation (events' pool-citing.npz);
     kind 1  "is the text of": a sentence of a TRAIN document that names itself ("[Cite as ...]" or "published in
             Ohio Official Reports at ..."), up to CONTENT sentences after its first that occur in no other TRAIN
             document. The authority is then an atom with its own text, not only what others say when citing it.
   Learning a fact is a write: rows can be appended with the instruments frozen (the write test below).
2. SENSES (stage train; frozen afterwards). One instrument per reading, each trained alone by contrast on the
   relation asked (context -> the real atom that follows it and its authority), never fused in training:
     six lens-relation senses  one per frozen lens of the roster: context sentence reading (768) and row reading
                               (768) -> 128, two small towers; nothing shared between senses;
     words                     hashed word and word-pair bags of the exact text, a table trained from scratch;
     word-interaction          word-level late interaction (each row word finds its best context word), its own
                               table, ranking the other senses' shortlist only.
   Chunk-preserving on both sides: a context is its last C sentences kept apart (a row is scored by its best
   context sentence), an authority is its rows kept apart (its score is the mass of its rows among the KEEP
   nearest). Training rows of the event's own document are removed. No sense sees another sense.
3. ADMISSION AND SUFFICIENCY (stage run; development sample only). Bits of Grounded Information, sections 8.5,
   11.2, 11.3, 12.2: held-out log-loss bound over ALL outcomes with the TRAIN frequency prior as the base;
   weights fitted on development fold 0, certified on fold 1 (2,000 case-cluster resamples). Greedy order on
   fold 0; D1 histogram NMI of the senses' scalar readings <= 0.6; D2 lower bound >= 0.05 bits beyond the
   admitted panel; known-zero controls (copy, doubled copy, noise) and planted positives (d = 2 and 0.5) decide
   whether the gate is usable; verdict ADMITTED / NOT_ADMITTED / UNDERPOWERED. Sufficiency: the chain-rule
   certificate (sum of certified lower bounds) against H(Y), the prior's cross-entropy on the same events.
4. CHOICE. Every sense ranks alone. The answer list is reciprocal-rank fusion (k = 60) over a roster chosen on
   development fold 0 (start from the best sense; add one only while recall@1 rises). Typed verdict per event:
   ANSWER iff at least MIN_SENSES senses each put the answer first with a best-row cosine above that sense's
   absolute cutoff (calibrated on held-out TRAIN documents to a false-accept rate FAR with an exact binomial
   test); otherwise REFUSE with the short senses named. Reported for the admitted senses (the reading of
   record; SENSORY_GAP if fewer than MIN_SENSES are admitted) and for all trained senses (provisional).
5. KERNEL. Rows touched by held-out TRAIN queries (each dense sense's 32 nearest), grown over 2,000 / 6,000 /
   20,000 queries; accepted at the smallest size whose kernel-only first answer equals the full store's on
   >= 0.95 of unseen development events. If accepted, query events are answered kernel-first and walk out to the
   full store only when the kernel's verdict is not ANSWER.
6. SURFACE AND GUARD. An answer is rendered as the citation's bytes with the supporting rows quoted. Guard, on a
   seeded sample: the quoted row's stored text must hold the answered citation under the cohort's own pattern,
   and each supporting lens sense is re-measured from the float bank (not the int8 index) against its cutoff.
7. WRITE TEST. Development documents' citing sentences are written to the store with every instrument frozen;
   a seeded sample of query events is answered before and after.

Head-to-head: audit/citation_head_to_head.py unchanged; this system is the `mnlm` arm with ONE readout, so the
scorer selects nothing. Confidence features handed to its calibrator: agreement counts, fused score and margin,
the typed verdicts, the answer's standing in each sense. Leave-one-sense-out is valid here: the fused first
answer with one sense removed from the roster, and each sense alone. Query events are read only after the
development checks pass (ADDRESS_* codes); typed-verdict precision and the write test are secondary readings.
Not used anywhere: a sequence predictor, autoregression, attention, a vocabulary softmax at answer time, a
pretrained generative model, a per-citation parameter. A softmax appears only inside each instrument's own
contrastive training and inside the bits estimator.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from text.constellation_corpus import file_sha, need

SCHEMA = 'address-model-v1'
C, D, HID, WA = 8, 128, 512, 8
NB, LW, LEXD = 1 << 18, 48, 96
NU, LU, LID = 65535, 24, 32
NEG, POS, LIPOS, BATCH, EPOCHS, LR, DECAY, WARMUP, CLIP, SEED = 65536, 16, 4, 256, 10, 1e-3, .01, 500, 1., 20261113
HOLD, CONTENT, CALIB, REFINE = 6000, 32, 20000, (2000, 6000, 20000)
KEEP, A, TOUCH, SHORT, TOP, RRF = 256, 32, 32, 20, 10, 60
FAR, ALPHA, FLOOR, CEIL, MIN_SENSES, KERNEL_GATE, BOOT = .05, .05, .05, .6, 5, .95, 2000
GUARD_SAMPLE, WRITE_SAMPLE, KERNEL_TEST, RENDER = 5000, 10000, 2000, 200
EXTRA = ('words', 'word-interaction')
SELF = re.compile(r'\[Cite as[^\]]*\]|published in Ohio Official Reports at[^\]\n]*')
CODE = ('audit/address_model.py', 'audit/address_answers.py', 'audit/address_continue.py', 'audit/citation_events.py', 'audit/citation_scored.py', 'audit/citation_query.py', 'audit/checkable_cohort.py', 'audit/full_snap_pool.py')


def code():
    base = Path(__file__).resolve().parents[1]; return {n: file_sha(base/n) for n in CODE}


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


def pool_paths(pool_dir):
    pool = json.loads(Path(json.loads((Path(pool_dir)/'report.json').read_bytes())['pool']['path']).read_bytes())
    return pool, Path(pool['vectors']['path']), Path(pool['index']['path'])


def padded(csr, width, pad, dtype):
    ptr = csr.indptr.astype(np.int64); n = np.diff(ptr); ok = np.arange(width)[None] < n[:, None]
    out = np.full((csr.shape[0], width), pad, dtype=dtype); pos = ptr[:-1, None]+np.arange(width)[None]; out[ok] = csr.indices[pos[ok]]; return out


def hash_chunk(texts):
    from sklearn.feature_extraction.text import HashingVectorizer
    kw = dict(alternate_sign=False, norm=None, binary=True, lowercase=True, dtype=np.float32)
    w = HashingVectorizer(n_features=NB, ngram_range=(1, 2), **kw).transform(texts); u = HashingVectorizer(n_features=NU, ngram_range=(1, 1), **kw).transform(texts)
    w.sort_indices(); u.sort_indices(); return padded(w, LW, NB, np.int32), padded(u, LU, NU, np.uint16)


def hashed(texts, uids):
    from joblib import Parallel, delayed
    lex = np.empty((len(uids), LW), dtype=np.int32); uni = np.empty((len(uids), LU), dtype=np.uint16)
    for k in range(0, len(uids), 1 << 18):
        t = texts.take(uids[k:k+(1 << 18)]); parts = Parallel(n_jobs=24)(delayed(hash_chunk)(t[j:j+(1 << 13)]) for j in range(0, len(t), 1 << 13))
        lex[k:k+len(t)] = np.concatenate([p[0] for p in parts]); uni[k:k+len(t)] = np.concatenate([p[1] for p in parts])
        print(json.dumps(dict(hashed=k+len(t), of=len(uids))), flush=True)
    return lex, uni


def csr(lists):
    off = np.zeros(len(lists)+1, dtype=np.int64); off[1:] = np.cumsum([len(x) for x in lists])
    return off, np.fromiter((v for x in lists for v in x), dtype=np.int64, count=int(off[-1]))


# ------------------------------------------------------------------------------------------------ stage store
def stage_store(a):
    from audit.checkable_cohort import Texts, citations
    from audit.citation_events import REUSE
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from claims.process_conditions import write_committed
    from model.legal_complete_answer_plan import SIDES
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'ADDRESS_EVENTS_PIN'); need(file_sha(a.pool/'report.json') == ev['pool'] and file_sha(a.checkable/'report.json') == ev['checkable'], 'ADDRESS_SOURCES')
    pool, vdir, _ = pool_paths(a.pool); pool_uids = np.load(vdir/'uids.npy'); P = len(pool_uids); corpus, *_ = prepare(ROOT); mapping = np.asarray(corpus.source.mapping, dtype=np.int64)
    pool_of = np.full(int(max(mapping.max(), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(P)
    pc = np.load(a.events/'pool-citing.npz'); cit = pc['rows']; coff, cids = pc['offsets'], pc['citations']; R0 = len(cit)
    lines = [c for c in (a.events/'vocabulary.txt').read_text(encoding='utf-8').split('\n') if c]; vocab = {c: i for i, c in enumerate(lines)}; V = ev['data']['train_universe']
    texts = Texts(REUSE); docs = np.flatnonzero(corpus.rows['side'] == SIDES.index('train')); rows = corpus.rows
    occ = np.bincount(mapping[np.concatenate([np.arange(int(rows[d]['start']), int(rows[d]['stop'])) for d in docs])], minlength=len(pool_of))
    # authorities that are documents of the store: a TRAIN document that names itself in its first sentences
    head_u, head_d = [], []
    for d in docs:
        lo, hi = int(rows[d]['start']), int(rows[d]['stop']); u = mapping[lo:min(lo+4, hi)]; head_u.append(u); head_d.extend([int(d)]*len(u))
    own = {}
    for d, t in zip(head_d, texts.take(np.concatenate(head_u))):
        m = SELF.search(t)
        if m and d not in own:
            got = [vocab[c] for c in dict.fromkeys(citations(m.group(0))) if c in vocab and vocab[c] < V]
            if got: own[d] = got[:WA]
    con_auth = {}
    for d, got in own.items():
        lo, hi = int(rows[d]['start']), int(rows[d]['stop']); u = mapping[lo+1:hi]; u = u[occ[u] == 1]; r = pool_of[u]; r = r[r >= 0]
        for x in list(dict.fromkeys(r.tolist()))[:CONTENT]: con_auth.setdefault(x, got)
    con = np.array(sorted(con_auth), dtype=np.int64); S = R0+len(con)
    pool_row = np.concatenate([cit, con]); kind = np.concatenate([np.zeros(R0, np.int8), np.ones(len(con), np.int8)])
    aoff2, aids2 = csr([con_auth[int(x)] for x in con]); auth_off = np.concatenate([coff, coff[-1]+aoff2[1:]]); auth_ids = np.concatenate([cids, aids2])
    cit_of = np.full(P, -1, dtype=np.int64); cit_of[cit] = np.arange(R0); con_of = np.full(P, -1, dtype=np.int64); con_of[con] = R0+np.arange(len(con))
    lists = []
    for d in docs:
        r = pool_of[mapping[int(rows[d]['start']):int(rows[d]['stop'])]]; r = r[r >= 0]; s = np.concatenate([cit_of[r], con_of[r]]); lists.append(np.unique(s[s >= 0]).tolist())
    doff, drows = csr(lists)
    np.savez(a.output/'store.npz', pool_row=pool_row, kind=kind, auth_off=auth_off, auth_ids=auth_ids, docs=docs, doc_off=doff, doc_rows=drows)
    print(json.dumps(dict(rows=S, citing=R0, content=len(con), self_naming_documents=len(own), seconds=round(time.perf_counter()-began))), flush=True)
    # the words of every pool sentence and every cohort sentence (exact text; hashed, no vocabulary file)
    lex, uni = hashed(texts, pool_uids); np.save(a.output/'lex-pool.npy', lex); np.save(a.output/'uni-pool.npy', uni); del lex, uni
    cases = np.load(a.checkable/'cases.npz'); cu = np.unique(np.concatenate([cases['prefix'], cases['reference']])); lex, uni = hashed(texts, cu)
    np.save(a.output/'cohort-uids.npy', cu); np.save(a.output/'lex-cohort.npy', lex); np.save(a.output/'uni-cohort.npy', uni)
    files = ('store.npz', 'lex-pool.npy', 'uni-pool.npy', 'cohort-uids.npy', 'lex-cohort.npy', 'uni-cohort.npy')
    report = dict(schema=SCHEMA, stage='store', complete=True, events=a.events_pin, rows=S, citing_rows=R0, content_rows=int(len(con)), self_naming_documents=len(own),
                  authorities_with_own_text=int(len({x for g in own.values() for x in g})), train_documents=int(len(docs)), pool_rows=P, cohort_sentences=int(len(cu)),
                  buckets=dict(words=NB, per_sentence=LW, unigrams=NU, unigrams_per_sentence=LU), files={n: file_sha(a.output/n) for n in files},
                  seconds=time.perf_counter()-began, code=code(), model_read=False, acceptance='author-checked')
    pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, rows=S, content=int(len(con)))), flush=True)


# ------------------------------------------------------------------------------------------------ instruments
class Tower(nn.Module):
    """One relation instrument: a context-sentence tower and a row tower into the same D-space; nothing shared with any other sense."""
    def __init__(self, width):
        super().__init__(); self.f1 = nn.Linear(width, HID); self.pos = nn.Parameter(torch.zeros(C, HID)); self.f2 = nn.Linear(HID, D)
        self.g1 = nn.Linear(width, HID); self.kind = nn.Parameter(torch.zeros(2, HID)); self.g2 = nn.Linear(HID, D); self.log_t = nn.Parameter(torch.tensor(math.log(.05)))

    def ctx(self, x):  # (B, C, width) -> (B, C, D) unit
        return F.normalize(self.f2(F.gelu(self.f1(x)+self.pos)), dim=-1)

    def row(self, x, kind):  # (N, width), (N,) -> (N, D) unit
        return F.normalize(self.g2(F.gelu(self.g1(x)+self.kind[kind])), dim=-1)


class Senses(nn.Module):
    def __init__(self, K):
        super().__init__(); self.K = K; self.lens = nn.ModuleList(Tower(768) for _ in range(K)); self.words = Tower(LEXD)
        self.table = nn.EmbeddingBag(NB+1, LEXD, mode='sum', padding_idx=NB); self.li = nn.Embedding(NU+1, LID, padding_idx=NU); self.liw = nn.Embedding(NU+1, 1, padding_idx=NU)
        self.li_t = nn.Parameter(torch.tensor(math.log(.05))); self.register_buffer('mu', torch.zeros(K, 768)); self.register_buffer('sd', torch.ones(K))

    def bag(self, ids):  # (..., LW) -> (..., LEXD) unit
        return F.normalize(self.table(ids.reshape(-1, ids.shape[-1]).long()), dim=-1).view(*ids.shape[:-1], LEXD)

    def ctx_points(self, x, lex):  # x (B, C, K, 768) raw readings -> D-space points of the K+1 dense senses
        x = (x-self.mu)/self.sd[:, None]; return [self.lens[i].ctx(x[:, :, i]) for i in range(self.K)]+[self.words.ctx(self.bag(lex))]

    def row_points(self, x, kind, lex):  # x (N, K, 768)
        x = (x-self.mu)/self.sd[:, None]; return [self.lens[i].row(x[:, i], kind) for i in range(self.K)]+[self.words.row(self.bag(lex), kind)]

    def taus(self):
        return [t.log_t.exp() for t in self.lens]+[self.words.log_t.exp(), self.li_t.exp()]

    def interaction(self, ctx_ids, row_ids):
        """Word-level late interaction. ctx_ids (B, V) and row_ids (B, M, W) or (N, W) shared -> (B, M) or (B, N): weighted mean over row words of the best context word."""
        ec = F.normalize(self.li(ctx_ids.long()), dim=-1); cm = ctx_ids != NU; rid = row_ids.long(); er = F.normalize(self.li(rid), dim=-1); w = F.softplus(self.liw(rid)).squeeze(-1)*(rid != NU)
        eq = 'bmwd,bvd->bmwv' if rid.dim() == 3 else 'nwd,bvd->bnwv'
        sim = torch.einsum(eq, er, ec).masked_fill(~cm[:, None, None, :], -1.).amax(-1); return (sim*w).sum(-1)/w.sum(-1).clamp(min=1e-6)


def train_events(corpus, st, pool_of, order):
    """Every transition of the given TRAIN documents whose next sentence is a citing row: context pool rows (right-aligned), the citing store row, the document's place in store.docs."""
    mapping = corpus.source.mapping; R0 = int((st['kind'] == 0).sum()); P = int(pool_of.max())+1
    row_cit = np.full(P, -1, dtype=np.int64); row_cit[st['pool_row'][:R0]] = np.arange(R0); ctx, tgt, dp = [], [], []
    for d in order:
        row = corpus.rows[d]; u = np.asarray(mapping[int(row['start']):int(row['stop'])], dtype=np.int64); r = pool_of[u]; t = np.where(r >= 0, row_cit[np.maximum(r, 0)], -1)
        ps = np.flatnonzero(t >= 0); ps = ps[ps >= 1]
        if not len(ps): continue
        idx = ps[:, None]-C+np.arange(C)[None]; c = np.where(idx >= 0, r[np.maximum(idx, 0)], -1); ctx.append(c); tgt.append(t[ps]); dp.append(np.full(len(ps), np.searchsorted(st['docs'], d)))
    return np.concatenate(ctx), np.concatenate(tgt), np.concatenate(dp)


class Memory:
    """The store on the GPU: each row's six int8 index readings, its words, its kind and its authorities."""
    def __init__(self, st, q8, scale, lex_pool, uni_pool, total, device):
        pr = st['pool_row']; self.S = len(pr); self.device = device; o = np.argsort(pr, kind='stable'); self.q8, self.scale = [], []
        for q, s in zip(q8, scale):
            block = np.empty((self.S, 768), dtype=np.int8); block[o] = q[pr[o]]; self.q8.append(torch.from_numpy(block).to(device)); self.scale.append(torch.from_numpy(np.asarray(s[pr], dtype=np.float32)).to(device))
        self.kind = torch.from_numpy(st['kind'].astype(np.int64)).to(device); self.lex = torch.from_numpy(lex_pool[pr]).to(device); self.uni = torch.from_numpy(uni_pool[pr].astype(np.int32)).to(device)
        off, ids = st['auth_off'], st['auth_ids']; n = np.diff(off); pad = np.full((self.S, WA), -1, dtype=np.int64)
        for j in range(WA):
            m = n > j; pad[m, j] = ids[off[:-1][m]+j]
        self.auth = torch.from_numpy(pad).to(device); self.truncated = int((n > WA).sum()); self.total = total
        order = np.argsort(ids, kind='stable'); self.inv_rows = np.repeat(np.arange(self.S), n)[order]; self.inv_off = np.searchsorted(ids[order], np.arange(total+1))

    def x(self, rows):  # (N,) -> (N, K, 768) float
        return torch.stack([q[rows].float()*s[rows, None] for q, s in zip(self.q8, self.scale)], 1)


def load_store(a, ev_pin):
    sr = pinned(a.store, a.store_pin, 'ADDRESS_STORE_PIN'); need(sr['stage'] == 'store' and sr['events'] == ev_pin and all(file_sha(a.store/n) == s for n, s in sr['files'].items()), 'ADDRESS_STORE_FILES')
    return sr, dict(np.load(a.store/'store.npz'))


def stage_train(a):
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.full_snap_pool import ROOT
    from audit.legal_complete_answer_consumer import prepare
    from audit.pick_scorer import ORDER_SEED
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.legal_complete_answer_plan import SIDES
    began = time.perf_counter(); ev = pinned(a.events, a.events_pin, 'ADDRESS_EVENTS_PIN'); sr, st = load_store(a, a.events_pin); pool, vdir, ix = pool_paths(a.pool); roster = tuple(pool['roster']); K = len(roster)
    corpus, *_ = prepare(ROOT); need(tuple(corpus.cache.roster) == roster, 'ADDRESS_ROSTER'); pool_uids = np.load(vdir/'uids.npy'); P = len(pool_uids); total = ev['data']['train_universe']+ev['data']['cohort_only_citations']
    pool_of = np.full(int(max(int(np.max(corpus.source.mapping)), pool_uids.max()))+1, -1, dtype=np.int64); pool_of[pool_uids] = np.arange(P)
    order = np.random.default_rng(ORDER_SEED).permutation(np.flatnonzero(corpus.rows['side'] == SIDES.index('train'))); train_docs, hold_docs = order[:-HOLD], order[-HOLD:]
    if a.limit: train_docs = train_docs[:a.limit]; hold_docs = hold_docs[:max(50, a.limit//10)]
    ctx, tgt, dp = train_events(corpus, st, pool_of, train_docs); hctx, htgt, hdp = train_events(corpus, st, pool_of, hold_docs); E = len(tgt)
    t = time.perf_counter(); q8 = [np.load(ix/f'q8-{i}.npy', mmap_mode='r' if a.limit else None) for i in range(K)]; scale = [np.load(ix/f'scale-{i}.npy') for i in range(K)]
    lex_pool = np.load(a.store/'lex-pool.npy'); uni_pool = np.load(a.store/'uni-pool.npy'); read_seconds = time.perf_counter()-t
    print(json.dumps(dict(events=E, held_out_events=len(htgt), documents=len(train_docs), read_seconds=round(read_seconds))), flush=True)
    gpu_ready(a.output); take_lease('30', 'address-train')
    try:
        device = 'cuda:0'; torch.cuda.set_device(0); torch.manual_seed(SEED); mem = Memory(st, q8, scale, lex_pool, uni_pool, total, device); S = mem.S; model = Senses(K).to(device)
        with torch.no_grad():
            probe = torch.from_numpy(np.random.default_rng(SEED).choice(S, min(S, 100000), replace=False)).to(device); xs = mem.x(probe); model.mu.copy_(xs.mean(0)); model.sd.copy_((xs-xs.mean(0)).pow(2).mean((0, 2)).sqrt())
        params = sum(p.numel() for p in model.parameters()); decay = [p for n, p in model.named_parameters() if p.ndim >= 2 and not n.startswith(('table', 'li'))]; plain = [p for n, p in model.named_parameters() if not (p.ndim >= 2 and not n.startswith(('table', 'li')))]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=DECAY), dict(params=plain, weight_decay=0.)], lr=LR); epochs = 1 if a.limit else EPOCHS; steps = epochs*math.ceil(E/BATCH)
        off, ids = st['auth_off'], st['auth_ids']; docflag = np.full(S, -1, dtype=np.int64); doff, drows = st['doc_off'], st['doc_rows']; names = list(roster)+list(EXTRA)

        def losses(idx, ectx, etgt, edp, rng):
            B = len(idx); dps = edp[idx]
            for d in np.unique(dps): docflag[drows[doff[d]:doff[d+1]]] = d
            pos_rows, li_rows, tg = [], [], np.full((B, WA), -9, dtype=np.int64)
            for j, e in enumerate(idx):
                au = ids[off[etgt[e]]:off[etgt[e]+1]][:WA]; tg[j, :len(au)] = au; h = np.concatenate([mem.inv_rows[mem.inv_off[x]:mem.inv_off[x+1]] for x in au])
                if len(h) > 4*POS: h = h[rng.integers(0, len(h), 4*POS)]
                h = np.unique(h[docflag[h] != dps[j]]); h = rng.permutation(h)[:POS]; pos_rows.append(h); li_rows.append(h[:LIPOS])
            cand = np.unique(np.concatenate(pos_rows+[rng.integers(0, S, NEG)])); flag = torch.from_numpy(docflag[cand]).to(device)
            for d in np.unique(dps): docflag[drows[doff[d]:doff[d+1]]] = -1
            cg = torch.from_numpy(cand).to(device); own = flag[None] == torch.from_numpy(dps).to(device)[:, None]; ap = mem.auth[cg]; tgt_g = torch.from_numpy(tg).to(device)
            pos = torch.cat([(ap[None, :, :, None] == tgt_g[g:g+32, None, None, :]).any(3).any(2) for g in range(0, B, 32)]) & ~own; keep = pos.any(1)
            r = ectx[idx]; m = r >= 0; flat = np.where(m, r, 0).ravel(); uq, inv = np.unique(flat, return_inverse=True)
            x = torch.from_numpy(np.stack([np.asarray(q8[i][uq], dtype=np.float32)*scale[i][uq, None] for i in range(K)], 1)[inv]).to(device).view(B, C, K, 768)
            mask = torch.from_numpy(m).to(device); lex = torch.from_numpy(lex_pool[flat]).to(device).view(B, C, LW); uni = uni_pool[flat].astype(np.int32).reshape(B, C, LU); uni[~m] = NU
            uni = torch.from_numpy(uni.reshape(B, C*LU)).to(device); out = []
            with torch.autocast('cuda', dtype=torch.bfloat16):
                cp = model.ctx_points(x, lex); rp = model.row_points(mem.x(cg), mem.kind[cg], mem.lex[cg]); ts = model.taus()
                for s in range(K+1):
                    sim = torch.einsum('bcd,nd->bcn', cp[s], rp[s]).masked_fill(~mask[:, :, None], -2.).amax(1).float()/ts[s]; sim = sim.masked_fill(own, -math.inf)
                    out.append((torch.logsumexp(sim, 1)-torch.logsumexp(sim.masked_fill(~pos, -math.inf), 1))[keep].mean())
                sub = np.unique(np.concatenate(li_rows)) if sum(len(h) for h in li_rows) else cand[:1]; cols = torch.from_numpy(np.searchsorted(cand, sub)).to(device)
                sim = torch.cat([model.interaction(uni[g:g+32], mem.uni[cg[cols]]) for g in range(0, B, 32)]).float()/ts[K+1]; sim = sim.masked_fill(own[:, cols], -math.inf); p2 = pos[:, cols]; k2 = p2.any(1)
                out.append((torch.logsumexp(sim, 1)-torch.logsumexp(sim.masked_fill(~p2, -math.inf), 1))[k2].mean() if bool(k2.any()) else sim.sum()*0)
            return torch.stack(out), int(keep.sum())

        def held_out():
            model.eval(); rng = np.random.default_rng(SEED-2); tot = torch.zeros(K+2, device=device); n = 0
            with torch.no_grad():
                for g in range(0, min(len(htgt), 8*BATCH), BATCH):
                    l, k = losses(np.arange(g, min(g+BATCH, len(htgt))), hctx, htgt, hdp, rng)
                    if k: tot += torch.nan_to_num(l)*k; n += k
            model.train(); return {nm: float(v) for nm, v in zip(names, (tot/max(n, 1)).tolist())}
        groups_ = [list(t_.parameters()) for t_ in model.lens]+[list(model.words.parameters())+list(model.table.parameters()), list(model.li.parameters())+list(model.liw.parameters())+[model.li_t]]  # one sense's gradient never scales another's
        log = [dict(epoch=0, held_out=held_out())]; print(json.dumps(log[-1]), flush=True); step = 0; t0 = time.perf_counter(); first = None
        for epoch in range(epochs):
            rng = np.random.default_rng(SEED+epoch); perm = rng.permutation(E); run = torch.zeros(K+2, device=device); seen = 0
            for g in range(0, E, BATCH):
                if step == 0: torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats(); ts0 = time.perf_counter()
                for gr in opt.param_groups: gr['lr'] = LR*min(1., (step+1)/WARMUP)*(.05+.95*.5*(1+math.cos(math.pi*step/steps)))
                l, k = losses(perm[g:g+BATCH], ctx, tgt, dp, rng)
                if k:
                    need(bool(torch.isfinite(l).all()), 'ADDRESS_NONFINITE_LOSS'); opt.zero_grad(set_to_none=True); l.sum().backward()
                    for grp in groups_: torch.nn.utils.clip_grad_norm_(grp, CLIP)
                    opt.step(); run += l.detach(); seen += 1
                if step == 0: torch.cuda.synchronize(); first = dict(seconds=time.perf_counter()-ts0, peak_gib=torch.cuda.max_memory_allocated()/2**30); print(json.dumps(dict(first_step=first)), flush=True)
                step += 1
                if step % 500 == 0:
                    rec = dict(step=step, of=steps, epoch=epoch, loss={nm: round(v, 4) for nm, v in zip(names, (run/max(seen, 1)).tolist())}, seconds=round(time.perf_counter()-t0)); print(json.dumps(rec), flush=True); run.zero_(); seen = 0
                if a.limit and step >= max(60, a.limit//10): break
            torch.save(model.state_dict(), a.output/f'epoch-{epoch+1}.pt'); log.append(dict(epoch=epoch+1, held_out=held_out(), tau={nm: float(v.detach()) for nm, v in zip(names, model.taus())})); print(json.dumps(log[-1]), flush=True)
        files = {f'epoch-{e+1}.pt': file_sha(a.output/f'epoch-{e+1}.pt') for e in range(epochs)}
        report = dict(schema=SCHEMA, stage='train', complete=True, smoke=bool(a.limit), events=a.events_pin, store=a.store_pin, roster=roster, senses=names, parameters=params, context=C, width=D, hidden=HID,
                      epochs=epochs, batch=BATCH, negatives=NEG, positives=POS, lr=LR, seed=SEED, documents=int(len(train_docs)), held_out_documents=int(len(hold_docs)), transitions=E, steps=step, first_step=first,
                      log=log, files=files, own_document_rows='removed from candidates and positives', seconds=dict(read=read_seconds, total=time.perf_counter()-began), code=code(), acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, parameters=params)), flush=True)
    finally:
        release_lease()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--stage', choices=('store', 'train', 'run'), required=True)
    p.add_argument('--output', type=Path, required=True); p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--pool', type=Path, required=True)
    p.add_argument('--checkable', type=Path, required=True); p.add_argument('--store', type=Path); p.add_argument('--store-pin'); p.add_argument('--train', type=Path); p.add_argument('--train-pin'); p.add_argument('--limit', type=int, default=0); p.add_argument('--trail', action='store_true'); p.add_argument('--extra', type=Path, action='append'); p.add_argument('--extra-pin', action='append'); p.add_argument('--fresh', action='store_true'); p.add_argument('--roster', action='append'); p.add_argument('--admission', type=Path); p.add_argument('--admission-pin')
    a = p.parse_args(); need(not a.output.exists(), 'ADDRESS_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    if a.stage == 'run':
        from audit.address_answers import stage_run; stage_run(a)
    else: dict(store=stage_store, train=stage_train)[a.stage](a)


if __name__ == '__main__':
    main()
