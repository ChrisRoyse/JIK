"""Predeclared token-LM baseline for the #30 head-to-head: tokenizer, packing, sizing, training, generation.

Written 2026-11-09, before either system is scored on the checkable cohort (audit/checkable_cohort.py).
Same data as the MNLM: the 91,540 TRAIN documents of the pinned legal corpus, in attested order, as
their exact sentences (atoms). A document is [BOS] s1 [SEP] s2 [SEP] ... sn [EOD]; the model is told
where sentences end, exactly as the MNLM is given atoms. No pretrained weight, tokenizer or text model.

--stage tokenizer (CPU): byte-level BPE, VOCAB entries incl. 4 specials, trained on the TRAIN-attested
  unique sentences only. Gate: decode(encode(t)) == t for every TRAIN-attested, prefix and reference
  sentence (a reference the tokenizer cannot reproduce byte-exactly would be unreachable). Packs the TRAIN
  stream (uint16) and sizes both arms (below) from measured counts.
Arms (fixed now; no hyperparameter search):
  small    params matched: width 128, 6 layers, 4 heads (MNLM predictor 2,282,086 trainable parameters).
  matched  compute matched: the shape in SHAPES whose 6*N*(EPOCHS*D) is nearest in log to C_MNLM =
           6*2,282,086*(3 epochs * 6,547,176 TRAIN atoms) + sum over the six frozen lenses of
           2*params_lens*tokens_lens(TRAIN), tokens_lens measured with each lens's own tokenizer
           (its max length) on SAMPLE seeded TRAIN sentences and scaled to all TRAIN sentences. This
           counts the lens readings the MNLM trains on as its compute (the conservative choice).
  Both: EPOCHS=3 over the TRAIN stream (the MNLM's passes), context 2048, 32 windows per step (micro 8), AdamW
  (0.9, 0.95), weight decay 0.1, peak lr 6e-4*sqrt(768/width), 2% warmup, cosine to 10%, clip 1.0, bf16
  autocast, seed SEED. Reported only: token CE on the first 300 development cases' continuations.
--stage generate: each cohort case, prefix [BOS] p1 [SEP] (p2 [SEP]), temperature-1 sampling with the
  case's own seed until [EOD] or CAP tokens; a sliding window of 2048 tokens. Per emitted sentence: its
  exact text, its joint log-probability (tokens plus its terminator) and its terminator. A sentence cut by
  CAP is not emitted (counted). Gate: a re-run of the first REPEAT cases with the same schedule is identical.
"""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from claims.process_conditions import write_committed
from text.constellation_corpus import file_sha, need

SCHEMA = 'token-baseline-v1'
ROOT = Path('/zfs/archive/mnlm/evidence/fsv/29')
REUSE = ROOT/'legal-input-reuse-v1-20261022'
COHORT = (ROOT/'planned-answer-cohort-full-v1-20261107', '68db2eb417b4e4e92b822237b6bdcd55242bd49d8539cbb76d22e4b1100d9c20')
MICRO = 8
VOCAB, CONTEXT, BATCH, EPOCHS, SEED, SAMPLE, CAP, REPEAT, DEV = 8192, 2048, 32, 3, 20261109, 100_000, 16384, 64, 300
MNLM = dict(parameters=2282086, epochs=3, train_atoms=6547176)
LENSES = {'all-mpnet-base-v2': ('sentence-transformers/all-mpnet-base-v2', 384), 'codebert-mean': ('microsoft/codebert-base', 512),
          'e5-base-v2': ('intfloat/e5-base-v2', 512), 'finbert-mean': ('ProsusAI/finbert', 512),
          'pubmedbert-embeddings': ('NeuML/pubmedbert-base-embeddings', 512), 'specter2-base': ('allenai/specter2_base', 512)}
SMALL = dict(width=128, layers=6, heads=4)
SHAPES = [dict(width=w, layers=l, heads=w//64) for w, l in ((384, 6), (512, 8), (640, 10), (768, 10), (768, 12), (1024, 12), (1024, 16), (1280, 18))]
CODE = ('audit/token_baseline.py', 'model/token_baseline.py', 'audit/checkable_cohort.py')


def code():
    base = Path(__file__).resolve().parents[1]; return {n: file_sha(base/n) for n in CODE}


def pinned(path, pin, tag):
    need(file_sha(path/'report.json') == pin, tag); return json.loads((path/'report.json').read_bytes())


def lr_at(step, total, peak):
    warm = max(1, int(.02*total))
    if step < warm: return peak*(step+1)/warm
    t = (step-warm)/max(1, total-warm); return peak*(.1+.9*.5*(1+math.cos(math.pi*t)))


# ---------------------------------------------------------------- tokenizer, packing, sizing (CPU)
def stage_tokenizer(a):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from audit.checkable_cohort import Texts
    from model.token_baseline import SPECIAL, BOS, SEP, EOD
    from model.legal_complete_answer_plan import Source
    began = time.perf_counter(); cohort_dir = Path(a.checkable)
    ck = pinned(cohort_dir, a.checkable_pin, 'TOKEN_CHECKABLE_PIN')
    attested = np.load(cohort_dir/'train-attested.npy'); cases = np.load(cohort_dir/'cases.npz')
    need(file_sha(cohort_dir/'train-attested.npy') == ck['files']['train-attested.npy'] and file_sha(cohort_dir/'cases.npz') == ck['files']['cases.npz'], 'TOKEN_CHECKABLE_FILES')
    texts = Texts(REUSE); train_uids = np.flatnonzero(attested)
    t = time.perf_counter(); train_texts = []
    for k in range(0, len(train_uids), 1 << 18): train_texts.extend(texts.take(train_uids[k:k+(1 << 18)]))
    read_s = time.perf_counter()-t
    tok = Tokenizer(models.BPE()); tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=VOCAB, special_tokens=list(SPECIAL), initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                  show_progress=False)
    t = time.perf_counter(); tok.train_from_iterator(train_texts, trainer=trainer, length=len(train_texts)); train_s = time.perf_counter()-t
    need(tok.get_vocab_size() == VOCAB and all(tok.token_to_id(s) == i for i, s in enumerate(SPECIAL)), 'TOKEN_VOCAB')
    tok.save(str(a.output/'tokenizer.json'))
    tok = Tokenizer.from_file(str(a.output/'tokenizer.json'))

    def encode_all(values):
        ids = [e.ids for e in tok.encode_batch(values, add_special_tokens=False)]
        back = tok.decode_batch(ids, skip_special_tokens=False)
        bad = sum(x != y for x, y in zip(back, values)); return ids, bad
    t = time.perf_counter(); lengths = np.zeros(len(train_uids), dtype=np.int64); flat = []; bad = 0
    for k in range(0, len(train_texts), 1 << 16):
        ids, b = encode_all(train_texts[k:k+(1 << 16)]); bad += b
        lengths[k:k+len(ids)] = [len(x) for x in ids]; flat.extend(np.asarray(x, dtype=np.uint16) for x in ids)
    need(bad == 0, f'TOKEN_ROUNDTRIP_TRAIN_{bad}')
    other = np.unique(np.concatenate([cases['prefix'], cases['reference']])); other_texts = texts.take(other)
    other_ids, b = encode_all(other_texts); need(b == 0, f'TOKEN_ROUNDTRIP_COHORT_{b}')
    need(all(0 < len(x) for x in other_ids) and all(0 < n for n in lengths), 'TOKEN_EMPTY_SENTENCE')
    encode_s = time.perf_counter()-t
    # uid -> tokens (TRAIN-attested and every cohort sentence)
    uids = np.unique(np.concatenate([train_uids, other])); where = {}
    for u, x in zip(train_uids.tolist(), flat): where[u] = x
    for u, x in zip(other.tolist(), other_ids): where.setdefault(u, np.asarray(x, dtype=np.uint16))
    offsets = np.zeros(len(uids)+1, dtype=np.int64); offsets[1:] = np.cumsum([len(where[u]) for u in uids.tolist()])
    stream = np.empty(int(offsets[-1]), dtype=np.uint16)
    for i, u in enumerate(uids.tolist()): stream[offsets[i]:offsets[i+1]] = where[u]
    np.save(a.output/'sentence-uids.npy', uids); np.save(a.output/'sentence-offsets.npy', offsets); np.save(a.output/'sentence-tokens.npy', stream)
    del where, flat
    # TRAIN stream, attested order
    source = Source(ROOT)
    try:
        index = np.searchsorted(uids, source.mapping); length = (offsets[1:]-offsets[:-1])
        train_docs = np.flatnonzero(source.sides == 0); need(len(train_docs) == 91540, 'TOKEN_TRAIN_DOCUMENTS')
        total = int(sum(int(length[index[lo:hi]].sum())+(hi-lo)+1 for lo, hi in source.documents[train_docs]))
        out = np.lib.format.open_memmap(a.output/'train-stream.npy', mode='w+', dtype=np.uint16, shape=(total,)); c = 0; atoms = 0
        for lo, hi in source.documents[train_docs]:
            out[c] = BOS; c += 1
            for j, i in enumerate(index[lo:hi]):
                n = int(length[i]); out[c:c+n] = stream[offsets[i]:offsets[i]+n]; c += n
                out[c] = EOD if j == hi-lo-1 else SEP; c += 1
            atoms += int(hi-lo)
        need(c == total and atoms == MNLM['train_atoms'], 'TOKEN_STREAM_COUNT'); out.flush(); del out
        occ = np.bincount(source.mapping[source.atom_sides == 0], minlength=len(attested))
    finally:
        source.close()
    # sizing: lens tokens on a seeded TRAIN sample, scaled; lens parameter counts
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    os.environ['HF_HUB_OFFLINE'] = '1'
    rng = np.random.default_rng(SEED); pick = rng.choice(len(train_uids), SAMPLE, replace=False)
    occ_train = occ[train_uids]
    sample = [train_texts[i] for i in pick]; weights = occ_train[pick].astype(np.float64); scale = MNLM['train_atoms']/weights.sum()
    lens = {}
    for name, (repo, max_len) in LENSES.items():
        tz = AutoTokenizer.from_pretrained(repo, local_files_only=True)
        n = np.array([len(x) for x in tz(sample, add_special_tokens=True)['input_ids']], dtype=np.float64)
        windows = np.ceil(n/max_len); tokens = float((np.minimum(n, max_len*windows)*weights).sum()*scale)
        m = AutoModel.from_pretrained(repo, local_files_only=True); params = sum(p.numel() for p in m.parameters()); del m
        lens[name] = dict(repo=repo, parameters=params, tokens_train=tokens, flops=2.*params*tokens)
    D = total; c_pred = 6.*MNLM['parameters']*MNLM['epochs']*MNLM['train_atoms']; c_lens = sum(v['flops'] for v in lens.values()); C = c_pred+c_lens
    from model.token_baseline import TokenLM, parameters

    def n_params(shape):
        with torch.device('meta'): return parameters(TokenLM(VOCAB, **shape))
    cand = [dict(shape=s, parameters=n_params(s), flops=6.*n_params(s)*EPOCHS*D) for s in SHAPES]
    best = min(cand, key=lambda x: abs(math.log(x['flops']/C)))
    small_n = n_params(SMALL)
    report = dict(schema=SCHEMA, stage='tokenizer', complete=True, checkable=a.checkable_pin, vocab=VOCAB,
                  files={n: file_sha(a.output/n) for n in ('tokenizer.json', 'sentence-uids.npy', 'sentence-offsets.npy', 'sentence-tokens.npy', 'train-stream.npy')},
                  roundtrip=dict(train_sentences=len(train_texts), cohort_sentences=len(other), failures=0),
                  train=dict(documents=91540, atoms=atoms, tokens=D, tokens_per_atom=D/atoms),
                  sizing=dict(mnlm_predictor_flops=c_pred, lens=lens, lens_flops=c_lens, mnlm_flops=C, candidates=cand,
                              matched=best, matched_ratio=best['flops']/C,
                              small=dict(shape=SMALL, parameters=small_n, ratio_to_mnlm=small_n/MNLM['parameters'], flops=6.*small_n*EPOCHS*D),
                              note='projected FLOPs (6ND training, 2ND frozen-lens inference); lens tokens measured on a seeded sample'),
                  seconds=dict(read=read_s, train_tokenizer=train_s, encode=encode_s, total=time.perf_counter()-began),
                  code=code(), acceptance='author-checked')
    need(abs(small_n/MNLM['parameters']-1) <= .05, 'TOKEN_SMALL_NOT_MATCHED')
    pin = write_committed(a.output/'report.json', report)
    print(json.dumps(dict(complete=True, report=pin, train=report['train'], sizing=dict(mnlm=C, matched=best, small=small_n))), flush=True)


# ---------------------------------------------------------------- training (GPU)
def stage_train(a):
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    from model.token_baseline import TokenLM, parameters
    began = time.perf_counter(); tk = pinned(Path(a.tokens), a.tokens_pin, 'TOKEN_TOKENS_PIN')
    need(file_sha(Path(a.tokens)/'train-stream.npy') == tk['files']['train-stream.npy'], 'TOKEN_STREAM_PIN')
    shape = SMALL if a.arm == 'small' else tk['sizing']['matched']['shape']
    stream = np.load(Path(a.tokens)/'train-stream.npy', mmap_mode='r'); D = len(stream); need(D == tk['train']['tokens'], 'TOKEN_STREAM_LENGTH')
    windows = (D-1)//CONTEXT; steps_per_epoch = windows//BATCH; total = EPOCHS*steps_per_epoch
    if a.limit: total = a.limit  # smoke only: the first N steps of the same schedule shape
    gpu_ready(a.output); take_lease('30', f'token-baseline-train-{a.arm}')
    try:
        device = 'cuda:0'; torch.manual_seed(SEED); torch.backends.cuda.matmul.allow_tf32 = True
        model = TokenLM(VOCAB, **shape).to(device); n = parameters(model)
        peak = 6e-4*math.sqrt(768/shape['width'])
        decay = [p for p in model.parameters() if p.ndim >= 2]; keep = [p for p in model.parameters() if p.ndim < 2]
        opt = torch.optim.AdamW([dict(params=decay, weight_decay=.1), dict(params=keep, weight_decay=0.)], lr=peak, betas=(.9, .95), fused=True)
        data = torch.from_numpy(np.asarray(stream[:windows*CONTEXT+1]).astype(np.int64))
        step = 0; t = time.perf_counter(); log = []
        for epoch in range(EPOCHS):
            order = torch.from_numpy(np.random.default_rng(SEED+epoch).permutation(windows)[:steps_per_epoch*BATCH])
            for k in range(steps_per_epoch):
                if step >= total: break
                idx = order[k*BATCH:(k+1)*BATCH]
                rows = (idx[:, None]*CONTEXT+torch.arange(CONTEXT+1)[None])
                batch = data[rows].to(device, non_blocking=True)
                for g in opt.param_groups: g['lr'] = lr_at(step, total, peak)
                opt.zero_grad(set_to_none=True); loss = 0.
                for m in range(0, BATCH, MICRO):
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        logits = model(batch[m:m+MICRO, :-1])
                    part = torch.nn.functional.cross_entropy(logits.float().view(-1, VOCAB), batch[m:m+MICRO, 1:].reshape(-1))*(MICRO/BATCH)
                    part.backward(); loss = loss+part.detach()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.); opt.step(); step += 1
                need(math.isfinite(float(loss)) if step % 50 == 0 else True, 'TOKEN_TRAIN_NONFINITE')
                if step % 500 == 0 or step == total:
                    rec = dict(step=step, of=total, epoch=epoch, loss=float(loss), lr=lr_at(step-1, total, peak), seconds=round(time.perf_counter()-t))
                    log.append(rec); print(json.dumps(rec), flush=True)
        state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
        path = a.output/'model.pt'
        with path.open('xb') as f: torch.save(dict(config=model.config, state=state), f); f.flush(); os.fsync(f.fileno())
        back = torch.load(path, map_location='cpu', weights_only=True)
        need(all(torch.equal(back['state'][k], v) for k, v in state.items()) and back['config'] == model.config, 'TOKEN_CHECKPOINT_READBACK')
        dev = dev_loss(model, Path(a.tokens), Path(a.checkable), device)
        report = dict(schema=SCHEMA, stage='train', arm=a.arm, complete=True, smoke=bool(a.limit), tokens=a.tokens_pin, shape=shape, parameters=n,
                      epochs=EPOCHS, steps=total, context=CONTEXT, batch=BATCH, peak_lr=peak, train_tokens_seen=total*BATCH*CONTEXT,
                      flops=6.*n*total*BATCH*CONTEXT, model=dict(path=str(path), sha256=file_sha(path)), log=log, final_loss=log[-1]['loss'],
                      development=dev, seconds=time.perf_counter()-began, code=code(), acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, development=dev)), flush=True)
    finally:
        release_lease()


def sentence_index(tokens_dir):
    uids = np.load(tokens_dir/'sentence-uids.npy'); offsets = np.load(tokens_dir/'sentence-offsets.npy'); toks = np.load(tokens_dir/'sentence-tokens.npy')
    def get(u):
        i = int(np.searchsorted(uids, u)); need(i < len(uids) and uids[i] == u, 'TOKEN_SENTENCE_MISSING')
        return toks[offsets[i]:offsets[i+1]].astype(np.int64).tolist()
    return get


@torch.no_grad()
def dev_loss(model, tokens_dir, checkable, device):
    from model.token_baseline import BOS, SEP, EOD
    cases = np.load(checkable/'cases.npz'); get = sentence_index(tokens_dir); ce = 0.; n = 0; used = 0
    for i in np.flatnonzero(cases['side'] == 1)[:DEV]:
        p = cases['prefix'][cases['prefix_offsets'][i]:cases['prefix_offsets'][i+1]]; r = cases['reference'][cases['reference_offsets'][i]:cases['reference_offsets'][i+1]]
        seq = [BOS]; start = None
        for j, u in enumerate(list(p)+list(r)):
            if j == len(p): start = len(seq)
            seq += get(int(u)); seq.append(EOD if j == len(p)+len(r)-1 else SEP)
        x = torch.tensor(seq, device=device)
        for lo in range(start, len(seq), CONTEXT//2):
            a0 = max(0, lo-CONTEXT//2); chunk = x[a0:min(len(seq), lo+CONTEXT//2)]
            with torch.autocast('cuda', dtype=torch.bfloat16): logits = model(chunk[None, :-1])[0].float()
            tgt = chunk[1:]; m = slice(lo-a0-1, len(tgt))
            ce += float(torch.nn.functional.cross_entropy(logits[m], tgt[m], reduction='sum')); n += len(tgt[m])
        used += 1
    return dict(cases=used, tokens=n, cross_entropy=ce/max(n, 1))


# ---------------------------------------------------------------- generation (GPU)
def stage_generate(a):
    from tokenizers import Tokenizer
    from audit.complete_answer_device_cohort import gpu_ready
    from lenscommon import take_lease, release_lease
    from model.legal_answer_public_pack import PublicPack
    from model.token_baseline import Generator, TokenLM, BOS, SEP, EOD
    began = time.perf_counter(); tk = pinned(Path(a.tokens), a.tokens_pin, 'TOKEN_TOKENS_PIN'); tr = pinned(Path(a.train), a.train_pin, 'TOKEN_TRAIN_PIN')
    need(tr['tokens'] == a.tokens_pin and file_sha(Path(tr['model']['path'])) == tr['model']['sha256'], 'TOKEN_MODEL_PIN')
    need(bool(a.limit) or not tr['smoke'], 'TOKEN_SMOKE_MODEL_IN_FULL_RUN')
    need(file_sha(Path(a.tokens)/'tokenizer.json') == tk['files']['tokenizer.json'], 'TOKEN_TOKENIZER_PIN')
    tok = Tokenizer.from_file(str(Path(a.tokens)/'tokenizer.json')); checkable = Path(a.checkable)
    ck = pinned(checkable, a.checkable_pin, 'TOKEN_CHECKABLE_PIN'); need(tk['checkable'] == a.checkable_pin, 'TOKEN_CHECKABLE_BINDING')
    cases = np.load(checkable/'cases.npz'); need(file_sha(checkable/'cases.npz') == ck['files']['cases.npz'], 'TOKEN_CASES_PIN')
    need(file_sha(COHORT[0]/'report.json') == COHORT[1], 'TOKEN_COHORT_PIN'); cohort = json.loads((COHORT[0]/'report.json').read_bytes())
    pack = PublicPack(cohort['pack']['path'], cohort['pack']['pin']); seeds = {c['ordinal']: c['seed'] for c in pack.cases}; pack.close()
    get = sentence_index(Path(a.tokens)); order = list(range(len(cases['ordinal'])))
    if a.limit: order = order[:a.limit]

    def prefix(i):
        seq = [BOS]
        for u in cases['prefix'][cases['prefix_offsets'][i]:cases['prefix_offsets'][i+1]]: seq += get(int(u)); seq.append(SEP)
        return seq
    work = [(int(cases['ordinal'][i]), int(seeds[int(cases['ordinal'][i])]), prefix(i)) for i in order]
    gpu_ready(a.output); take_lease('30', f'token-baseline-generate-{tr["arm"]}')
    try:
        device = 'cuda:0'; saved = torch.load(tr['model']['path'], map_location='cpu', weights_only=True)
        model = TokenLM(**saved['config']); model.load_state_dict(saved['state']); model.to(device).eval()
        rows = a.rows

        def generate(items):
            got = {}
            def emit(key, toks, logps, ended): got[key] = (list(toks), list(logps), ended)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                Generator(model, rows, CONTEXT, CAP, device).run(items, emit)
            return got
        t = time.perf_counter(); out = generate(work); gen_s = time.perf_counter()-t
        again = generate(work[:REPEAT])
        need(all(again[k] == out[k] for k in again), 'TOKEN_GENERATION_NOT_REPRODUCED')
        recs = dict(ordinal=[], index=[], text=[], logprob=[], tokens=[], terminal=[]); cut = 0; ended = 0; sampled = 0
        for key in sorted(out):
            toks, logps, end = out[key]; ended += end; sampled += len(toks); cur, lp = [], 0.; j = 0
            for x, l in zip(toks, logps):
                lp += l
                if x in (SEP, EOD):
                    for k, v in dict(ordinal=key, index=j, text=tok.decode(cur, skip_special_tokens=False), logprob=lp, tokens=len(cur),
                                     terminal='EOD' if x == EOD else 'SEP').items(): recs[k].append(v)
                    j += 1; cur, lp = [], 0.
                else: cur.append(x)
            cut += bool(cur)
        table = pa.table(recs); pq.write_table(table, a.output/'sentences.parquet', compression='zstd')
        report = dict(schema=SCHEMA, stage='generate', arm=tr['arm'], complete=True, smoke=bool(a.limit), tokens=a.tokens_pin, train=a.train_pin,
                      checkable=a.checkable_pin, cohort=COHORT[1], cases=len(out), sentences=len(recs['text']), sampled_tokens=sampled,
                      ended_with_eod=ended, cut_by_cap=len(out)-ended, incomplete_sentences_dropped=cut, cap=CAP, window=CONTEXT, rows=rows,
                      repeat_identical=len(again), sentences_file=file_sha(a.output/'sentences.parquet'),
                      seconds=dict(generate=gen_s, total=time.perf_counter()-began), code=code(), acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report)
        print(json.dumps(dict(complete=True, report=pin, cases=len(out), sentences=len(recs['text']), seconds=round(gen_s))), flush=True)
    finally:
        release_lease()


def main():
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true')
    p.add_argument('--stage', choices=('tokenizer', 'train', 'generate'), required=True); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--checkable', type=Path); p.add_argument('--checkable-pin'); p.add_argument('--tokens'); p.add_argument('--tokens-pin')
    p.add_argument('--arm', choices=('small', 'matched')); p.add_argument('--train'); p.add_argument('--train-pin')
    p.add_argument('--rows', type=int, default=256); p.add_argument('--limit', type=int, default=0, help='smoke only: first N cases (generate) or steps (train)')
    a = p.parse_args(); need(not a.output.exists(), 'TOKEN_OUTPUT_EXISTS'); a.output.mkdir(parents=True)
    if a.stage == 'tokenizer': need(not torch.cuda.is_initialized(), 'TOKEN_TOKENIZER_CUDA'); stage_tokenizer(a)
    elif a.stage == 'train': stage_train(a)
    else: stage_generate(a)


if __name__ == '__main__':
    main()
