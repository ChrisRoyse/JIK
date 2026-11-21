"""The token LMs' next-citation answers for the #30 citation head-to-head (events: audit/citation_events.py).

Written 2026-11-11, before any system is scored on the task. The arms are the two from-scratch token
transformers already trained for #30 (audit/token_baseline.py: small, parameters matched; matched, compute
matched); nothing is retrained. At each scored event the model is given the true document up to the citing
sentence, as tokens ([BOS] s1 [SEP] ... s_{i-1} [SEP]; the last CONTEXT-CAP tokens when longer, the model's own
2,048-token window), and writes the next sentence K times: sample 0 greedily (argmax), samples 1..K-1 at
temperature 1 with counter-hash Gumbel noise keyed by (event, sample, step), each until [SEP]/[EOD] or CAP
tokens. Its answer is read from its own text with the cohort's citation pattern:
  vote          citations ranked by the number of samples that hold them (ties: the best mean token
                log-probability of a holding sample, then first appearance);
  greedy_first  the greedy sample's citations in text order, then the vote order.
Per answer: the model's own confidence features (share of samples holding the first citation; share of samples
holding any citation; best mean token log-probability of a sample holding the first citation), and whether the
first citation occurs in the event's context (a copy) or in no TRAIN sentence (with not-in-context: fabricated).
Gate: for the first GATE events the cached greedy continuation equals a full-forward greedy continuation.
"""
import argparse
import json
from pathlib import Path
import sys
import time

if '--cuda' not in sys.argv: sys.argv.append('--cuda')
sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parents[1]/'lens')]
import numpy as np
import torch
import torch.nn.functional as F
from text.constellation_corpus import file_sha, need

SCHEMA = 'citation-token-v1'
CONTEXT, CAP, K, TOP, SEED, GATE = 2048, 80, 8, 10, 20261111, 8
VARIANTS = ('vote', 'greedy_first')
CODE = ('audit/citation_token.py', 'audit/citation_events.py', 'audit/citation_scored.py', 'audit/token_baseline.py', 'model/token_baseline.py', 'audit/checkable_cohort.py')


def pinned(path, pin, tag):
    need(file_sha(Path(path)/'report.json') == pin, tag); return json.loads((Path(path)/'report.json').read_bytes())


def prefill(model, tokens):
    """A full causal forward that also returns each block's rotated keys and values: logits (B, T, V), [(k, v)]."""
    from model.token_baseline import rotary
    pos = torch.arange(tokens.shape[1], device=tokens.device)[None].expand_as(tokens); x = model.embed(tokens); caches = []
    for b in model.blocks:
        q, k, v = b.qkv(b.n1(x)).chunk(3, -1); q, k, v = map(b.split, (q, k, v)); q, k = rotary(q, pos[:, None]), rotary(k, pos[:, None])
        att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2)
        x = x+b.out(att); x = x+b.down(F.gelu(b.up(b.n2(x)))); caches.append((k, v))
    return model.norm(x) @ model.embed.weight.T, caches


@torch.no_grad()
def continue_batch(model, contexts, seeds, samples, device, dtype):
    """contexts: token lists. Returns per context, per sample: (tokens without terminator, sum log-probability incl. terminator, steps)."""
    from model.token_baseline import PAD, SEP, EOD, gumbel
    B = len(contexts); lens = torch.tensor([len(c) for c in contexts], device=device); T = int(lens.max()); W = T+CAP
    tokens = torch.full((B, T), PAD, dtype=torch.long, device=device)
    for i, c in enumerate(contexts): tokens[i, :len(c)] = torch.tensor(c, device=device)
    with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
        logits, pre = prefill(model, tokens)
    last = logits[torch.arange(B, device=device), lens-1].float().repeat_interleave(samples, 0); del logits
    caches = []
    for k, v in pre:
        kc = torch.zeros(B*samples, k.shape[1], W, k.shape[3], device=device, dtype=k.dtype); vc = torch.zeros_like(kc)
        kc[:, :, :T] = k.repeat_interleave(samples, 0); vc[:, :, :T] = v.repeat_interleave(samples, 0); caches.append((kc, vc))
    del pre
    R = B*samples; pos = lens.repeat_interleave(samples, 0).clone(); seed = torch.as_tensor(seeds, device=device).repeat_interleave(samples, 0)*samples+torch.arange(samples, device=device).repeat(B)
    greedy = (torch.arange(R, device=device) % samples) == 0; arange = torch.arange(W, device=device)
    out = [[] for _ in range(R)]; lp = torch.zeros(R, device=device, dtype=torch.float64); done = torch.zeros(R, dtype=torch.bool, device=device); steps = torch.zeros(R, dtype=torch.long, device=device)
    for step in range(CAP):
        logp = torch.log_softmax(last, -1); noise = gumbel(seed, torch.full((R,), step, device=device, dtype=torch.long), last.shape[1], device)
        pick = torch.where(greedy, last.argmax(-1), (last.double()+noise).argmax(-1))
        lp += torch.where(done, 0., logp.gather(1, pick[:, None])[:, 0].double()); steps += (~done).long()
        end = (pick == SEP) | (pick == EOD); cpu = pick.tolist(); live = (~done).tolist(); ended = end.tolist()
        for i in range(R):
            if live[i] and not ended[i]: out[i].append(cpu[i])
        done = done | end
        if bool(done.all()) or step == CAP-1: break
        with torch.autocast('cuda', dtype=dtype, enabled=dtype != torch.float32):
            last = model.step(pick, pos, caches, pos, arange[None] <= pos[:, None])
        pos = pos+1
    lp, steps, done = lp.tolist(), steps.tolist(), done.tolist()
    return [[(out[i*samples+k], lp[i*samples+k], steps[i*samples+k], done[i*samples+k]) for k in range(samples)] for i in range(B)]


@torch.no_grad()
def full_greedy(model, context, n, device):
    from model.token_baseline import SEP, EOD
    seq = list(context); out = []
    for _ in range(n):
        tok = int(model(torch.tensor(seq, device=device)[None])[0, -1].float().argmax())
        if tok in (SEP, EOD): break
        out.append(tok); seq.append(tok)
    return out


def main():
    from tokenizers import Tokenizer
    from audit.checkable_cohort import Texts, citations
    from audit.citation_events import REUSE
    from audit.citation_scored import scored
    from audit.complete_answer_device_cohort import gpu_ready
    from audit.token_baseline import sentence_index
    from claims.process_conditions import write_committed
    from lenscommon import take_lease, release_lease
    from model.token_baseline import TokenLM, BOS, SEP
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--cuda', action='store_true'); p.add_argument('--output', type=Path, required=True)
    p.add_argument('--events', type=Path, required=True); p.add_argument('--events-pin', required=True); p.add_argument('--checkable', type=Path, required=True)
    p.add_argument('--tokens', type=Path, required=True); p.add_argument('--tokens-pin', required=True)
    p.add_argument('--train', type=Path, required=True); p.add_argument('--train-pin', required=True)
    p.add_argument('--batch', type=int, default=24); p.add_argument('--limit', type=int, default=0, help='smoke only: the first N scored events')
    p.add_argument('--fresh', action='store_true', help='answer the development new events outside the seeded sample (confirmation)')
    a = p.parse_args(); need(not a.output.exists(), 'CITE_TOKEN_OUTPUT_EXISTS'); a.output.mkdir(parents=True); began = time.perf_counter()
    ev = pinned(a.events, a.events_pin, 'CITE_TOKEN_EVENTS_PIN'); tk = pinned(a.tokens, a.tokens_pin, 'CITE_TOKEN_TOKENS_PIN'); tr = pinned(a.train, a.train_pin, 'CITE_TOKEN_TRAIN_PIN')
    need(tr['tokens'] == a.tokens_pin and not tr['smoke'] and file_sha(Path(tr['model']['path'])) == tr['model']['sha256'], 'CITE_TOKEN_MODEL_PIN')
    need(tk['checkable'] == ev['checkable'] and file_sha(a.checkable/'report.json') == ev['checkable'], 'CITE_TOKEN_CHECKABLE')
    for n in ('events.npz', 'vocabulary.txt'): need(file_sha(a.events/n) == ev['files'][n], 'CITE_TOKEN_EVENTS_FILE')
    need(file_sha(a.tokens/'tokenizer.json') == tk['files']['tokenizer.json'], 'CITE_TOKEN_TOKENIZER_PIN'); tok = Tokenizer.from_file(str(a.tokens/'tokenizer.json'))
    z = np.load(a.events/'events.npz'); cases = np.load(a.checkable/'cases.npz'); get = sentence_index(a.tokens)
    lines = [c for c in (a.events/'vocabulary.txt').read_text(encoding='utf-8').split('\n') if c]; vocab = {c: i for i, c in enumerate(lines)}; V = ev['data']['train_universe']
    events = scored(z, a.fresh)
    if a.limit: events = events[:a.limit]
    po, ro = cases['prefix_offsets'], cases['reference_offsets']; texts = Texts(REUSE)

    def sentences(e):
        c = int(z['case'][e]); return np.concatenate([cases['prefix'][po[c]:po[c+1]], cases['reference'][ro[c]:ro[c]+int(z['index'][e])]])
    t = time.perf_counter(); contexts, seen = [], []
    by_case = {}
    for e in events: by_case.setdefault(int(z['case'][e]), []).append(int(e))
    for c, es in by_case.items():
        uids = sentences(max(es, key=lambda e: z['index'][e])); toks = [get(int(u)) for u in uids]; cites = [set(citations(x)) for x in texts.take(uids)]
        base = int(po[c+1]-po[c])
        for e in es:
            n = base+int(z['index'][e]); seq = [BOS]
            for s in toks[:n]: seq += s; seq.append(SEP)
            contexts.append((e, seq[-(CONTEXT-CAP):])); seen.append((e, set().union(*cites[:n]) if n else set()))
    contexts = dict(contexts); seen = dict(seen); prep_seconds = time.perf_counter()-t
    order = sorted(events.tolist(), key=lambda e: len(contexts[e]))
    gpu_ready(a.output); take_lease('30', f'citation-token-{tr["arm"]}')
    try:
        device = 'cuda:0'; saved = torch.load(tr['model']['path'], map_location='cpu', weights_only=True)
        model = TokenLM(**saved['config']); model.load_state_dict(saved['state']); model.to(device).eval()
        gate = []
        for e in order[len(order)//2:len(order)//2+GATE]:
            cached = continue_batch(model, [contexts[e]], [SEED+e], 1, device, torch.float32)[0][0][0]
            gate.append(cached[:16] == full_greedy(model, contexts[e], 16, device))
        need(all(gate), 'CITE_TOKEN_CACHE_NOT_FULL_FORWARD')
        E = len(order); row = {e: i for i, e in enumerate(events.tolist())}; extra = {}
        top = np.full((len(VARIANTS), E, TOP), -1, dtype=np.int32); feats = np.zeros((len(VARIANTS), E, 3), dtype=np.float32)
        copied = np.zeros((len(VARIANTS), E), dtype=bool); stats = dict(samples=0, samples_with_citation=0, cut_by_cap=0, sampled_tokens=0); t = time.perf_counter()
        for g in range(0, E, a.batch):
            es = order[g:g+a.batch]; got = continue_batch(model, [contexts[e] for e in es], [SEED+e for e in es], K, device, torch.bfloat16)
            for e, samples in zip(es, got):
                held, first_seen, greedy_cites = {}, {}, []
                for k, (toks, lp, steps, ended) in enumerate(samples):
                    text = tok.decode(toks, skip_special_tokens=False); cs = list(dict.fromkeys(citations(text))); stats['samples'] += 1
                    stats['samples_with_citation'] += bool(cs); stats['cut_by_cap'] += not ended; stats['sampled_tokens'] += steps
                    if k == 0: greedy_cites = cs
                    for c in cs:
                        held.setdefault(c, []).append(lp/max(steps, 1)); first_seen.setdefault(c, len(first_seen))
                any_share = sum(1 for s in samples if citations(tok.decode(s[0], skip_special_tokens=False)))/K
                vote = sorted(held, key=lambda c: (-len(held[c]), -max(held[c]), first_seen[c]))
                for v, ranked in enumerate((vote, list(dict.fromkeys(greedy_cites+vote)))):
                    i = row[e]
                    for j, c in enumerate(ranked[:TOP]):
                        if c not in vocab: extra.setdefault(c, len(vocab)+len(extra))
                        top[v, i, j] = vocab.get(c, extra.get(c))
                    if ranked:
                        c = ranked[0]; feats[v, i] = (len(held[c])/K, any_share, max(held[c])); copied[v, i] = c in seen[e]
            if (g//a.batch+1) % 100 == 0: print(json.dumps(dict(done=min(g+a.batch, E), of=E, seconds=round(time.perf_counter()-t))), flush=True)
        gen_seconds = time.perf_counter()-t
        (a.output/'extra-vocabulary.txt').write_text(''.join(c+'\n' for c in sorted(extra, key=extra.get)), encoding='utf-8', newline='\n')
        with (a.output/'answers.npz').open('xb') as f:
            np.savez(f, event=events, top=top, features=feats, copied=copied, variants=np.array(VARIANTS), feature_names=np.array(['hold_share', 'any_share', 'best_mean_logp']))
        report = dict(schema=SCHEMA, arm=tr['arm'], complete=True, smoke=bool(a.limit), fresh=bool(a.fresh), events=a.events_pin, tokens=a.tokens_pin, train=a.train_pin, parameters=tr['parameters'],
                      samples_per_event=K, cap=CAP, context=CONTEXT-CAP, seed=SEED, events_done=E, train_universe=V, strings_outside_vocabulary=len(extra), stats=stats,
                      gate=dict(events=len(gate), cached_equals_full_forward=True), variants=list(VARIANTS),
                      files={n: file_sha(a.output/n) for n in ('answers.npz', 'extra-vocabulary.txt')},
                      seconds=dict(prepare=prep_seconds, generate=gen_seconds, total=time.perf_counter()-began),
                      code={n: file_sha(Path(__file__).resolve().parents[1]/n) for n in CODE}, acceptance='author-checked')
        pin = write_committed(a.output/'report.json', report); print(json.dumps(dict(complete=True, report=pin, stats=stats, seconds=round(gen_seconds))), flush=True)
    finally:
        release_lease()


if __name__ == '__main__':
    main()
