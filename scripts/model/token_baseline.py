"""A from-scratch token transformer: the #30 baseline (never a sense, judge or MNLM component).

Decoder-only, pre-norm RMSNorm, rotary positions, GELU MLP (4x), no biases, tied input/output
embedding. Training reads packed token windows; generation is per-row continuous batching over a
ring-buffer KV cache of WINDOW tokens (rotary keys make dropping the oldest entries a sliding window).
Sampling is temperature-1 Gumbel-max with noise from a counter hash of (case seed, step, vocabulary
index), so a case's tokens depend only on its seed and its own logits, never on its batch neighbours.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SPECIAL = ('[PAD]', '[BOS]', '[SEP]', '[EOD]')
PAD, BOS, SEP, EOD = range(4)


def rotary(x, pos, base=10000.):
    """x [..., T, D] rotated at absolute positions pos [..., T] (broadcast over heads)."""
    d = x.shape[-1]; inv = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32)/d)
    ang = pos.to(torch.float32)[..., None]*inv; cos, sin = ang.cos(), ang.sin()
    x1, x2 = x[..., 0::2].float(), x[..., 1::2].float()
    out = torch.stack((x1*cos-x2*sin, x1*sin+x2*cos), -1).flatten(-2)
    return out.to(x.dtype)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__(); self.heads = heads
        self.n1, self.n2 = nn.RMSNorm(width), nn.RMSNorm(width)
        self.qkv = nn.Linear(width, 3*width, bias=False); self.out = nn.Linear(width, width, bias=False)
        self.up = nn.Linear(width, 4*width, bias=False); self.down = nn.Linear(4*width, width, bias=False)

    def split(self, x):
        B, T, C = x.shape; return x.view(B, T, self.heads, C//self.heads).transpose(1, 2)

    def forward(self, x, pos):
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1); q, k, v = map(self.split, (q, k, v))
        q, k = rotary(q, pos[:, None]), rotary(k, pos[:, None])
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).flatten(2)
        x = x+self.out(a); return x+self.down(F.gelu(self.up(self.n2(x))))

    def step(self, x, pos, kc, vc, slot, valid):
        """One token per row. x [B,1,C]; pos [B]; caches [B,H,W,D]; slot [B]; valid [B,W] after this write."""
        q, k, v = self.qkv(self.n1(x)).chunk(3, -1); q, k, v = map(self.split, (q, k, v))
        q, k = rotary(q, pos[:, None, None]), rotary(k, pos[:, None, None])
        rows = torch.arange(len(slot), device=slot.device)
        kc[rows, :, slot] = k[:, :, 0].to(kc.dtype); vc[rows, :, slot] = v[:, :, 0].to(vc.dtype)
        a = F.scaled_dot_product_attention(q, kc, vc, attn_mask=valid[:, None, None, :]).transpose(1, 2).flatten(2)
        x = x+self.out(a); return x+self.down(F.gelu(self.up(self.n2(x))))


class TokenLM(nn.Module):
    def __init__(self, vocab, width, layers, heads):
        super().__init__(); self.config = dict(vocab=vocab, width=width, layers=layers, heads=heads)
        self.embed = nn.Embedding(vocab, width); self.blocks = nn.ModuleList(Block(width, heads) for _ in range(layers))
        self.norm = nn.RMSNorm(width); self.apply(self._init)
        for b in self.blocks:
            for w in (b.out.weight, b.down.weight): nn.init.normal_(w, std=0.02/math.sqrt(2*layers))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)): nn.init.normal_(m.weight, std=0.02)

    def forward(self, tokens):
        pos = torch.arange(tokens.shape[1], device=tokens.device)[None].expand_as(tokens); x = self.embed(tokens)
        for b in self.blocks: x = b(x, pos)
        return self.norm(x) @ self.embed.weight.T

    def step(self, token, pos, caches, slot, valid):
        x = self.embed(token)[:, None]
        for b, (kc, vc) in zip(self.blocks, caches): x = b.step(x, pos, kc, vc, slot, valid)
        return (self.norm(x) @ self.embed.weight.T)[:, 0].float()


def parameters(model):
    return sum(p.numel() for p in model.parameters())


MASK = (1 << 63)-1


def mix(x):
    """splitmix64 finaliser on int64 tensors (wrapping arithmetic), returned as non-negative int64."""
    x = x+(-7046029254386353131)
    x = (x ^ ((x >> 30) & ((1 << 34)-1)))*(-4658895280553007687)
    x = (x ^ ((x >> 27) & ((1 << 37)-1)))*(-7723592293110705685)
    return (x ^ ((x >> 31) & ((1 << 33)-1))) & MASK


def gumbel(seed, step, vocab, device):
    """Gumbel noise [B, vocab] from (seed[B], step[B]) only."""
    key = mix(mix(seed*1000003+step)[:, None]+torch.arange(vocab, device=device)[None])
    u = ((key >> 11).to(torch.float64)+0.5)/float(1 << 52)
    return -torch.log(-torch.log(u))


class Generator:
    """Continuous batching. Each row consumes one token per step: forced prefix tokens, then samples."""
    def __init__(self, model, rows, window, cap, device, dtype=torch.bfloat16):
        c = model.config; self.model, self.rows, self.window, self.cap, self.device = model, rows, window, cap, device
        h = c['heads']; d = c['width']//h; self.vocab = c['vocab']
        self.caches = [(torch.zeros(rows, h, window, d, device=device, dtype=dtype), torch.zeros(rows, h, window, d, device=device, dtype=dtype))
                       for _ in range(c['layers'])]
        self.arange = torch.arange(window, device=device)

    @torch.no_grad()
    def run(self, cases, emit):
        """cases: iterable of (key, seed, prefix token list). emit(key, sampled tokens, per-token logprobs, ended)."""
        it = iter(cases); R = self.rows; dev = self.device
        active = [None]*R; forced = [None]*R; out_t = [None]*R; out_l = [None]*R
        token = torch.full((R,), PAD, device=dev, dtype=torch.long); pos = torch.zeros(R, device=dev, dtype=torch.long)
        seed = torch.zeros(R, device=dev, dtype=torch.long); length = torch.zeros(R, device=dev, dtype=torch.long)

        def load(i):
            try: key, s, prefix = next(it)
            except StopIteration: active[i] = None; return False
            active[i] = key; forced[i] = list(prefix[1:]); out_t[i] = []; out_l[i] = []
            token[i] = prefix[0]; pos[i] = 0; length[i] = 0; seed[i] = s; return True

        live = sum(load(i) for i in range(R))
        while live:
            length += 1; slot = pos % self.window
            valid = self.arange[None] < length.clamp(max=self.window)[:, None]
            logits = self.model.step(token, pos, self.caches, slot, valid)
            logp = torch.log_softmax(logits, -1)
            sample = (logits.double()+gumbel(seed, length-1, self.vocab, dev)).argmax(-1)
            nxt = token.clone(); picked = logp.gather(1, sample[:, None])[:, 0]
            s_cpu, l_cpu = sample.tolist(), picked.tolist(); refill = []
            for i in range(R):
                if active[i] is None: continue
                if forced[i]: nxt[i] = forced[i].pop(0); continue
                out_t[i].append(s_cpu[i]); out_l[i].append(l_cpu[i]); nxt[i] = s_cpu[i]
                if s_cpu[i] == EOD or len(out_t[i]) >= self.cap:
                    emit(active[i], out_t[i], out_l[i], s_cpu[i] == EOD); refill.append(i)
            token = nxt; pos += 1
            for i in refill:
                if not load(i): live -= 1
        return
