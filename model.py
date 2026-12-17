"""Small encoder-decoder and decoder-only transformers (pre-norm, GELU, FFN = 4d)."""
import math, torch, torch.nn as nn, torch.nn.functional as F

def sinusoid(n, d, device):
    p = torch.arange(n, device=device)[:, None]
    w = torch.exp(torch.arange(0, d, 2, device=device) * (-math.log(10000) / d))
    pe = torch.zeros(n, d, device=device)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(p * w), torch.cos(p * w)
    return pe

def rope(x):
    n, d = x.shape[-2], x.shape[-1]
    w = torch.exp(torch.arange(0, d, 2, device=x.device) * (-math.log(10000) / d))
    a = torch.arange(n, device=x.device)[:, None] * w
    c, s = a.cos(), a.sin()
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * c - x2 * s, x1 * s + x2 * c), -1).flatten(-2).type_as(x)

class Attention(nn.Module):
    def __init__(self, d, h, use_rope):
        super().__init__()
        assert d % h == 0
        self.h, self.use_rope = h, use_rope
        self.q, self.kv, self.o = nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)
    def forward(self, x, ctx, causal=False, mask=None):
        B, n, d = x.shape
        split = lambda t: t.view(B, t.shape[1], self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).chunk(2, -1)
        q, k, v = split(self.q(x)), split(k), split(v)
        if self.use_rope:
            q, k = rope(q), rope(k)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.o(y.transpose(1, 2).reshape(B, n, d))

class Block(nn.Module):
    def __init__(self, d, h, use_rope, cross=False):
        super().__init__()
        self.n1, self.self_att = nn.LayerNorm(d), Attention(d, h, use_rope)
        self.cross = Attention(d, h, False) if cross else None
        if cross: self.nc = nn.LayerNorm(d)
        self.n2 = nn.LayerNorm(d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
    def forward(self, x, causal, self_mask=None, mem=None, mem_mask=None):
        y = self.n1(x)
        x = x + self.self_att(y, y, causal=causal, mask=self_mask)
        if self.cross is not None:
            x = x + self.cross(self.nc(x), mem, mask=mem_mask)
        return x + self.ff(self.n2(x))

class Model(nn.Module):
    def __init__(self, vocab, arch, d, h, enc_layers, dec_layers, pos):
        super().__init__()
        self.arch, self.pos, r = arch, pos, pos == 'rope'
        self.emb = nn.Embedding(vocab, d)
        nn.init.normal_(self.emb.weight, std=d ** -0.5)
        if pos == 'learned':
            self.pe = nn.Embedding(1024, d)
            nn.init.normal_(self.pe.weight, std=0.02)
        self.enc = nn.ModuleList(Block(d, h, r) for _ in range(enc_layers))
        self.dec = nn.ModuleList(Block(d, h, r, cross=arch == 'encdec') for _ in range(dec_layers))
        self.enc_norm = nn.LayerNorm(d) if arch == 'encdec' else None
        self.norm, self.out = nn.LayerNorm(d), nn.Linear(d, vocab)
    def embed(self, ids):
        x = self.emb(ids) * math.sqrt(self.emb.embedding_dim)
        n = ids.shape[1]
        if self.pos == 'sin': x = x + sinusoid(n, x.shape[-1], ids.device)
        if self.pos == 'learned': x = x + self.pe.weight[:n]
        return x
    def encode(self, src):
        mask = (src != 0)[:, None, None, :]          # hide source padding
        x = self.embed(src)
        for b in self.enc: x = b(x, False, self_mask=mask)
        return self.enc_norm(x), mask
    def decode(self, tgt, mem=None, mem_mask=None):
        x = self.embed(tgt)                          # right padding + causal mask
        for b in self.dec: x = b(x, True, mem=mem, mem_mask=mem_mask)
        return self.out(self.norm(x))
