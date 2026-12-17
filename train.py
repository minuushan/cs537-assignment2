"""Train and evaluate every run.  python train.py            (all runs, resumable)
   python train.py --only base_encdec_100k      python train.py --smoke"""
import argparse, json, math, os, random, re, time
import torch, torch.nn.functional as F
from data import *
from model import Model

DEFAULT = dict(arch='encdec', d=128, h=4, enc=3, dec=3, pos='sin', chunk=1,
               n_train=100_000, train_cfg='id', seed=0, steps=8000, batch=128, lr=1e-3)
DECONLY = dict(arch='decoder', enc=0, dec=7)     # same d^2 parameter budget as 3+3

def runs():
    R = {}
    def add(name, **kw): R[name] = {**DEFAULT, **kw}
    add('base_encdec_100k')
    add('base_decoder_100k', **DECONLY)
    for n, tag in [(3000, '3k'), (10000, '10k'), (30000, '30k')]:     # data sparsity x architecture
        add(f'data_encdec_{tag}', n_train=n)
        add(f'data_decoder_{tag}', n_train=n, **DECONLY)
    add('hold_encdec_nostack', train_cfg='nostack')                   # held-out stacked unary
    add('hold_decoder_nostack', train_cfg='nostack', **DECONLY)
    add('tok_chunk2', chunk=2)
    add('tok_chunk3', chunk=3)
    add('pos_learned', pos='learned')
    add('pos_rope', pos='rope')
    add('shape_wide_1x1_d224', enc=1, dec=1, d=224)                   # matched parameters
    add('shape_deep_6x6_d92', enc=6, dec=6, d=92)
    add('heads_1', h=1)
    add('heads_8', h=8)
    for s in (1, 2):                                                  # seed noise
        add(f'data_encdec_10k_s{s}', n_train=10000, seed=s)
        add(f'data_decoder_10k_s{s}', n_train=10000, seed=s, **DECONLY)
    return R

EVAL_SEED, VAL_SEED, TRAIN_SEED = 12345, 999, 0
SPLITS = list(CONFIGS)

def eval_sets(n):
    sets = {s: make_set(s, n, EVAL_SEED + i) for i, s in enumerate(SPLITS)}
    sets['val'] = make_set('id', n, VAL_SEED)     # progress monitoring only
    return sets

def pad(seqs, device):
    n = max(map(len, seqs))
    return torch.tensor([s + [PAD] * (n - len(s)) for s in seqs], device=device)

def batch_loss(model, tok_pairs, device):
    if model.arch == 'encdec':
        src = pad([x for x, _ in tok_pairs], device)
        tgt = pad([[BOS] + y + [EOS] for _, y in tok_pairs], device)
        logits = model.decode(tgt[:, :-1], *model.encode(src))
        labels = tgt[:, 1:]
    else:
        seq = pad([[BOS] + x + [SEP] + y + [EOS] for x, y in tok_pairs], device)
        logits = model.decode(seq[:, :-1])
        labels = seq[:, 1:].clone()
        for i, (x, _) in enumerate(tok_pairs):
            labels[i, :len(x) + 1] = PAD          # score only the output, as in encdec
    return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD)

@torch.no_grad()
def greedy(model, tok, xs, max_new, device, bs=250):
    model.eval(); out = []
    for i in range(0, len(xs), bs):
        chunk = [tok.encode(x) for x in xs[i:i + bs]]
        B = len(chunk)
        done = torch.zeros(B, dtype=torch.bool, device=device)
        gen = [[] for _ in range(B)]
        if model.arch == 'encdec':
            mem = model.encode(pad(chunk, device))
            seq = torch.full((B, 1), BOS, device=device)
            for _ in range(max_new):
                nxt = model.decode(seq, *mem)[:, -1].argmax(-1)
                nxt = torch.where(done, PAD, nxt)
                seq = torch.cat([seq, nxt[:, None]], 1)
                done |= nxt == EOS
                if done.all(): break
            gen = seq[:, 1:].tolist()
        else:
            prompts = [[BOS] + x + [SEP] for x in chunk]
            lens = torch.tensor([len(p) for p in prompts], device=device)
            seq = F.pad(pad(prompts, device), (0, max_new))
            rows = torch.arange(B, device=device)
            for step in range(max_new):
                L = int(lens.max()) + step
                nxt = model.decode(seq[:, :L])[rows, lens + step - 1].argmax(-1)
                nxt = torch.where(done, PAD, nxt)
                seq[rows, lens + step] = nxt
                done |= nxt == EOS
                if done.all(): break
            gen = [seq[j, int(lens[j]):].tolist() for j in range(B)]
        for g in gen:
            out.append(tok.decode(g[:g.index(EOS)] if EOS in g else g))
    model.train()
    return out

NUM = re.compile(r'\d+(?:\.\d+)?')

def score(preds, data):
    n = len(data)
    exact = sum(p == y for p, (_, y) in zip(preds, data)) / n
    struct = sum(NUM.sub('N', p) == NUM.sub('N', y) for p, (_, y) in zip(preds, data)) / n
    errors = [dict(input=x, gold=y, pred=p) for p, (x, y) in zip(preds, data) if p != y][:20]
    return dict(exact=exact, structure=struct, errors=errors)

def run(name, c, sets, outdir, device):
    path = f'{outdir}/{name}.json'
    if os.path.exists(path):
        print('skip', name); return
    torch.manual_seed(c['seed']); rng = random.Random(c['seed'])
    tok = Tokenizer(c['chunk'])
    held = [ex for s in sets.values() for ex in s]
    ban_x = {x.replace(' ', '') for x, _ in held}
    ban_y = {y for _, y in held}
    train = make_set(c['train_cfg'], c['n_train'], TRAIN_SEED, ban_x, ban_y)
    assert not ban_x & {x.replace(' ', '') for x, _ in train}
    enc = [(tok.encode(x), tok.encode(y)) for x, y in train]
    model = Model(len(tok), c['arch'], c['d'], c['h'], c['enc'], c['dec'], c['pos']).to(device)
    params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=c['lr'], betas=(0.9, 0.98), weight_decay=0.01)
    warm = max(1, c['steps'] // 20)
    lr_at = lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, c['steps'] - warm)))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    hist, t0 = [], time.time()
    max_len = lambda data: max(len(tok.encode(y)) for _, y in data) + 5
    for step in range(1, c['steps'] + 1):
        loss = batch_loss(model, rng.choices(enc, k=c['batch']), device)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if step % max(1, c['steps'] // 8) == 0:
            v = score(greedy(model, tok, [x for x, _ in sets['val']], max_len(sets['val']), device), sets['val'])
            hist.append(dict(step=step, loss=loss.item(), val_exact=v['exact'], sec=time.time() - t0))
            print(f"{name} step {step} loss {loss.item():.3f} val {v['exact']:.3f} {time.time() - t0:.0f}s", flush=True)
    res = {s: score(greedy(model, tok, [x for x, _ in sets[s]], max_len(sets[s]), device), sets[s]) for s in SPLITS}
    with open(path, 'w') as f:
        json.dump(dict(name=name, config=c, params=params, train_seconds=time.time() - t0,
                       history=hist, results=res), f, indent=1)
    print(name, 'params', params, {s: round(r['exact'], 3) for s, r in res.items()}, flush=True)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--only', nargs='*'); ap.add_argument('--smoke', action='store_true')
    ap.add_argument('--out', default='results')
    a = ap.parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    R = runs()
    outdir = 'smoke_results' if a.smoke else a.out
    os.makedirs(outdir, exist_ok=True)
    sets = eval_sets(8 if a.smoke else 500)
    for name in (a.only or R):
        c = dict(R[name])
        if a.smoke: c.update(steps=8, batch=8, n_train=64)
        run(name, c, sets, outdir, device)
    print('done on', device)
