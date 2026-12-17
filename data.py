"""Data generator, canonicalizer, independent reference converter, and tokenizers."""
import random, re

PREC = {'+': 1, '-': 1, '*': 2, '/': 2}
NEG, ATOM = 3, 4

def canon(s):
    """Canonical form of one numeric literal."""
    i, _, f = s.partition('.')
    i, f = i.lstrip('0') or '0', f.rstrip('0')
    return f'{i}.{f}' if f else i

def rand_number(r, int_len=(1, 3), frac_len=(1, 2)):
    def digits(n): return ''.join(r.choice('0123456789') for _ in range(n))
    kind = r.choices(['int', 'dec', 'lead_dot', 'trail_dot', 'zero'], [35, 35, 10, 10, 10])[0]
    pad = '0' * r.choice([0, 0, 0, 1, 2])
    i = pad + digits(r.randint(*int_len))
    f = digits(r.randint(*frac_len)) + '0' * r.choice([0, 0, 0, 1, 2])
    if kind == 'int': return i
    if kind == 'dec': return f'{i}.{f}'
    if kind == 'lead_dot': return '.' + f
    if kind == 'trail_dot': return i + '.'
    return r.choice(['0', '00', '0.', '.0', '0.0', '00.00'])

# AST: ('num', literal) | ('neg', child) | (op, left, right)
def gen_tree(r, n_ops, cfg):
    if n_ops == 0:
        node = ('num', rand_number(r, cfg['int_len'], cfg['frac_len']))
    else:
        left = r.randint(0, n_ops - 1)
        node = (r.choice('+-*/'), gen_tree(r, left, cfg), gen_tree(r, n_ops - 1 - left, cfg))
    if r.random() < cfg['p_neg']:
        # A node is wrapped only once, so neg(neg(x)) arises only when k >= 2.
        k = r.choices(cfg['stack'], cfg['stack_w'])[0]
        for _ in range(k):
            node = ('neg', node)
    return node

def render(node, r, cfg):
    """Return (infix string, precedence of the outermost construct)."""
    ws = lambda: ' ' if r.random() < cfg['p_space'] else ''
    if node[0] == 'num':
        s, p = node[1], ATOM
    elif node[0] == 'neg':
        c, cp = render(node[1], r, cfg)
        if cp < NEG: c = f'({ws()}{c}{ws()})'
        s, p = '-' + ws() + c, NEG
    else:
        op, p = node[0], PREC[node[0]]
        a, ap = render(node[1], r, cfg)
        b, bp = render(node[2], r, cfg)
        if ap < p: a = f'({ws()}{a}{ws()})'
        if bp <= p: b = f'({ws()}{b}{ws()})'   # left associativity
        s = a + ws() + op + ws() + b
    if r.random() < cfg['p_paren']:            # redundant parentheses
        for _ in range(r.randint(*cfg['paren_layers'])):
            s = f'({ws()}{s}{ws()})'
        p = ATOM
    return s, p

def postfix(node):
    if node[0] == 'num': return [canon(node[1])]
    if node[0] == 'neg': return ['0'] + postfix(node[1]) + ['-']
    return postfix(node[1]) + postfix(node[2]) + [node[0]]

BASE = dict(ops=(1, 4), int_len=(1, 3), frac_len=(1, 2), p_neg=0.2, stack=[1, 2, 3],
            stack_w=[7, 2, 1], p_paren=0.1, paren_layers=(1, 1), p_space=0.3)
CONFIGS = {
    'id':       {},
    'nostack':  dict(stack=[1], stack_w=[1]),
    'stack2':   dict(stack=[2], stack_w=[1], p_neg=0.35),
    'stack3':   dict(stack=[3], stack_w=[1], p_neg=0.35),
    'stack5':   dict(stack=[5], stack_w=[1], p_neg=0.35),
    'long_num': dict(int_len=(6, 9), frac_len=(4, 6)),
    'more_ops': dict(ops=(6, 8)),
    'deep_par': dict(p_paren=0.35, paren_layers=(3, 6)),
}

def sample(r, name):
    cfg = {**BASE, **CONFIGS[name]}
    while True:
        t = gen_tree(r, r.randint(*cfg['ops']), cfg)
        x, _ = render(t, r, cfg)
        if name.startswith('stack') and not has_neg(t):
            continue
        return x, ' '.join(postfix(t))

def has_neg(t):
    return t[0] == 'neg' or (t[0] != 'num' and any(has_neg(c) for c in t[1:]))

def make_set(name, n, seed, ban_x=frozenset(), ban_y=frozenset()):
    """n unique examples. ban_x/ban_y remove anything that appears in evaluation data."""
    r, seen, out = random.Random(seed), set(), []
    while len(out) < n:
        x, y = sample(r, name)
        k = x.replace(' ', '')
        if k in seen or k in ban_x or y in ban_y: continue
        seen.add(k); out.append((x, y))
    return out

# ---- independent reference converter (shares no code with the generator) ----
LEX = re.compile(r'\d+(?:\.\d*)?|\.\d+|[-+*/()]')

def reference(src):
    toks, pos, out = LEX.findall(src), [0], []
    peek = lambda: toks[pos[0]] if pos[0] < len(toks) else None
    def take():
        pos[0] += 1; return toks[pos[0] - 1]
    def expr():
        term()
        while peek() in ('+', '-'):
            op = take(); term(); out.append(op)
    def term():
        factor()
        while peek() in ('*', '/'):
            op = take(); factor(); out.append(op)
    def factor():
        t = take()
        if t == '-':
            out.append('0'); factor(); out.append('-')
        elif t == '(':
            expr(); take()
        else:
            out.append(canon(t))
    expr()
    assert pos[0] == len(toks), src
    return ' '.join(out)

# ---- transformer tokenizers ----
PAD, BOS, SEP, EOS = 0, 1, 2, 3

class Tokenizer:
    """k=1 is character level; k=2 or 3 groups digit runs into chunks of up to k."""
    def __init__(self, k):
        chunks = [f'{i:0{n}d}' for n in range(1, k + 1) for i in range(10 ** n)]
        self.itos = ['<pad>', '<bos>', '<sep>', '<eos>', ' ', '+', '-', '*', '/', '(', ')', '.'] + chunks
        self.stoi = {s: i for i, s in enumerate(self.itos)}
        self.re = re.compile(r'\d{1,%d}|.' % k)
    def encode(self, s): return [self.stoi[t] for t in self.re.findall(s)]
    def decode(self, ids): return ''.join(self.itos[i] for i in ids if i > EOS)
    def __len__(self): return len(self.itos)
