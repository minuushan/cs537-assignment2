"""Run: python test_data.py"""
from data import *

assert [canon(s) for s in '12 0.5 12.75 0012 .1200 .5 5. 0. .0 00'.split()] == \
       '12 0.5 12.75 12 0.12 0.5 5 0 0 0'.split()
for x, y in [('2 + 3', '2 3 +'), ('12.75 * (3 + (8 - 2))', '12.75 3 8 2 - + *'),
             ('10 - 3 - 2', '10 3 - 2 -'), ('-1234', '0 1234 -'), ('--3', '0 0 3 - -'),
             ('2---3', '2 0 0 3 - - -'), ('-2*3', '0 2 - 3 *'), ('-(2+3)', '0 2 3 + -')]:
    assert reference(x) == y, (x, reference(x), y)

N = 20000
for name in CONFIGS:
    for x, y in make_set(name, N, seed=7):
        assert reference(x) == y, (name, x, y, reference(x))
    print(f'{name}: {N} generated examples agree with the reference converter')
for k in (1, 2, 3):
    t = Tokenizer(k)
    for x, y in make_set('id', 5000, seed=8):
        assert t.decode(t.encode(x)) == x and t.decode(t.encode(y)) == y
print('tokenizers round-trip; all tests passed')
