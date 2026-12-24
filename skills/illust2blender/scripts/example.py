import sys, i2bkit as k
OUT = sys.argv[1]; k.reset(); fr = k.Frame('example.png', height=3.0)
C = dict(body='#5b8fd6', cream='#f6d7b0', dark='#2b2b33', cheek='#f08a9a')
# 1. 土台: 寸法は fr.widths() の表から。奥行きは横幅の 0.7〜0.9 倍
head = k.blob('Head', [((0, 0, 2.08), (.90, .74, .80), None)])
body = k.blob('Body', [((0, .02, .85), (.60, .52, .72), None)] + [((s * .33, -.04, .26), (.24, .30, .255), None) for s in (-1, 1)]
              + [((s * .56, -.10, 1.14), (.255, .24, .27), None) for s in (-1, 1)])
ears = [k.blob(f'Ear_{n}', [((s * .555, .08, 2.745), (.255, .15, .255), None)]) for n, s in (('L', -1), ('R', 1))]
base = [head, body] + ears; k.join(head, body); [k.join(e, head) for e in ears]          # 何が何に付いているか
k.compare(fr, base, f'{OUT}_base.png')      # 赤と青が細い線になるまで寸法を直す
k.fit_front(fr, base); k.compare(fr, base, f'{OUT}_fit.png')
# 2. 絵柄は表面に刷り、厚みのある目と鼻だけを載せる
P = lambda c, **a: [p for p, i in fr.parts(fr.color_mask(C[c]), **a)]
pat = [(C['cream'], p) for p in P('cream')] + [(C['cheek'], p) for p in P('cheek')]
for o in base: k.print_front(o, C['body'], pat)
dark = k.material('dark', C['dark'], .28, .28)
for i, p in enumerate(P('dark')): k.paint(k.decal(f'Dark_{i}', [head], p, puff=.05), dark)
# 3. 確認
k.stage(fr); fs = k.render(fr, OUT); k.color_match(fr, fs[0]); k.sheet(list(zip(('front', '45', 'side', 'back'), fs)), f'{OUT}/sheet.png'); k.save(OUT, 'model', fr)
