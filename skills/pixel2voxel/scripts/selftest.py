#!/usr/bin/env python3
"""voxel.py の測定と補正が働くかを、作った絵と、わざと壊したレシピで確かめる。Blender は使わない。 python3 selftest.py"""
import contextlib, io, os, sys, tempfile
import numpy as np
from PIL import Image
import voxel as v
def sprite(path, w, h, seed, line=True):
    """左右対称の体+手足+目+ボタン。line=縁の線あり"""
    r = np.random.default_rng(seed); y, x = np.mgrid[:h, :w]; x = np.abs(x - (w - 1) / 2) / w; y = y / h; pal = r.integers(70, 256, (5, 3)); M = np.zeros((h, w), bool); A = np.zeros((h, w, 4), 'uint8')
    for m, c in (((x / .30) ** 2 + ((y - .3) / .26) ** 2 < 1, 0), ((x / .24) ** 2 + ((y - .66) / .24) ** 2 < 1, 1), (((x - .28) / .12) ** 2 + ((y - .6) / .08) ** 2 < 1, 0), ((np.abs(x - .13) < .07) & (y > .8) & (y < .97), 2)): A[m, :3] = pal[c]; M |= m
    for m, c in (((np.abs(x - .12) < .045) & (np.abs(y - .3) < .05), (20, 20, 30)), ((x < .035) & (np.abs(y - .66) < .03), (250, 250, 250))): A[m & M, :3] = c
    if line: A[v.edge(M), :3] = (30, 24, 28)
    A[M, 3] = 255; Image.fromarray(A).save(path)
def run(png, rec, on=True):
    with contextlib.redirect_stdout(io.StringIO()): return v.tune(png, rec, on)
def main():
    bad = 0
    def say(ok, name, note=''): nonlocal bad; bad += not ok; print('OK' if ok else 'NG', name, note)
    with tempfile.TemporaryDirectory() as t:
        for n, (w, h) in enumerate([(16, 16), (24, 32), (32, 32), (48, 48), (64, 64)]):
            for line in (True, False):
                p = f'{t}/{n}{line}.png'; sprite(p, w, h, n, line); _, rec, ng, rep = run(p, {}); a, b = rep['最初'], rep['値']; say(not ng, f'{w}x{h} 縁{"あり" if line else "なし"}', f"帯 {a['縁の帯']:.2f}→{b['縁の帯']:.2f} 後ろ {a['後ろの飾り']}→{b['後ろの飾り']} 残り {ng}")
        p = f'{t}/2True.png'; all_ = [dict(name='Body', select='all')]; two = [dict(name='Main2', select='all')]
        for name, rec, item, fixed in (                                 # 壊し方, 見つけるべき項目, 自動で直るか
                ('板', dict(bodies=[dict(all_[0], front=.05, back=.05)]), '厚み', None), ('分厚い', dict(bodies=[dict(all_[0], front=4, back=4)]), '厚すぎ', None),
                ('浮いた塊', dict(parts=two, add=[dict(part='Main2', x=[15, 16], y=[25, 27], z=[2, 3], color='#ff0000')]), '離れた塊', None), ('正面にはみ出し', dict(parts=two, add=[dict(part='Main2', x=[15, 16], y=[-30, 0], z=[10, 11], color='#ff0000')]), '正面の一致', None),
                ('前のめり', dict(bodies=[dict(name='Top', select=[dict(rect=[0, 0, 31, 24])], shift=-14), dict(name='Low', select=[dict(rect=[0, 25, 31, 31])])]), '倒れる', True)):
            _, _, _, one = run(p, rec, False); _, used, ng, rep = run(p, rec); hit = not v.passed(item, one['値'][item]); say(hit and (fixed is None or item not in ng), f'わざと{name}', f"{item} {float(one['値'][item]):.2f}→{float(rep['値'][item]):.2f} {'見つけた' if hit else '見逃し'}")
    print('不合格', bad); sys.exit(bool(bad))
if __name__ == '__main__': main()
