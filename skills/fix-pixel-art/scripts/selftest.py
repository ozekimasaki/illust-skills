"""正解の分かるドット絵をわざと崩し、dotfix がどこまで戻せるかを測る。 python3 selftest.py [正解にしたいドット絵.png …]"""
import io, os, sys, tempfile
from multiprocessing import Pool
import numpy as np
from PIL import Image, ImageFilter
import dotfix as d
def sprite(w, h, seed):
    """左右対称のかたまり+模様+1マスの点を持つ、それらしい絵"""
    r = np.random.default_rng(seed); pal = r.integers(0, 256, (9, 3)); y, x = np.mgrid[:h, :w]; A = np.tile(pal[0], (h, w, 1))
    for i in range(14):
        cx, cy, a, b = r.uniform(.2, .8) * w, r.uniform(.15, .85) * h, r.uniform(.06, .3) * w, r.uniform(.06, .3) * h; m = ((x - cx) / a) ** 2 + ((y - cy) / b) ** 2 < 1; A[m | (m[:, ::-1] if i % 2 else m)] = pal[r.integers(1, 9)]
    m = r.random((h, w)) < .05; A[m] = pal[r.integers(1, 9, m.sum())]; return A.astype('uint8')
def ruin(A, pitch, drift, blur, jpeg, noise, seed):
    """拡大+マス幅のゆがみ+ぼかし+ノイズ+JPEG+端の切れ"""
    r = np.random.default_rng(seed); E = []
    for n in A.shape[1::-1]:
        s = pitch * (1 + drift * np.sin(np.linspace(0, r.uniform(3, 9), n) + r.uniform(0, 6)) + r.normal(0, drift / 2, n)); E.append(np.cumsum(s))
    ix, iy = (np.minimum(np.searchsorted(e, np.arange(int(e[-1])) + .5), len(e) - 1) for e in E); im = Image.fromarray(A[iy][:, ix]).filter(ImageFilter.GaussianBlur(blur)); b = np.array(im) + r.normal(0, noise, (*im.size[::-1], 3)); f = io.BytesIO(); Image.fromarray(np.clip(b, 0, 255).astype('uint8')).save(f, 'JPEG', quality=jpeg); return Image.open(f).convert('RGB')
SEED = int(os.environ.get('SEED', 0))      # 変えると別の絵・別の崩れになる
LEVEL = {'軽い': (0, .4, 92, 1), '普通': (.03, .8, 80, 3), 'ひどい': (.07, 1.1, 60, 6)}
def one(job):
    n, A, p, l = job; dr, bl, q, no = LEVEL[l]; im = ruin(A, p, dr, bl * p / 9, q, no, 5 + SEED)
    with tempfile.TemporaryDirectory() as t:
        im.save(t + '/i.png'); S, r = d.run(t + '/i.png', d.parser().parse_args([t + '/i.png', '--out', t + '/o']))
    ok = S.shape[:2] == A.shape[:2]; hit = lambda B: float((np.linalg.norm(d.lab(B) - d.lab(A), axis=2) < 12).mean()); v = hit(S[..., :3]) if ok else 0; w = hit(np.array(im.resize(A.shape[1::-1], 0))); g = ok and v >= (.97 if l != 'ひどい' else .9)
    return g, f"{'OK' if g else 'NG'} {n} {p} {l}: {S.shape[1]}x{S.shape[0]} / {v:.3f} / {w:.3f} / {r['怪しいマス数']} / {r['格子の強さ']} / 別 {r['別の数え方']['列']}{r['別の数え方']['行']} {' '.join(r['注意'])}"
def fake(seed):
    """格子の無い絵(なめらかな色の雲+円+ノイズ)。警告が出なければいけない"""
    r = np.random.default_rng(seed); im = Image.fromarray(r.integers(0, 256, (9, 9, 3)).astype('uint8')).resize((400, 400), 3); a = np.array(im).astype(float); y, x = np.mgrid[:400, :400]
    for _ in range(12): c = r.uniform(0, 400, 2); a[(x - c[0]) ** 2 + (y - c[1]) ** 2 < r.uniform(10, 90) ** 2] = r.integers(0, 256, 3)
    with tempfile.TemporaryDirectory() as t:
        Image.fromarray(np.clip(a + r.normal(0, 4, a.shape), 0, 255).astype('uint8')).save(t + '/i.png'); _, q = d.run(t + '/i.png', d.parser().parse_args([t + '/i.png', '--out', t + '/o']))
    g = bool(q['注意']); return g, f"{'OK' if g else 'NG'} 格子なし{seed}: 強さ {q['格子の強さ']} {' '.join(q['注意'])}"
def main():
    T = [(f'生成{w}x{h}', sprite(w, h, s + SEED * 100)) for s, (w, h) in enumerate([(16, 16), (32, 32), (48, 64), (64, 64)])] + [(os.path.basename(p), np.array(Image.open(p).convert('RGB'))) for p in sys.argv[1:]]; bad = 0
    print('絵 間隔 崩し方: 読んだマス数 / 色が合うマス / ただの縮小だと / 怪しいと報告 / 格子の強さ')
    with Pool(min(4, os.cpu_count())) as pool:
        for g, m in pool.imap(one, [(n, A, p, l) for n, A in T for p in (6, 9.3, 17.6) for l in LEVEL]): print(m, flush=True); bad += not g
        for g, m in pool.imap(fake, range(SEED * 100, SEED * 100 + 8)): print(m, flush=True); bad += not g
    print('不合格', bad); sys.exit(bool(bad))
if __name__ == '__main__': main()
