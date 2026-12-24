"""崩れたドット絵(AI生成・拡大縮小・JPEG劣化)を、1マス1色の本物のドット絵に直す。必要: numpy, pillow
  python3 dotfix.py 入力.png --out 出力フォルダ [--edits edits.json] [--pitch 9.3] [--cols 43 --rows 43] [--colors 16] [--bg auto]
出力: sprite.png(1マス=1px) sprite_large.png(拡大) grid.png(元絵+格子線) cells.png(番号つき) compare.png(並べた図) report.json
終了コード 0=格子がはっきりしている 2=格子が弱い・縦横が合わない(結果を信用せず grid.png を見る)"""
import argparse, json, os, sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

WEAK = 3.   # 格子の強さの下限。selftest.py の偽物(写真風の絵)と本物の間に置いた値

def lab(c):
    c = np.asarray(c, float) / 255; c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    x = c @ np.array([[.4124, .2126, .0193], [.3576, .7152, .1192], [.1805, .0722, .9505]]) / [.9505, 1, 1.089]
    f = np.where(x > .008856, np.cbrt(x), 7.787 * x + 16 / 116); return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)
def hexof(c): return '#%02x%02x%02x' % tuple(int(round(v)) for v in c)

# ---------- 1. 格子を見つける ----------
def profile(a, axis):
    """隣の画素との差を、線の向きに足したもの。長さ n+1 で、g[x] は画素 x-1 と x の境目"""
    d = np.abs(np.diff(a, axis=axis)).sum(2); d = np.clip(d - min(70, 5 * np.median(d)), 0, 120)      # 弱い段差はノイズ。引かないと JPEG の8画素ごとの継ぎ目を格子と間違える
    return np.r_[0, d.mean(1 - axis), 0]
def smooth(g, s):
    if s < .3: return g
    r = int(3 * s + 1); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); return np.convolve(np.pad(g, r), k / k.sum(), 'valid')
def candidates(g, lo, hi):
    """間隔の候補。等間隔の櫛に乗る強さと、自分をずらして重ねたときの山(ゆがみに強い)の両方から拾う"""
    n = len(g) - 1; mu, sd = g[1:-1].mean(), g[1:-1].std() + 1e-9; X = np.arange(n + 1); Z = []; p = lo
    while p <= hi:
        off = np.arange(0, p, max(.5, p / 24)); K = np.arange(int(n / p) + 1); pos = off[:, None] + K * p; ok = (pos > .5) & (pos < n - .5); cnt = ok.sum(1)
        Z.append((p, float((((np.where(ok, np.interp(pos, X, g), 0).sum(1) / np.maximum(cnt, 1) - mu) / sd) * np.sqrt(cnt) * (cnt >= 5)).max()))); p += max(.01, p * p / n / 4)
    q = [Z[k] for k in range(len(Z)) if Z[k][1] >= max(z for _, z in Z[max(0, k - 3):k + 4])]; out = [p for p, _ in sorted(q, key=lambda t: -t[1])[:5]]
    v = np.clip(g[1:-1], 0, np.percentile(g[1:-1], 97)); v = v - smooth(v, max(4, lo * 2)); m = min(len(v) // 2, int(hi) + 2); ac = np.array([(v[:-k] * v[k:]).mean() for k in range(1, m)]) if m > 3 else np.zeros(0)
    pk = [k for k in range(1, len(ac) - 1) if ac[k] >= ac[k - 1] and ac[k] > ac[k + 1] and lo - .5 <= k + 1 <= hi]
    for k in sorted(pk, key=lambda k: -ac[k])[:5]: a, b, c = ac[k - 1:k + 2]; out.append(k + 1 + .5 * (a - c) / (a - 2 * b + c - 1e-12))
    return out
def trace(g, p, jitter=.28):
    """境目に沿って線を1本ずつ選ぶ(動的計画法)。等間隔から外れるほど減点するので、マスの幅のゆがみに追従しつつ飛ばない。戻り値 (線の位置, 点数)
    点数は、線の数の平方根で割った合計。間隔が半分や2倍だと下がる"""
    n = len(g) - 1; s = 2 if p < 40 else 1; N = n * s; h = np.interp(np.arange(N + 1) / s, np.arange(n + 1), smooth(g, max(.5, p * .05))); mu, sd = h.mean(), h.std() + 1e-9; h = np.clip((h - mu) / sd, -2, 2.5); h[0] = h[-1] = 0
    P = p * s; k = max(1, int(P * jitter)); steps = np.arange(max(1, round(P) - k), round(P) + k + 1); m = len(steps); cost = 1.1 * ((steps - P) / (P * .14)) ** 2 * .5; pad = int(steps[-1]); S = np.full(N + 1 + pad, -1e9); B = np.full(N + 1, -1); S[pad:pad + round(P) + 1] = h[:round(P) + 1]
    lo, hi = pad - steps[-1], pad - steps[0] + 1; cost = cost[::-1]
    for x in range(int(steps[0]), N + 1):
        c = S[x + lo:x + hi] - cost; i = int(c.argmax()); v = c[i] + h[x]
        if v > S[x + pad] or x > round(P): S[x + pad] = v; B[x] = x - int(steps[m - 1 - i])
    t = np.arange(max(0, N - round(P)), N + 1); x = int(t[S[t + pad].argmax()]); tot = S[x + pad]; L = [x]
    while B[x] >= 0: x = int(B[x]); L.append(x)
    return np.array(L[::-1]) / s, float(tot / np.sqrt(len(L)))
def find_grid(G, lo, hi, square=True):
    """縦横の境目 G=[g横, g縦] に、同じ間隔で一番よく乗るものを選ぶ。戻り値 [(間隔, 点数), (間隔, 点数)]"""
    Q = []
    for p in sorted(p for g in G for p in candidates(smooth(g, .6), lo, hi)):
        if lo <= p <= hi and (not Q or p / Q[-1] > 1.025): Q.append(p)
    T = [[(trace(g, p)[1], p) for p in Q] for g in G]
    if not Q: return [(0, 0), (0, 0)]
    if not square: return [(max(t)[1], max(t)[0]) for t in T]
    k = max(range(len(Q)), key=lambda i: T[0][i][0] + T[1][i][0]); return [(Q[k], t[k][0]) for t in T]
def chance(g, p, seed=0):
    """境目の並びをでたらめにしたときの点数。本物の格子かを見分ける物差し"""
    r = np.random.default_rng(seed); v = g[1:-1]; w = max(2, round(p * .35)); c = [v[i:i + w] for i in range(0, len(v), w)]
    return float(np.mean([trace(np.r_[0, np.concatenate([c[i] for i in r.permutation(len(c))]), 0], p)[1] for _ in range(3)]))
def lines(g, p, drift):
    n = len(g) - 1; e = trace(g, p)[0]
    if not drift: o = np.median((e - p / 2) % p + 0) - p / 2 if len(e) < 3 else np.angle(np.exp(2j * np.pi * e / p).mean()) * p / 2 / np.pi; e = np.arange(o % p, n + 1e-6, p)
    e = e[(e > -.01) & (e < n + .01)]
    if e[0] > .45 * p: e = np.r_[0, e]                               # 端で切れたマスは、半分近く見えていれば残す
    elif e[0] > 0: e[0] = 0 if e[0] < .2 * p else e[0]
    if n - e[-1] > .45 * p: e = np.r_[e, n]
    elif n - e[-1] < .2 * p: e[-1] = n
    return e

def rivals(g, p, n, near=.06):
    """間隔を少し変えると数が n から変わり、点数もほぼ同じ、という別の数え方"""
    base = trace(g, p)[1]; out = set()
    for q in (p * (1 + k / n) for k in (-1.5, -1, -.5, .5, 1, 1.5)):
        m = len(lines(g, q, True)) - 1
        if m != n and abs(m - n) <= 2 and trace(g, q)[1] > base * (1 - near): out.add(m)
    return sorted(out)

# ---------- 2. マスの色 ----------
def cell_color(px):
    """マスの中で一番多い色。平均だと、にじんだ隣の色が混ざって絵に無い色になる"""
    q = px if len(px) <= 150 else px[np.linspace(0, len(px) - 1, 150).astype(int)]; d = np.abs(q[:, None] - q[None]).sum(2)
    c = q[np.minimum(d, 90).sum(1).argmin()]; near = np.abs(px - c).sum(1) <= 60; return px[near].mean(0), float(near.mean())
def sample(a, X, Y):
    C = np.zeros((len(Y) - 1, len(X) - 1, a.shape[2])); F = np.zeros(C.shape[:2])
    for j in range(len(Y) - 1):
        for i in range(len(X) - 1):
            b = []
            for u, v, n in ((X[i], X[i + 1], a.shape[1]), (Y[j], Y[j + 1], a.shape[0])):
                m = (v - u) * .2; s, t = int(np.ceil(u + m - .01)), int(np.floor(v - m + .01))
                if t <= s: s = min(int((u + v) / 2), n - 1); t = s + 1
                b.append((s, t))
            C[j, i], F[j, i] = cell_color(a[b[1][0]:b[1][1], b[0][0]:b[0][1]].reshape(-1, a.shape[2]))
    return C, F

# ---------- 3. 色数を減らす ----------
def reduce(C, tol, colors, rare=.25):
    """似た色から順にまとめる。1マスだけの色でも、他とはっきり違えば残る(目の光などを消さない)"""
    u, inv, w = np.unique(np.round(C.reshape(-1, 3)).astype(int), axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); w = w.astype(float); rgb = u.astype(float); L = lab(rgb); to = np.arange(len(u)); live = np.ones(len(u), bool)
    def row(i): r = np.linalg.norm(L - L[i], axis=1) * np.minimum(1, (np.minimum(w, w[i]) / 8) ** rare); r[~live] = np.inf; r[i] = np.inf; return r
    D = np.array([row(i) for i in range(len(u))]); near = D.argmin(1); low = D[np.arange(len(u)), near]      # 行ごとの最小を覚えておき、変わった行だけ見直す
    while live.sum() > 1:
        i = int(low.argmin()); j = int(near[i])
        if (colors and live.sum() <= colors) or (not colors and low[i] > tol): break
        if w[i] < w[j]: i, j = j, i
        rgb[i] = (rgb[i] * w[i] + rgb[j] * w[j]) / (w[i] + w[j]); w[i] += w[j]; L[i] = lab(rgb[i]); to[to == j] = i; live[j] = False; D[j] = D[:, j] = np.inf; low[j] = np.inf
        r = row(i); D[i] = D[:, i] = r; redo = np.nonzero(live & ((near == i) | (near == j)))[0]; redo = np.r_[redo, i]; near[redo] = D[redo].argmin(1); low[redo] = D[redo, near[redo]]
        up = live & (r < low); near[up] = i; low[up] = r[up]
    return np.round(rgb[to[inv]]).reshape(C.shape), int(live.sum())
def flood(C, tol):
    """外周とつながる、外周で一番多い色のマスを背景とみなす。無地の背景だけに使う"""
    L = lab(C); H, W = L.shape[:2]; B = [(j, i) for j in range(H) for i in range(W) if j in (0, H - 1) or i in (0, W - 1)]; u, c = np.unique(np.array([C[b] for b in B]), axis=0, return_counts=True)
    m = np.linalg.norm(L - lab(u[c.argmax()]), axis=2) <= tol; out = np.zeros((H, W), bool); st = [b for b in B if m[b]]
    while st:
        j, i = st.pop()
        if 0 <= j < H and 0 <= i < W and m[j, i] and not out[j, i]: out[j, i] = True; st += [(j + 1, i), (j - 1, i), (j, i + 1), (j, i - 1)]
    return out
def edit(S, E):
    """[{"cells": [[列,行],…] か "rect": [列0,行0,列1,行1](両端を含む), "color": "#rrggbb" か "transparent" か [列,行](そのマスの色)}]"""
    n = 0; src = S.copy()
    for e in E:
        c = e['color']; v = [0, 0, 0, 0] if c == 'transparent' else src[c[1], c[0]] if isinstance(c, list) else [int(c.lstrip('#')[k:k + 2], 16) for k in (0, 2, 4)] + [255]; cells = list(e.get('cells', []))
        if 'rect' in e: a, b, x, y = e['rect']; cells += [(i, j) for j in range(b, y + 1) for i in range(a, x + 1)]
        for i, j in cells:
            if not (0 <= i < S.shape[1] and 0 <= j < S.shape[0]): raise SystemExit(f'edits: マス ({i},{j}) は範囲の外')
            S[j, i] = v; n += 1
    return n

# ---------- 4. 図 ----------
def checker(w, h, s=8): y, x = np.mgrid[:h, :w]; return Image.fromarray(np.where(((x // s + y // s) % 2)[..., None], [205, 210, 218], [235, 238, 242]).astype('uint8')).convert('RGBA')
def big(S, k): im = Image.fromarray(S.astype('uint8'), 'RGBA').resize((S.shape[1] * k, S.shape[0] * k), 0); b = checker(*im.size); b.alpha_composite(im); return b.convert('RGB')
def draw_grid(im, X, Y, k, w=1):
    im = im.convert('RGB').resize((round(im.width * k), round(im.height * k)), 0); d = ImageDraw.Draw(im)
    for n, x in enumerate(X): d.line([(x * k, 0), (x * k, im.height)], fill=(255, 0, 160) if n % 5 == 0 else (0, 170, 230), width=w)
    for n, y in enumerate(Y): d.line([(0, y * k), (im.width, y * k)], fill=(255, 0, 160) if n % 5 == 0 else (0, 170, 230), width=w)
    return im
def draw_choice(im, axis, e, others, p):
    """数え方が割れたとき、線が食い違う区間だけを切り出して並べる。左(上)から今の読み、別の読み"""
    P = []
    for q in others: far = [x for x in list(e) + list(q) if min(abs(e - x)) > p * .2 or min(abs(q - x)) > p * .2]; P += far
    if not P: return None
    n = im.size[axis]; a, b = max(0, min(P) - 3 * p), min(n, max(P) + 3 * p); k = max(1, min(4, round(1100 / max(b - a, 1)))); out = []
    for q in [e] + others:
        t = draw_grid(im, *((q, []) if axis == 0 else ([], q)), k, 2); t = t.crop((int(a * k), 0, int(b * k), t.height) if axis == 0 else (0, int(a * k), t.width, int(b * k))); m = 24; c = Image.new('RGB', (t.width + 8, t.height + m), 'white'); c.paste(t, (0, m)); ImageDraw.Draw(c).text((4, 4), f"{len(q) - 1} {'cols' if axis == 0 else 'rows'}", fill='black', font=ImageFont.load_default(16)); out.append(c)
    side = axis == 1 and out[0].height > out[0].width or axis == 0 and out[0].width < out[0].height; W = sum(c.width for c in out) if side else max(c.width for c in out); H = max(c.height for c in out) if side else sum(c.height for c in out); r = Image.new('RGB', (W, H), 'white'); o = 0
    for c in out: r.paste(c, (o, 0) if side else (0, o)); o += c.width if side else c.height
    return r
def draw_cells(S, bad):
    H, W = S.shape[:2]; k = max(8, min(36, 1500 // max(H, W))); m = 34; im = Image.new('RGB', (W * k + m, H * k + m), 'white'); im.paste(big(S, k), (m, m)); d = ImageDraw.Draw(im); f = ImageFont.load_default(14)
    for i in range(W + 1): d.line([(m + i * k, m), (m + i * k, m + H * k)], fill=(255, 0, 160) if i % 5 == 0 else (130, 130, 130))
    for j in range(H + 1): d.line([(m, m + j * k), (m + W * k, m + j * k)], fill=(255, 0, 160) if j % 5 == 0 else (130, 130, 130))
    for i in range(0, W, 5): d.text((m + i * k + 2, 10), str(i), fill='black', font=f)
    for j in range(0, H, 5): d.text((6, m + j * k + 1), str(j), fill='black', font=f)
    for i, j in bad: d.rectangle([m + i * k + 1, m + j * k + 1, m + (i + 1) * k - 1, m + (j + 1) * k - 1], outline=(255, 210, 0), width=2)
    return im

def run(path, a):
    im = Image.open(path).convert('RGBA'); A = np.array(im).astype(float); al = A[..., 3:]; clear = (al < 128).any(); rgb = A[..., :3] * (al >= 128) + np.array([255, 0, 255]) * (al < 128) if clear else A[..., :3]
    H, W = rgb.shape[:2]; g = [profile(rgb, 1), profile(rgb, 0)]; warn = []; f = []
    if a.cols or a.rows or a.pitch:
        px = W / a.cols if a.cols else a.pitch or H / a.rows; py = H / a.rows if a.rows else a.pitch or W / a.cols; f = [(p, trace(v, p)[1]) for p, v in ((px, g[0]), (py, g[1]))]
    else: f = find_grid(g, a.min_pitch, max(a.min_pitch + 1, min(W, H) / 8))
    if not f[0][0]: raise SystemExit('格子の候補が無い。--cols/--rows か --pitch を指定する')
    X, Y = (lines(v, p, not a.no_drift) for v, (p, _) in zip(g, f))
    for nm, e, want in (('列', X, a.cols), ('行', Y, a.rows)):
        if want and len(e) - 1 != want: warn.append(f'{nm}が {want} の指定に対し {len(e) - 1} になった')
    on = [z - chance(v, p) for v, (p, z) in zip(g, f)]
    if sum(on) < WEAK: warn.append('格子が弱い。ドット絵でないか、間隔を間違えている')
    alt = [[] if want or a.pitch else rivals(v, p, len(e) - 1) for v, (p, _), e, want in zip(g, f, (X, Y), (a.cols, a.rows))]
    C, F = sample(np.dstack([rgb, al]), X, Y); alpha = C[..., 3] >= 128; R = C[..., :3]; n0 = len(np.unique(np.round(R[alpha]).astype(int), axis=0)); Q = R.copy(); Q[alpha], nc = (lambda r: (r[0][0], r[1]))(reduce(R[alpha][None], a.tol, a.colors))
    if a.bg == 'auto': alpha &= ~flood(Q, 8)
    S = np.dstack([Q, alpha * 255.]); S[~alpha] = 0; bad = sorted(([int(i), int(j)] for j, i in np.argwhere((F < a.sure) & alpha)), key=lambda c: F[c[1], c[0]]); n = edit(S, json.load(open(a.edits))) if a.edits else 0
    os.makedirs(a.out, exist_ok=True); o = lambda n: os.path.join(a.out, n); k = a.scale or max(1, round(1024 / max(S.shape[:2]))); Image.fromarray(S.astype('uint8'), 'RGBA').save(o('sprite.png')); Image.fromarray(S.astype('uint8'), 'RGBA').resize((S.shape[1] * k, S.shape[0] * k), 0).save(o('sprite_large.png'))
    z = max(1, min(4, round(1400 / max(W, H)))); draw_grid(im, X, Y, z).save(o('grid.png')); draw_cells(S, bad).save(o('cells.png'))
    for ax, nm in enumerate(('choice_cols.png', 'choice_rows.png')):
        if os.path.exists(o(nm)): os.remove(o(nm))
        if alt[ax]:
            c = draw_choice(im, ax, (X, Y)[ax], [lines(g[ax], im.size[ax] / m, True) for m in alt[ax]], f[ax][0])
            if c: c.save(o(nm))
    h = 800; l = im.convert('RGBA'); b = checker(*l.size); b.alpha_composite(l); l = b.convert('RGB').resize((round(W * h / H), h), 0 if H < h else 1); r = big(S, max(1, round(h / S.shape[0]))); r = r.resize((round(S.shape[1] * h / S.shape[0]), h), 0); c = Image.new('RGB', (l.width + r.width + 20, h), 'white'); c.paste(l, (0, 0)); c.paste(r, (l.width + 20, 0)); c.save(o('compare.png'))
    pal, cnt = np.unique(S[S[..., 3] > 0][:, :3].astype(int), axis=0, return_counts=True); q = np.argsort(-cnt)
    rep = dict(列=len(X) - 1, 行=len(Y) - 1, 間隔=[round(float(np.diff(e).mean()), 2) for e in (X, Y)], 格子の強さ=round(sum(on), 1), 色数=[n0, len(pal)], 別の数え方=dict(列=alt[0], 行=alt[1]), 怪しいマス数=len(bad), 直したマス=n, 注意=warn, 色=[[hexof(pal[i]), int(cnt[i])] for i in q], 怪しいマス=[[i, j, round(float(F[j, i]), 2)] for i, j in bad], 縦線=[round(float(v), 1) for v in X], 横線=[round(float(v), 1) for v in Y])
    json.dump(rep, open(o('report.json'), 'w'), ensure_ascii=False); return S, rep
def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); p.add_argument('image'); p.add_argument('--out', required=True); p.add_argument('--pitch', type=float, help='1マスの画素数'); p.add_argument('--cols', type=int); p.add_argument('--rows', type=int); p.add_argument('--min-pitch', type=float, default=3.)
    p.add_argument('--no-drift', action='store_true', help='線を等間隔のままにする'); p.add_argument('--colors', type=int, help='色数の上限'); p.add_argument('--tol', type=float, default=5., help='まとめる色の差(ΔE)。大きいほど色が減る'); p.add_argument('--sure', type=float, default=.6, help='1色で占める割合がこれ未満なら怪しいマス'); p.add_argument('--bg', choices=['keep', 'auto'], default='keep', help='auto=無地の背景を透明に'); p.add_argument('--edits'); p.add_argument('--scale', type=int); return p
if __name__ == '__main__':
    a = parser().parse_args(); S, r = run(a.image, a)
    for k in ('列', '行', '間隔', '格子の強さ', '色数', '怪しいマス数', '直したマス'): print(k, r[k])
    for k, v in r['別の数え方'].items():
        if v: print(f'確認: {k}は {r[k]} と読んだが {v} でも合う。{'choice_cols.png' if k == '列' else 'choice_rows.png'} で線が境目に乗る方を選び、--cols/--rows で指定する。それまで sprite.png は未完成')
    for w in r['注意']: print('注意:', w)
    print('次に見る:', os.path.join(a.out, 'grid.png'), 'と compare.png'); sys.exit(2 if r['注意'] else 0)
