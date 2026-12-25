#!/usr/bin/env python3
"""ドット絵(1マス=1px の PNG) + レシピ(JSON) -> 1マス=1ブロックの立体(.blend / .glb)。Z が上、-Y が正面。
必要: pip install "bpy==5.3.*" numpy scipy pillow
座標: 列 x は左から、行 z は上から(どちらも 0 始まり、正面から見た番号)。奥行き y は 0 が中心、マイナスが手前。"""
import argparse, copy, itertools, json, math, os, sys
import warnings; warnings.filterwarnings('ignore', category=DeprecationWarning)
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd

def die(s): sys.exit('エラー: ' + s)
def rgb(h):
    h = h.lstrip('#')
    if len(h) != 6: die(f'色は #rrggbb で書く: {h}')
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
hexa = lambda c: '#%02x%02x%02x' % tuple(int(v) for v in c)
def known(d, keys, where):
    bad = set(d) - set(keys)
    if bad: die(f'{where} に知らない項目: {sorted(bad)}。使えるのは {sorted(keys)}')

# ---------- 1. 絵とレシピを読む ----------
SEL = ('color', 'region', 'rect', 'cells', 'rows')
def regions(A, C):
    """同じ色で上下左右につながるマスに、左上から順の番号を付ける(1 から)"""
    R = np.zeros(A.shape, int); k = 0
    for j in range(A.shape[1]):
        for i in range(A.shape[0]):
            if not A[i, j] or R[i, j]: continue
            k += 1; st = [(i, j)]; R[i, j] = k
            while st:
                a, b = st.pop()
                for x, y in ((a + 1, b), (a - 1, b), (a, b + 1), (a, b - 1)):
                    if 0 <= x < A.shape[0] and 0 <= y < A.shape[1] and A[x, y] and not R[x, y] and (C[x, y] == C[i, j]).all(): R[x, y] = k; st.append((x, y))
    return R
def select(items, A, C, where):
    """選び方のリスト -> マスのマスク[列,行]。1つの中に複数書くと「かつ」、リストに並べると「または」。"""
    M = np.zeros(A.shape, bool); NX, NZ = A.shape
    for s in items if isinstance(items, list) else [items]:
        if s == 'all': M |= A; continue
        known(s, SEL, where); m = A.copy()
        if 'color' in s:
            q = np.zeros(A.shape, bool)
            for h in np.atleast_1d(s['color']): q |= (C == rgb(str(h))).all(2)
            m &= q
        if 'region' in s: m &= np.isin(regions(A, C), np.atleast_1d(s['region']))
        if 'rect' in s: a, b, c, d = s['rect']; q = np.zeros(A.shape, bool); q[a:c + 1, b:d + 1] = True; m &= q
        if 'cells' in s:
            q = np.zeros(A.shape, bool)
            for i, j in s['cells']: q[i, j] = True
            m &= q
        if 'rows' in s:
            q = np.zeros(A.shape, bool)
            for j, t in s['rows'].items():
                for p in str(t).split(','): a, _, b = p.partition('-'); q[int(a):int(b or a) + 1, int(j)] = True
            m &= q
        M |= m
    return M

def near(src, C):
    """src のマスの色を、外側へ折り返して広げた色の表。細かい模様が筋に伸びない。"""
    if not src.any(): return C.copy()
    ix = nd.distance_transform_edt(~src, return_distances=False, return_indices=True); I = np.indices(src.shape); m = 2 * ix - I
    ok = ((m >= 0) & (m < np.array(src.shape)[:, None, None])).all(0); m = np.clip(m, 0, np.array(src.shape)[:, None, None] - 1); ok &= src[m[0], m[1]]
    p = np.where(ok, m, ix); return C[p[0], p[1]]

def dome(M, cut, shape, depth, limit):
    """マスクをふくらませた厚み(片側のマス数)。太い所は厚く、細い所は薄くなる。"""
    if shape == 'flat': return np.where(M, limit or 1, 0).astype(float)
    n = max(M.shape); p = [[0, 0], [0, 0]]
    for s in cut: a, b = {'left': (0, 0), 'right': (0, 1), 'top': (1, 0), 'bottom': (1, 1)}[s]; p[a][b] = n
    Q = np.pad(np.pad(M, p, mode='edge'), 1); d = nd.distance_transform_edt(Q); r = d.copy(); X = np.indices(Q.shape)
    for v, i, j in sorted((d[i, j], i, j) for i, j in np.argwhere(d >= np.maximum(nd.maximum_filter(d, 3), 1) - .01)):       # その場所の太さ
        w = int(v) + 1; s = (slice(max(i - w, 0), i + w + 1), slice(max(j - w, 0), j + w + 1)); r[s] = np.where((X[0][s] - i) ** 2 + (X[1][s] - j) ** 2 < v * v, np.maximum(r[s], v), r[s])
    w = Q.astype(float); r = np.where(Q, nd.gaussian_filter(r * w, 1.5) / np.maximum(nd.gaussian_filter(w, 1.5), 1e-6), 0); r = np.maximum(r, d); e = np.maximum(d - .5, 0)
    h = (np.minimum(e * 2, r) if shape == 'box' else np.sqrt(np.clip(r ** 2 - (r - e) ** 2, 0, None))) * depth
    if limit: h = np.minimum(h, limit)
    a, b = 1 + p[0][0], 1 + p[1][0]; return np.where(M, h[a:a + M.shape[0], b:b + M.shape[1]], 0)

def kept(parts, names, Pb):
    """後ろの模様を残す部品。keep_back と、back で「後ろはこの部品にする」と名指しされた部品"""
    t = {p.get('back') for p in parts}; return np.isin(Pb, [n for n, p in enumerate(parts, 1) if p.get('keep_back') or names[n - 1] in t])
def edge(A): return A & ~nd.binary_erosion(np.pad(A, 1), nd.generate_binary_structure(2, 1))[1:-1, 1:-1]
def decor(A, C, limit, keep):
    """縁に届かず、まわりを囲まれた色の島(目・口・ボタンなど)。limit=全体に対する1つの大きさの上限"""
    out = np.zeros(A.shape, bool); near_edge = nd.binary_dilation(edge(A), np.ones((3, 3))) & A
    for c in np.unique(C[A], axis=0):
        lab, n = nd.label(A & (C == c).all(2), np.ones((3, 3)))
        for k in range(1, n + 1):
            m = lab == k
            if m.sum() <= limit * A.sum() and not (m & near_edge).any() and not (m & keep).any(): out |= m
    return out
BODY = ('name', 'select', 'shape', 'front', 'back', 'max', 'shift', 'cut', 'bumps', 'inside')
PART = ('name', 'select', 'lift', 'thick', 'behind', 'back', 'rough', 'keep_back')
def build(png, rec):
    known(rec, ('height', 'bodies', 'parts', 'back_edits', 'add', 'carve', 'skip', 'loose_ok', 'outline', 'back_clean', 'smooth', 'foot'), 'レシピ')
    im = np.array(Image.open(png).convert('RGBA')).transpose(1, 0, 2); NX, NZ = im.shape[:2]
    if max(NX, NZ) > 160: die(f'{NX}×{NZ} は大きすぎる。1マス=1px に直した絵を渡す')
    C = im[:, :, :3].astype(int); A = im[:, :, 3] >= 128
    if rec.get('skip'): A &= ~select(rec['skip'], A, C, 'skip')
    if not A.any(): die('作るマスが無い')
    if A.all(): print('注意: 透明なマスが無い。背景ごと立体になる')
    parts = [dict(name='Main', select='all')] + rec.get('parts', []); names = [p.get('name') for p in parts]
    if len(set(names)) < len(names): die('部品の名前が重なっている')
    P = np.zeros((NX, NZ), int)
    for n, p in enumerate(parts, 1):
        known(p, PART, f"部品 {p.get('name')}"); m = select(p['select'], A, C, p['name']); P[m] = n
        if not m.any(): print(f"注意: 部品 {p['name']} に当たるマスが無い")
    num = lambda s, w: names.index(s) + 1 if s in names else die(f'{w}: 部品 {s} が無い')
    bodies = rec.get('bodies') or [dict(name='Body', select='all')]; own = np.full((NX, NZ), -1); H = []
    for n, b in enumerate(bodies):
        known(b, BODY, f"胴 {b.get('name')}"); m = select(b['select'], A, C, b['name']); own[m] = n; H.append(m)
        if b.get('shape', 'round') not in ('round', 'box', 'flat'): die('shape は round / box / flat')
    if ((own < 0) & A).any(): die(f"どの胴にも入らないマス [列,行]: {np.argwhere((own < 0) & A)[:12].tolist()}")
    F, B = [], []
    for n, (b, m) in enumerate(zip(bodies, H)):
        sc = [np.round(dome(m, b.get('cut', []), b.get('shape', 'round'), b.get(k, 1.), b.get('max')) ) for k in ('front', 'back')]; bump = b.get('bumps', 0)
        if bump:
            for q in (0, 1): z = nd.gaussian_filter(np.random.default_rng(7 + n * 2 + q).normal(size=m.shape), 1.3); sc[q] = np.where(sc[q] > 1, np.maximum(np.round(sc[q] + z / z.std() * bump * .5), 1), sc[q])
        y = b.get('shift', 0); F.append((y - sc[0]).astype(int)); B.append((y + sc[1]).astype(int))
    rim = np.zeros((NX, NZ), bool)
    for h in rec.get('outline', []): rim |= edge(A) & (C == rgb(h)).all(2)                                    # 縁の線は1マスの厚みにする
    for n, (b, m) in enumerate(zip(bodies, H)):
        for _ in range(rec.get('smooth', 0)):                          # 隣との段差をならす。厚くはしない
            w = nd.uniform_filter((m & ~rim).astype(float), 3)
            for S, sg in ((F[n], -1), (B[n], 1)): y = b.get('shift', 0); q = nd.uniform_filter(np.where(m & ~rim, S - y, 0).astype(float), 3) / np.maximum(w, 1e-9); S[m & ~rim] = (y + np.round(q))[m & ~rim].astype(int)
        y = b.get('shift', 0); F[n][rim] = y; B[n][rim] = y
        if rec.get('foot'):                                            # 足元を前後に延ばして立たせる
            j = np.argwhere(A)[:, 1].max(); q = m[:, j]; a, z = rec['foot']; F[n][q, j] = np.minimum(F[n][q, j], a); B[n][q, j] = np.maximum(B[n][q, j], z)
    # 後ろの絵: 正面を透かして見た番号のまま、部品と色を決める
    Pb, Cb = P.copy(), C.copy(); behind = {}
    for n, p in enumerate(parts, 1):
        for key in ('back', 'behind'):
            t = p.get(key, 'same')
            if t == 'same': continue
            q, col = (n, np.broadcast_to(rgb(t), C.shape)) if t.startswith('#') else (num(t, p['name']), near(P == num(t, p['name']), C))
            if key == 'back': Pb[P == n] = q; Cb[P == n] = col[P == n]
            else: behind[n] = q, col
    if 'back_clean' in rec:
        keep = kept(parts, names, Pb); M = np.zeros_like(A); C0, P0 = Cb, Pb
        for _ in range(30):                                            # 消した跡が新しい島になることがあるので、無くなるまで
            m = decor(A, Cb, rec['back_clean'], keep) & ~M
            if not m.any() or (M | m | rim)[A].all(): break
            M |= m; Cb, Pb = C0.copy(), P0.copy(); lab, n = nd.label(M)
            for q in range(1, n + 1):                                   # 塊ごとに、まわりで一番多い色で塗る
                x = lab == q; ring = nd.binary_dilation(x, iterations=1) & A & ~M & ~rim
                if not ring.any(): ring = A & ~M & ~rim
                T = np.c_[C0[ring], P0[ring]]; u, c = np.unique(T, axis=0, return_counts=True); Cb[x] = u[c.argmax()][:3]; Pb[x] = u[c.argmax()][3]
    for e in rec.get('back_edits', []):
        known(e, SEL + ('part', 'paint'), 'back_edits'); m = select({k: v for k, v in e.items() if k in SEL}, A, C, 'back_edits'); Cb[m] = rgb(e['paint'])
        if 'part' in e: Pb[m] = num(e['part'], 'back_edits')
    ext = max([20] + [max(abs(int(v)) for v in e['y']) for e in rec.get('add', [])]); Y = int(max(ext, max(-f.min() for f in F), max(b.max() for b in B)) + 12); L = np.zeros((NX, 2 * Y + 1, NZ), int); K = np.zeros((NX, 2 * Y + 1, NZ, 3), int)
    for i, j in np.argwhere(A):
        o = own[i, j]; n = P[i, j]; p = parts[n - 1]; f = F[o][i, j] - p.get('lift', 0); mid = bodies[o].get('shift', 0); b = max(B[o][i, j], f)
        for h in range(len(bodies)):                                    # 陰に隠れている胴
            if h != o and H[h][i, j]:
                q = num(bodies[h]['inside'], bodies[h]['name']) if 'inside' in bodies[h] else n; c = INS.setdefault((id(P), q), near(P == q, C))[i, j]
                for y in range(max(F[h][i, j], f + 1), B[h][i, j] + 1): L[i, y + Y, j] = q; K[i, y + Y, j] = c
        for y in range(f, b + 1):
            if y > mid and y > f: L[i, y + Y, j] = Pb[i, j]; K[i, y + Y, j] = Cb[i, j]
            elif n in behind and y - f >= p.get('thick', 1): q, col = behind[n]; L[i, y + Y, j] = q; K[i, y + Y, j] = col[i, j]
            else: L[i, y + Y, j] = n; K[i, y + Y, j] = C[i, j]
    for key in ('carve', 'add'):
        for e in rec.get(key, []):
            known(e, ('x', 'y', 'z') + (('part', 'color') if key == 'add' else ()), key); s = []
            for a, lo, hi in (('x', 0, NX - 1), ('y', -Y, Y), ('z', 0, NZ - 1)):
                u, v = e[a]
                if not lo <= u <= v <= hi: die(f'{key} の {a} は {lo}〜{hi} の [小さい方, 大きい方]: {e[a]}')
                s.append(slice(u - (lo if a == 'y' else 0), v - (lo if a == 'y' else 0) + 1))
            if key == 'carve': L[tuple(s)] = 0
            else: q = L[tuple(s)] == 0; L[tuple(s)][q] = num(e['part'], 'add'); K[tuple(s)][q] = rgb(e['color'])
    return dict(A=A, C=C, L=L, K=K, Y=Y, P=P, Pb=Pb, Cb=Cb, own=own, rim=rim, F=F, B=B, H=H, bodies=bodies, parts=parts, names=names)
INS = {}

# ---------- 2. 測って、数値で補正する ----------
LIMITS = {   # 合格値。通すために緩めない
    '正面の一致':   ('>=', 1.),      # 絵と同じ色のマスの割合(形も)
    '離れた塊':     ('<=', 0),       # 面か辺でつながっていないブロックの塊
    '縁の帯':       ('<=', .30),     # 真横から見て、縁の線の色が占める割合。大きいと真横が1色の帯になる
    '後ろの飾り':   ('<=', 0),       # 真後ろに透けて出ている、囲まれた色の島(顔など)
    '厚み':         ('>=', .35),     # 奥行き ÷ 幅と高さの小さい方。板になっていないか
    '厚すぎ':       ('<=', 1.15),
    '段差':         ('<=', .06),     # 同じ胴の隣どうしで、4マス以上飛ぶ所の割合(縁は除く)
    '倒れる':       ('<=', 0),       # 重心が足元から前後にはみ出すマス数
}
def side_colors(v):
    out = []
    for flip in (0, 1):
        L = v['L'][::-1] if flip else v['L']; K = v['K'][::-1] if flip else v['K']; m = L > 0; f = m.argmax(0); y, z = np.nonzero(m.any(0)); out.append(K[f[y, z], y, z])
    return np.vstack(out)
def measure(v, rec):
    """戻り値 (値, 場所, 補正案)。補正案はレシピに足す項目"""
    A, C, L, K = v['A'], v['C'], v['L'], v['K']; full = L > 0; val, at, fix = {}, {}, {}
    first = full.argmax(1); I, J = np.indices(A.shape); wrong = (full.any(1) != A) | (A & (K[I, first, J] != C).any(2)); val['正面の一致'] = 1 - wrong.sum() / A.sum(); at['正面の一致'] = 'マス ' + str(np.argwhere(wrong)[:10].tolist())
    if wrong.any():                                                     # 犯人の add / carve を外して確かめる
        for key in ('add', 'carve'):
            for n, e in enumerate(rec.get(key, [])):
                q = np.zeros(A.shape, bool); q[e['x'][0]:e['x'][1] + 1, e['z'][0]:e['z'][1] + 1] = True
                if (q & wrong).any(): at['正面の一致'] += f' / {key}[{n}] が正面にかかる'
    lab, n = nd.label(full, nd.generate_binary_structure(3, 2)); z = np.bincount(lab.ravel())[1:]; loose = [k for k in np.argsort(-z)[1:]]; val['離れた塊'] = 0 if rec.get('loose_ok') else len(loose)
    at['離れた塊'] = '、'.join(f'{z[k]}マス@{np.argwhere(lab == k + 1)[0].tolist()[::2]}' for k in loose[:6])
    e = edge(A); u, c = np.unique(C[e], axis=0, return_counts=True); k = c.argmax(); line = hexa(u[k]); inner = ((C == u[k]).all(2) & A & ~e).sum() / max(1, (A & ~e).sum())
    lum = lambda q: np.asarray(q, float) @ [.299, .587, .114]; isline = c[k] >= .5 * c.sum() and inner < .35 and lum(u[k]) < lum(C[A & ~e]).mean() - 25          # 縁の半分以上が同じ暗い色で、中にはあまり無い
    val['縁の帯'] = float((side_colors(v) == u[k]).all(1).mean()) if isline else 0.; at['縁の帯'] = f'縁の線 {line}'; fix['縁の帯'] = {'outline': rec.get('outline', []) + [line]} if line not in rec.get('outline', []) else None
    keep = kept(v['parts'], v['names'], v['Pb']); m = decor(A, v['Cb'], .15, keep) & (np.abs(lum(v['Cb']) - lum(near(~decor(A, v['Cb'], .15, keep) & A & ~v['rim'], v['Cb']))) + np.abs(v['Cb'] - near(~decor(A, v['Cb'], .15, keep) & A & ~v['rim'], v['Cb'])).max(2) > 60)
    val['後ろの飾り'] = nd.label(m, np.ones((3, 3)))[1]; at['後ろの飾り'] = 'マス ' + str([q[0].tolist() for q in [np.argwhere(nd.label(m, np.ones((3, 3)))[0] == k + 1) for k in range(min(8, val['後ろの飾り']))]]); fix['後ろの飾り'] = {'back_clean': .15}
    q = np.argwhere(full); w, d, h = q.max(0) - q.min(0) + 1; t = d / min(w, h); val['厚み'] = val['厚すぎ'] = t; at['厚み'] = at['厚すぎ'] = f'幅{w} 奥行き{d} 高さ{h}'
    def scale(goal): return {'bodies': [dict(b, front=round(b.get('front', 1.) * goal / t, 2), back=round(b.get('back', 1.) * goal / t, 2)) for b in rec.get('bodies') or [dict(name='Body', select='all')]]}
    fix['厚み'] = scale(.5); fix['厚すぎ'] = scale(.95)
    bad = tot = 0; spots = []
    for n, M in enumerate(v['H']):
        M = M & (v['own'] == n) & ~e & ~v['rim']; d1 = nd.distance_transform_edt(np.pad(v['H'][n], 1))[1:-1, 1:-1]; M &= d1 > 2.5
        for S in (v['F'][n], v['B'][n]):
            for ax in (0, 1):
                a, b = (np.take(X, range(X.shape[ax] - 1), ax) for X in (S, M)); a2, b2 = (np.take(X, range(1, X.shape[ax]), ax) for X in (S, M)); p = b & b2; x = p & (np.abs(a - a2) >= 4); bad += x.sum(); tot += p.sum(); spots += np.argwhere(x)[:4].tolist()
    val['段差'] = bad / max(tot, 1); at['段差'] = f'マス {spots[:8]}'; fix['段差'] = {'smooth': rec.get('smooth', 0) + 1} if rec.get('smooth', 0) < 4 else None
    low = q[q[:, 2] == q[:, 2].max()]; g = q[:, 1].mean(); a, b = low[:, 1].min() - .5, low[:, 1].max() + .5; val['倒れる'] = max(0, math.ceil(max(a + .5 - g, g - b + .5) - 1e-9)); at['倒れる'] = f'足元の奥行き {int(low[:, 1].min() - v["Y"])}〜{int(low[:, 1].max() - v["Y"])}、重心 {g - v["Y"]:.1f}'
    c = g - v['Y']; r = max(1, round(d * .2)); fix['倒れる'] = {'foot': [min(int(low[:, 1].min() - v['Y']), math.floor(c - r)), max(int(low[:, 1].max() - v['Y']), math.ceil(c + r))]}
    return val, at, fix, (int(w), int(d), int(h), int(full.sum()))
passed = lambda n, x: x >= LIMITS[n][1] - 1e-9 if LIMITS[n][0] == '>=' else x <= LIMITS[n][1] + 1e-9
def tune(png, rec, on):
    """測る→補正→測り直す。人がレシピに書いた値は変えない。悪くなった補正は戻す"""
    mine = set(rec); rec = copy.deepcopy(rec); log = []; tried = set(); v = build(png, rec); val, at, fix, size = measure(v, rec); start = dict(val)
    while on:
        todo = [n for n in LIMITS if not passed(n, val[n]) and fix.get(n) and not (set(fix[n]) & mine) and json.dumps([n, fix[n]], sort_keys=True) not in tried]
        if not todo: break
        n = todo[0]; tried.add(json.dumps([n, fix[n]], sort_keys=True)); new = dict(copy.deepcopy(rec), **fix[n]); w = build(png, new); x = measure(w, new)
        worse = [m for m in LIMITS if passed(m, val[m]) and not passed(m, x[0][m])]; better = x[0][n] > val[n] if LIMITS[n][0] == '>=' else x[0][n] < val[n]; ok = better and not [m for m in worse if m == '正面の一致' or not x[2].get(m)]
        log.append(dict(項目=n, 補正=fix[n], 前=round(float(val[n]), 3), 後=round(float(x[0][n]), 3), 採用=bool(ok)))
        if ok: rec, v = new, w; val, at, fix, size = x
    ng = []
    for l in log: print('補正' if l['採用'] else '見送り', l['項目'], l['前'], '→', l['後'], json.dumps(l['補正'], ensure_ascii=False)[:160])
    for n, (op, lim) in LIMITS.items():
        ok = passed(n, val[n]); print('合格' if ok else '不合格', f'{n}  {round(float(val[n]), 3)}  (基準 {op} {lim})', '' if ok else at[n])
        if not ok:
            ng.append(n)
            if fix.get(n): print('   補正案:', json.dumps(fix[n], ensure_ascii=False)[:200], '(レシピに同じ項目が書いてあるので自動では変えない)' if set(fix[n]) & mine else '')
    print('大きさ 幅%d 奥行き%d 高さ%d マス、ブロック %d' % size); return v, rec, ng, dict(最初=start, 値=val, 場所={n: at[n] for n in ng}, 補正=log, 大きさ=size)

# ---------- 3. 形にする ----------
OFF = np.array(list(itertools.product((-1, 0), repeat=3)))
def comps(cells):
    left = set(cells); out = []
    while left:
        st = [left.pop()]; c = [st[0]]
        while st:
            a = st.pop()
            for b in [b for b in left if sum(abs(x - y) for x, y in zip(a, b)) == 1]: left.remove(b); st.append(b); c.append(b)
        out.append(c)
    return out
def blocks(L, part, groove=.05, ins=.11, neck=.07):
    """角に細い溝のある閉じたメッシュ。斜めに接するマスは細い首でつなぐ。返り値: 頂点, 面, 面ごとのマス"""
    own = L == part; V = []; F = []; MI = []; vid = {}; mid = {}
    def add(p): V.append(p); return len(V) - 1
    def corner(v, air):                                                 # v=格子点, air=その面が向くマス
        if (v, air) in vid: return vid[v, air]
        cells = [tuple(int(x) for x in np.add(v, o)) for o in OFF]; gs = comps([c for c in cells if not own[c]])
        for g in gs:
            if len(gs) > 1: d = np.sign(np.round(np.mean([np.array(c) + .5 - v for c in g], 0), 6)) * neck
            else: d = np.sign(np.round(sum((np.array(c) + .5 - v) * (1 if L[c] else -1) for c in cells), 6)) * groove
            n = add(np.array(v, float) + d)
            for c in g: vid[v, c] = n
        return vid[v, air]
    for c in np.argwhere(own):
        c = tuple(int(q) for q in c)
        for ax, s in itertools.product(range(3), (0, 1)):
            n = list(c); n[ax] += 1 if s else -1; n = tuple(n)
            if own[n]: continue
            u, w = [a for a in range(3) if a != ax]; sq = [(0, 0), (1, 0), (1, 1), (0, 1)]; P = []
            if (s == 1) == (ax == 1): sq = sq[::-1]                     # 外向きにそろえる
            for a, b in sq: p = list(c); p[ax] += s; p[u] += a; p[w] += b; P.append(tuple(p))
            o = [corner(p, n) for p in P]; nor = np.zeros(3); nor[ax] = 1 if s else -1; cen = np.mean(P, 0); hid = L[n] != 0
            ring = lambda i, h: [add(cen + (np.array(p) - cen) * (1 - 2 * i) + nor * h) for p in P]
            r0 = ring(ins, -.08 if hid else 0)
            for e in range(4):
                a, b = P[e], P[(e + 1) % 4]; t = next(x for x in range(3) if a[x] != b[x]); lo = min(a, b); o2 = [x for x in range(3) if x != t]; q = []
                for y in ((-1, -1), (-1, 0), (0, 0), (0, -1)): z = list(lo); z[o2[0]] += y[0]; z[o2[1]] += y[1]; q.append(tuple(z))      # 辺のまわりの4マス
                f = [o[e]]
                if own[q[0]] == own[q[2]] != own[q[1]] == own[q[3]]:
                    key = (min(a, b), max(a, b), n)
                    if key not in mid: x = np.array(n) + .5 - lo; x[t] = 0; mid[key] = add((np.array(a) + b) / 2 + np.sign(x) * neck)
                    f.append(mid[key])
                F.append(f + [o[(e + 1) % 4], r0[(e + 1) % 4], r0[e]]); MI.append(c)
            top = r0
            if hid and part < L[n] and sum(c) % 2 == 0:                 # 隣の部品へ差し込むほぞ
                r1 = ring(.3, -.08); r2 = ring(.32, .22)
                for x, y in ((r0, r1), (r1, r2)):
                    for e in range(4): F.append([x[e], x[(e + 1) % 4], y[(e + 1) % 4], y[e]]); MI.append(c)
                top = r2
            F.append(top); MI.append(c)
    fan = {}; edge = {}                                                 # 点だけで接する所を分ける
    for i, f in enumerate(F):
        for a, b in zip(f, f[1:] + f[:1]): edge.setdefault((min(a, b), max(a, b)), []).append(i)
        for x in f: fan.setdefault(x, []).append(i)
    new = [list(f) for f in F]
    for x, fs in fan.items():
        left = set(fs); first = True
        while left:
            st = [left.pop()]; g = [st[0]]
            while st:
                i = st.pop(); f = F[i]; j = f.index(x)
                for w in (f[j - 1], f[(j + 1) % len(f)]):
                    for h in edge[min(x, w), max(x, w)]:
                        if h in left: left.remove(h); st.append(h); g.append(h)
            if first and not left: break
            cen = np.mean([np.mean([V[y] for y in F[i]], 0) for i in g], 0); n = add(V[x] + (cen - V[x]) * .12); first = False
            for i in g: new[i] = [n if y == x else y for y in new[i]]
    used = sorted({x for f in new for x in f}); re = {x: i for i, x in enumerate(used)}
    return [V[x] for x in used], [[re[x] for x in f] for f in new], MI
def plain(L, part):
    """外から見える面だけの軽い形。溝なし。"""
    V = []; F = []; MI = []
    for c in np.argwhere(L == part):
        c = tuple(int(q) for q in c)
        for ax, s in itertools.product(range(3), (0, 1)):
            n = list(c); n[ax] += 1 if s else -1
            if L[tuple(n)]: continue
            u, w = [a for a in range(3) if a != ax]; sq = [(0, 0), (1, 0), (1, 1), (0, 1)]
            if (s == 1) == (ax == 1): sq = sq[::-1]
            k = len(V); F.append([k, k + 1, k + 2, k + 3]); MI.append(c)
            for a, b in sq: p = list(c); p[ax] += s; p[u] += a; p[w] += b; V.append(p)
    return V, F, MI

def model(v, rec, style):
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True); A = v['A']; NX, NZ = A.shape; L = np.pad(v['L'], 1)[:, :, ::-1]; K = np.pad(v['K'], ((1, 1), (1, 1), (1, 1), (0, 0)))[:, :, ::-1]
    i, j = np.argwhere(A).T; cx = (i.min() + i.max() + 1) / 2; low = NZ - 1 - np.argwhere(v['L'] > 0)[:, 2].max(); s = rec.get('height', 2.) / (np.ptp(np.argwhere(v['L'] > 0)[:, 2]) + 1)
    pal, inv = np.unique(K[L > 0], axis=0, return_inverse=True); idx = np.zeros(L.shape, int); idx[L > 0] = inv.ravel(); n = len(pal); W = max(4, 2 ** math.ceil(math.log2(math.ceil(math.sqrt(n)))))
    px = np.zeros((W, W, 4), 'f4'); px[:, :, 3] = 1; px[np.arange(n) // W, np.arange(n) % W, :3] = pal / 255
    img = bpy.data.images.new('Palette', W, W); img.pixels.foreach_set(px.ravel()); img.file_format = 'PNG'; img.pack(); objs = []
    for q, p in enumerate(v['parts'], 1):
        if not (L == q).any(): continue
        V, F, MI = (blocks if style == 'block' else plain)(L, q); V = (np.array(V, float) - [1 + cx, 1 + v['Y'] + .5, 1 + low]) * s
        me = bpy.data.meshes.new(p['name']); me.from_pydata(V.tolist(), [], F); uv = me.uv_layers.new(name='Palette'); k = np.repeat([idx[c] for c in MI], [len(f) for f in F])
        uv.data.foreach_set('uv', np.stack([(k % W + .5) / W, (k // W + .5) / W], 1).astype('f4').ravel()); me.shade_flat()
        if me.validate(): print('注意: 直された面がある', p['name'])
        m = bpy.data.materials.new(p['name']); m.use_nodes = True; t = m.node_tree; b = next(x for x in t.nodes if x.type == 'BSDF_PRINCIPLED'); x = t.nodes.new('ShaderNodeTexImage'); x.image = img; x.interpolation = 'Closest'
        t.links.new(x.outputs[0], b.inputs['Base Color']); b.inputs['Roughness'].default_value = p.get('rough', .6); b.inputs['Specular IOR Level'].default_value = .25; me.materials.append(m)
        o = bpy.data.objects.new(p['name'], me); bpy.context.scene.collection.objects.link(o); objs.append(o)
    return objs, dict(s=s, cx=cx, low=low, W=W, pal=pal)

def check_glb(path, v, g, style):
    """書き出した glb を読み直し、正面から1マスずつ光線を当てて色を確かめる。"""
    import bpy, bmesh
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=path); new = [o for o in bpy.data.objects if o not in old]; T = []; opened = 0; ng = []
    for o in new:
        if o.type != 'MESH': continue
        bm = bmesh.new(); bm.from_mesh(o.data); bm.transform(o.matrix_world); uv = bm.loops.layers.uv.active; bm.faces.ensure_lookup_table(); T.append((BVHTree.FromBMesh(bm), [tuple(f.loops[0][uv].uv) for f in bm.faces]))
        if style == 'block': bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=g['s'] * 1e-3); opened += sum(not e.is_manifold for e in bm.edges)
        bm.free()
    A, C = v['A'], v['C']; NZ = A.shape[1]; bad = []
    for i, j in np.argwhere(np.ones_like(A)):
        p = Vector(((i + .5 - g['cx']) * g['s'], -1e3 * g['s'], (NZ - 1 - j + .5 - g['low']) * g['s'])); h = [(r[3], u[r[2]]) for t, u in T if (r := t.ray_cast(p, Vector((0, 1, 0))))[0]]; c = None
        if h: a, b = min(h)[1]; W = g['W']; c = g['pal'][int(b * W) * W + int(a * W)]
        if (c is not None) != A[i, j] or (c is not None and (c != C[i, j]).any()): bad.append([int(i), int(j)])
    for o in new: bpy.data.objects.remove(o)
    print('合格' if not bad else '不合格', f'glb の正面の色  違うマス {len(bad)}', bad[:8] or ''); ng += ['glb の正面'] * bool(bad)
    if style == 'block': print('合格' if not opened else '不合格', f'glb の開いた辺  {opened}'); ng += ['開いた辺'] * bool(opened)
    return ng

# ---------- 4. 描く ----------
VIEWS = (('front', 0, 0), ('45', 45, .25), ('side', 90, .1), ('back', 180, .1), ('back 45', 135, .25), ('left', -90, .1), ('top 45', -40, 1.1), ('bottom 45', 35, -.7))
def render(objs, out, res, samples):
    import bpy
    from mathutils import Vector
    sc = bpy.context.scene; q = np.array([o.matrix_world @ x.co for o in objs for x in o.data.vertices]); lo, hi = q.min(0), q.max(0); mid = Vector((lo + hi) / 2); h = float(np.linalg.norm(hi - lo)); link = sc.collection.objects.link; fs = []
    w = bpy.data.worlds.new('World'); sc.world = w; w.use_nodes = True; b = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); b.inputs[0].default_value = (1, 1, 1, 1); b.inputs[1].default_value = .45
    for n, e, s, p in (('Key', 190, 6, (1.6, -2.8, 2.6)), ('Fill', 90, 9, (-2.6, -2.2, .8)), ('Rim', 130, 5, (-1.2, 2.6, 2.2))):
        l = bpy.data.lights.new(n, 'AREA'); l.shape = 'DISK'; l.energy = e * h * h * .55; l.size = s * h * .5; o = bpy.data.objects.new(n, l); link(o); o.location = mid + Vector(p) * h; o.rotation_euler = (mid - o.location).to_track_quat('-Z', 'Y').to_euler()
    c = bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera')); link(c); sc.camera = c; c.data.type = 'ORTHO'; c.data.ortho_scale = h * 1.02; c.data.clip_end = h * 20
    sc.render.engine = 'CYCLES'; sc.cycles.samples = samples; sc.cycles.use_denoising = True; sc.render.film_transparent = True; sc.view_settings.view_transform = 'Standard'; sc.render.resolution_x = sc.render.resolution_y = res
    for n, a, el in VIEWS:
        a = math.radians(a); c.location = mid + Vector((math.sin(a), -math.cos(a), el)) * h * 5; c.rotation_euler = (mid - c.location).to_track_quat('-Z', 'Y').to_euler(); sc.render.filepath = os.path.abspath(f'{out}/view_{n.replace(" ", "_")}.png'); bpy.ops.render.render(write_still=True); fs.append((n, sc.render.filepath))
    S = Image.new('RGB', (4 * res, 2 * (res + 28)), '#eeeae4'); d = ImageDraw.Draw(S)
    for k, (n, f) in enumerate(fs): a = Image.open(f).convert('RGBA'); x, y = k % 4 * res, k // 4 * (res + 28); S.paste(a, (x, y + 28), a); d.text((x + 10, y + 6), n, fill='#333', font=ImageFont.load_default(18))
    S.save(f'{out}/sheet.png')
def number(png, out):
    """列・行の番号つきの図。レシピを書くときに見る。"""
    a = Image.open(png).convert('RGBA'); s = max(14, min(28, 1500 // max(a.size))); m = 34; W, H = a.width * s, a.height * s; b = Image.new('RGB', (W + m, H + m), '#dfe6ee'); x = a.resize((W, H), 0); b.paste(x, (m, m), x); d = ImageDraw.Draw(b); f = ImageFont.load_default(11)
    for i in range(a.width + 1): d.line((m + i * s, m, m + i * s, m + H), fill='#ff3fa4' if i % 5 == 0 else '#9aa4b0')
    for j in range(a.height + 1): d.line((m, m + j * s, m + W, m + j * s), fill='#ff3fa4' if j % 5 == 0 else '#9aa4b0')
    for i in range(0, a.width, 1 if s > 16 else 5): d.text((m + i * s + 2, 16), str(i), fill='#222', font=f)
    for j in range(a.height): d.text((8, m + j * s + 1), str(j), fill='#222', font=f)
    b.save(out); q = np.array(a).reshape(-1, 4); q = q[q[:, 3] >= 128][:, :3]; u, n = np.unique(q, axis=0, return_counts=True); print('大きさ', a.size, '色', len(u))
    for k in np.argsort(-n)[:40]: print(' ', hexa(u[k]), int(n[k]))
    v = np.array(a).transpose(1, 0, 2); A = v[:, :, 3] >= 128; C = v[:, :, :3].astype(int); R = regions(A, C); T = []
    for k in range(1, R.max() + 1): q = np.argwhere(R == k); T.append(dict(region=k, color=hexa(C[tuple(q[0])]), マス=len(q), rect=[*q.min(0).tolist(), *q.max(0).tolist()], 縁=bool((edge(A) & (R == k)).any())))
    json.dump(T, open(os.path.splitext(out)[0] + '.json', 'w'), ensure_ascii=False); print('色の島', len(T), '(2マス以上を大きい順に)')
    for t in sorted(T, key=lambda t: -t['マス'])[:40]:
        if t['マス'] > 1: print(f"  region {t['region']} {t['color']} {t['マス']}マス 範囲{t['rect']}{' 縁' if t['縁'] else ''}")

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('sprite'); ap.add_argument('--recipe'); ap.add_argument('--out', required=True); ap.add_argument('--style', choices=('block', 'plain'), default='block', help='block=溝のあるブロック, plain=軽い形')
    ap.add_argument('--map', action='store_true', help='番号つきの図と色の一覧だけを出す'); ap.add_argument('--res', type=int, default=420); ap.add_argument('--samples', type=int, default=12); ap.add_argument('--no-fix', action='store_true', help='測るだけで補正しない'); ap.add_argument('--measure', action='store_true', help='測定と補正だけ行い、Blender を動かさない'); ap.add_argument('--max-mb', type=float, default=10., help='glb の上限。超えたら軽い形に切り替える'); a = ap.parse_args()
    if os.path.exists(f'{a.out}/model.blend'): die(f'{a.out} にはもうモデルがある。新しいフォルダ名にする')
    os.makedirs(a.out, exist_ok=True)
    if a.map: number(a.sprite, f'{a.out}/map.png'); print('次に見る:', f'{a.out}/map.png'); return
    rec = json.load(open(a.recipe, encoding='utf-8')) if a.recipe else {}; v, rec, ng, rep = tune(a.sprite, rec, not a.no_fix)
    json.dump(rec, open(f'{a.out}/recipe_used.json', 'w'), ensure_ascii=False, indent=1); num = lambda x: x.item() if hasattr(x, 'item') else str(x)
    save = lambda: json.dump(dict(rep, 判定='不合格' if ng else '合格', 不合格=ng), open(f'{a.out}/report.json', 'w'), ensure_ascii=False, indent=1, default=num)
    save()
    if a.measure: print('判定:', '不合格 ' + '・'.join(ng) if ng else '合格(形にする前)'); sys.exit(1 if ng else 0)
    import bpy
    p = os.path.abspath(f'{a.out}/model'); style = a.style
    while True:
        objs, g = model(v, rec, style)
        for o in objs: o.select_set(True)
        bpy.ops.export_scene.gltf(filepath=p + '.glb', export_format='GLB', use_selection=True); mb = os.path.getsize(p + '.glb') / 1e6
        if mb <= a.max_mb or style == 'plain': break
        print(f'補正 glb {mb:.1f} MB が上限 {a.max_mb} MB を超えたので、溝のない軽い形にする'); style = 'plain'
    for o in objs: print('部品', o.name, '面', len(o.data.polygons))
    ng += check_glb(p + '.glb', v, g, style); render(objs, a.out, a.res, a.samples); bpy.ops.wm.save_as_mainfile(filepath=p + '.blend'); rep.update(形=style, glb_MB=round(mb, 2)); save(); print(f'形 {style}、glb {mb:.1f} MB')
    print('判定:', '不合格 ' + '・'.join(ng) if ng else '合格', '| 次に見る:', f'{a.out}/sheet.png'); sys.exit(1 if ng else 0)
if __name__ == '__main__': main()
