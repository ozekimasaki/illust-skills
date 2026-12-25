"""tune: gate と同じ物差しで測り、数値で決められるずれを自動で補正して、測り直す。元のモデルは変えない。
  python3 tune.py v1/model.blend character.png --out v2
出力: v2/model.blend, model.glb, fixes.json(当てた補正。build の save の直前で k.apply_fixes(fr, 'v2/fixes.json') とすると再現できる), tune.json(前後の値と、残った不合格)
1つ当てるたびに測り直し、目当ての項目がよくなり、ほかの項目を不合格にしないときだけ採用する。終了コード 0=測った項目は全部合格 1=残りあり。最終の判定は gate.py で行う"""
import argparse, json, os, shutil, sys, tempfile
import numpy as np, bpy, i2bkit as k, gate as G
from mathutils import Vector

ok = lambda n, v: v >= G.LIMITS[n][1] if G.LIMITS[n][0] == '>=' else v <= G.LIMITS[n][1]
better = lambda n, a, b: a > b + 1e-9 if G.LIMITS[n][0] == '>=' else a < b - 1e-9
HAND = {'穴': 'cut_flat / fuse で閉じ直す', '非多様体': 'fuse で作り直す(voxel を細かく)', '自己交差': 'tube の r を細く、inflate の thick を薄く', '折れ目': 'blob / puff の smooth を増やす', '材質なし': 'paint で材質を付ける',
        '輪郭の一致': 'compare の赤と青を見て部品の寸法を直す', '輪郭ずれ平均': 'compare の赤と青を見て部品の寸法を直す', '輪郭ずれ最大': '出た画素の所の部品を直す', '色の場所': '表面に刷った絵柄は、print_front に渡す多角形を直す', '離れた部品': '付け先を join で宣言する'}

def split(s, sep='×'): return [tuple(x.split(':')[0].split(sep)) for x in s.split(', ') if x]
def family(a, stop=None):
    """a と、a に付いている a より小さい部品(一緒に動かす)"""
    J = {}; out = {a}; todo = [a]
    for o in bpy.data.objects:
        for b in json.loads(o.get('joins', '[]')): J.setdefault(o.name, set()).add(b); J.setdefault(b, set()).add(o.name)
    while todo:
        for b in J.get(todo.pop(), ()):
            if b in bpy.data.objects and b not in out and b != stop and size(b) < size(a): out.add(b); todo.append(b)
    return sorted(out)
def groups(allp):
    """動かすまとまりの候補: 全部、1つずつ、つなぎ目を1か所切ったときの両側(頭ごと・腕ごと など)"""
    E = [(o.name, b) for o in bpy.data.objects for b in json.loads(o.get('joins', '[]')) if b in allp and o.name in allp]; out = [sorted(allp)] + [family(a) for a in sorted(allp, key=size)[-12:]] + [[a] for a in sorted(allp, key=size)[-6:]]
    for cut in sorted(E, key=lambda e: -min(map(size, e)))[:12]:
        for a in cut:
            q = {a}; todo = [a]
            while todo:
                n = todo.pop()
                for e in E:
                    if e != cut and n in e:
                        m = e[1] if e[0] == n else e[0]
                        if m not in q: q.add(m); todo.append(m)
            out.append(sorted(q))
    return [list(t) for t in dict.fromkeys(map(tuple, out))]
def gap(a, b, H):
    """a を奥行き方向に動かして b に届くまでの量。届かない向きなら None"""
    t = k._tree(bpy.data.objects[b]); v = k.coords(bpy.data.objects[a]); v = v[:: max(1, len(v) // 1500)]; best = None
    for s in (1, -1):
        for p in v:
            h = t.ray_cast(Vector(p), Vector((0, s, 0)), H)
            if h[0] and (best is None or h[3] < abs(best)): best = s * h[3]
    return best
def size(n): return float(np.prod(np.ptp(k.coords(bpy.data.objects[n]), axis=0)))

def propose(n, v, where, fr, isles):
    """不合格の項目 n に当てる補正の候補を、よさそうな順に返す"""
    H = fr.height; O = bpy.data.objects; allp = [o.name for o in O if o.type == 'MESH' and o.name != 'Floor']; F = []
    if n == '接地': F.append(dict(op='shift', parts=allp, by=[0, 0, -float(min(k.coords(O[x])[:, 2].min() for x in allp))]))
    elif n == '裏返り': F.append(dict(op='flip', parts=where.split(', ')))
    elif n in ('外れた接続', '線の端', '離れた部品'):
        P = split(where, '→' if n == '線の端' else '×')
        if n == '離れた部品': P = [(a, b) for (a,) in P if a in O for b in json.loads(O[a].get('joins', '[]')) + [o.name for o in O if a in json.loads(o.get('joins', '[]'))]]
        for a, b in P:
            if a not in O or b not in O: continue
            if n != '線の端' and size(a) > size(b): a, b = b, a
            g = gap(a, b, H)
            if g is not None: F += [dict(op='shift', parts=family(a, b), by=[0, float(g + np.sign(g) * s * H), 0]) for s in (.02, .04)]
            c = k._tree(O[b]).find_nearest(Vector(k.coords(O[a]).mean(0)))[0]
            if c: d = np.array(c) - k.coords(O[a]).mean(0); e = np.ptp(k.coords(O[a]), axis=0).min() / 2; L = np.linalg.norm(d); F.append(dict(op='shift', parts=family(a, b), by=[float(x) for x in d * max(0, L - e * .8) / max(L, 1e-9)]))
    elif n in ('予定外の食い込み', '面の重なり'):
        for p in split(where):
            if len(p) < 2: continue
            a, b = sorted(p, key=size); s = np.sign((k.coords(O[a]).mean(0) - k.coords(O[b]).mean(0))[1]) or -1; F += [dict(op='shift', parts=family(a, b), by=[0, float(s * m * H), 0]) for m in ((.002, .005) if n == '面の重なり' else (.01, .02, .04, .08))]
    elif n == '厚み' and where in O: F.append(dict(op='depth', parts=[where], by=round(float(G.LIMITS[n][1] * 1.1 / v), 3)))
    elif n.startswith('輪郭'):
        A = fr.mask; iou = lambda: (lambda B: (A & B).sum() / (A | B).sum())(k.silhouette(fr, [O[x] for x in allp])); base = iou(); T = []
        for f in groups(allp):                          # 1つの部品のずれなら、動かす量を測って出す
            d = np.zeros(3); now = base
            for st in (.03, .01, .003):
                for _ in range(6):
                    R = []
                    for e in ((st, 0, 0), (-st, 0, 0), (0, 0, st), (0, 0, -st)): m = np.array(e) * H; [k.shift(O[x], m) for x in f]; R.append((iou(), m)); [k.shift(O[x], -m) for x in f]
                    b, m = max(R, key=lambda t: t[0])
                    if b <= now + 1e-5: break
                    [k.shift(O[x], m) for x in f]; d += m; now = b
            [k.shift(O[x], -d) for x in f]
            if now > base + .002: T.append((now, dict(op='shift', parts=f, by=[round(float(x), 5) for x in d])))
        F += [f for _, f in sorted(T, key=lambda t: (-round(t[0], 3), -len(t[1]['parts'])))[:4]] + [dict(op='fit_front', parts=allp)]
    elif n == '色の場所':
        T = {x: k._tree(O[x]) for x in allp}
        for q, h, t, x, z, s in sorted(isles):
            if t != '3Dだけにある' or q >= G.LIMITS[n][1]: continue
            hit = [(r[3], a) for a, e in T.items() if (r := e.ray_cast(Vector((x, -10 * H, z)), Vector((0, 1, 0))))[0]]; C = [(np.hypot(X - x, Z - z), X, Z) for p, g, u, X, Z, m in isles if u == '3Dに無い' and g == h and p < G.LIMITS[n][1] and .4 < m / s < 2.5]
            if hit and C and size(min(hit)[1]) < .1 * max(map(size, allp)): _, X, Z = min(C); a = min(hit)[1]; F += [dict(op='shift', parts=[a], by=[float(X - x), 0, float(Z - z)])]
    elif n == '白飛び': F += [dict(op='exposure', by=b) for b in (-.25, -.5, -1., -1.75)]
    return F

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument('model'); ap.add_argument('image'); ap.add_argument('--out', required=True); ap.add_argument('--rounds', type=int, default=30); ap.add_argument('--stage', choices=('base', 'face', 'final'), default='final'); a = ap.parse_args()
    if os.path.exists(f'{a.out}/model.blend'): sys.exit(f'すでにある: {a.out}/model.blend 。新しいフォルダ名にする')
    tmp = tempfile.mkdtemp(); st = G.STAGE[a.stage]; files = iter(f'{tmp}/{i}.blend' for i in range(10 ** 6))
    def store(): p = next(files); bpy.ops.wm.save_as_mainfile(filepath=p, copy=True); return p
    def measure(p, st):
        """途中の版 p を開いて測る。測った後は p を開き直した状態に戻す"""
        val, at, no = {}, {}, []; R = lambda n, v, w='': (val.__setitem__(n, float(v)), at.__setitem__(n, str(w))); args, O = G.load(p); fr = k.Frame(a.image, **args); g = None
        def run(f, *x):
            try: return f(*x)
            except Exception as e: no.append(f'{f.__name__}: {e}')
        def light(): G.look(fr, O, fit=False); return G.shot(f'{tmp}/l.png', 1000, 16)
        run(G.check_front, fr, O, R); run(G.check_mesh, fr, O, R); G.ISLES.clear(); b = run(light) if st == 2 else None
        if st: g = run(G.flat, fr, O, f'{tmp}/f.png', 1000); run(G.check_color, fr, O, R, g) if g is not None else None
        if b is not None and g is not None: q = g[..., 3] > 200; R('白飛び', ((b[..., :3].min(2) >= 252) & q).sum() / q.sum())
        isles = list(G.ISLES); G.load(p); return val, at, no, isles, fr
    G.load(a.model); cur = store(); ph = 0; val, at, no, isles, fr = measure(cur, ph); first = dict(val); used, log, seen = [], [], set()
    for _ in range(a.rounds):                                           # 形 → 色 → 光 の順。前の段で直せる物が無くなったら次を測る
        pick = None
        for n in [n for n in G.LIMITS if n in val and not ok(n, val[n])]:
            for f in propose(n, val[n], at[n], fr, isles):
                key = json.dumps([n, f], sort_keys=True)
                if key not in seen: seen.add(key); pick = n, f; break
            if pick: break
        if not pick:
            if ph == st: break
            ph += 1; val, at, no, isles, fr = measure(cur, ph); [first.setdefault(n, v) for n, v in val.items()]; continue
        n, f = pick
        try: k.apply_fix(fr, f); p = store(); new = measure(p, ph); worse = [m for m in val if m != n and ok(m, val[m]) and not ok(m, new[0].get(m, np.nan))]; good = better(n, new[0][n], val[n]) and not worse
        except (Exception, SystemExit) as e: good = False; worse = [str(e)]; new = None
        say = json.dumps(f, ensure_ascii=False); print('補正' if good else '見送り', n, round(val[n], 4), '→', round(new[0][n], 4) if new else '-', say[:150], '' if good else f"({'悪くなる: ' + '、'.join(worse) if worse else 'よくならない'})", flush=True)
        log.append(dict(項目=n, 補正=f, 採用=bool(good), 前=val[n], 後=new[0][n] if new else None, 悪くなる項目=worse))
        if good: cur = p; used.append(f); val, at, no, isles, fr = new
        else: G.load(cur)
    left = [n for n in val if not ok(n, val[n])]; print()
    for n in val: print('合格' if ok(n, val[n]) else '不合格', n, round(first.get(n, np.nan), 5), '→', round(val[n], 5), f'(基準 {G.LIMITS[n][0]} {G.LIMITS[n][1]})', '' if ok(n, val[n]) else f"{at[n]} | 手で直す所: {HAND.get(n, '')}")
    G.load(cur); k.save(a.out, 'model', fr); json.dump(used, open(f'{a.out}/fixes.json', 'w'), ensure_ascii=False, indent=1); json.dump(dict(最初=first, 最後=val, 場所={n: at[n] for n in left}, 記録=log, 測れなかった=no), open(f'{a.out}/tune.json', 'w'), ensure_ascii=False, indent=1); shutil.rmtree(tmp)
    print('補正', len(used), '件 | 残り:', '・'.join(left) or 'なし', *no, '| 次は gate.py で', f'{a.out}/model.blend', 'を判定する'); sys.stdout.flush(); sys.exit(1 if left or no else 0)
if __name__ == '__main__': main()
