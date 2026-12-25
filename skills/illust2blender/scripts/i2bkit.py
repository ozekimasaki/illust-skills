"""i2bkit: イラスト1枚と見比べながら Blender モデルを作る道具。Z が上、-Y が正面。
必要: pip install "bpy==5.3.*" numpy scipy scikit-image pillow（Blender 本体で使うなら bpy 以外をその Python に入れる）"""
import json, math, os
import numpy as np, bpy, bmesh
from mathutils import Euler, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import delaunay_2d_cdt
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.interpolate import PchipInterpolator
from scipy.spatial import cKDTree
from skimage import measure
from skimage.morphology import medial_axis, skeletonize

def rgb(h): return np.array([int(h.lstrip('#')[i:i+2], 16) for i in (0, 2, 4)])
def linear(h):
    c = rgb(h) / 255; return tuple(np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)) + (1.0,)

# ---------- 1. イラストを読む・測る ----------
def close_pin(m, frac=.001):
    """境目のぼけなどで空いた小さな穴だけを埋める（腕と胴のすき間のような本物の穴は残す）"""
    lab, n = ndimage.label(~m); return m | (np.bincount(lab.ravel())[lab] < m.sum() * frac) if n else m
class Frame:
    """イラストの画素と 3D 座標の対応。height=キャラの高さ(3D)。ignore=影など輪郭から外す色。bg_tol=背景抜きの許し幅（黒背景に黒い線なら小さく）。
    skip=[画素の多角形] 動きの線など、立体にせず測りもしない所。line=[(#hex, 太さpx, 範囲 (x0,y0,x1,y1) か None)] 立体にも印刷にもしない輪郭線。shade=[(#影の色, #元の色)] 絵に描かれた影。印刷せず、光にまかせる。holes=[(x,y)] 線に囲まれた所から見えている背景。候補は表示される。"""
    def __init__(self, path, height=3.0, ignore=(), tol=18, cx=None, bg_tol=None, skip=(), line=(), shade=(), holes=()):
        self.args = dict(height=height, ignore=list(ignore), tol=tol, cx=cx, bg_tol=bg_tol, skip=[[list(map(float, p)) for p in q] for q in skip], line=[list(x) for x in line], shade=[list(x) for x in shade], holes=[list(x) for x in holes])
        im = Image.open(path).convert('RGBA'); self.img = np.array(im).astype(int); self.H, self.W = self.img.shape[:2]
        a = self.img[..., 3]
        if (a < 128).mean() > .02: m = a > 128                                  # 透過 PNG
        else:                                                                   # 無地の背景: 外周とつながる背景色だけ抜く
            c = self.img[[0, 0, -1, -1], [0, -1, 0, -1], :3]; bg = np.median(c, 0)
            lab, _ = ndimage.label(np.abs(self.img[..., :3] - bg).max(2) <= (bg_tol or tol))
            edge = np.unique(np.r_[lab[0], lab[-1], lab[:, 0], lab[:, -1]]); edge = np.r_[edge, [lab[int(y), int(x)] for x, y in holes]]; m = ~np.isin(lab, edge[edge > 0])
            n = np.bincount(lab.ravel()); c = [i for i in range(1, len(n)) if i not in edge and n[i] > .0003 * m.sum()]
            for i, (y, x) in zip(c, ndimage.center_of_mass(lab > 0, lab, c)): print(f'  背景と同じ色の囲まれた所: 中心 ({x:.0f}, {y:.0f}) {n[i]}px 。背景なら holes に中の1点を足す')
        for h in ignore: m &= np.abs(self.img[..., :3] - rgb(h)).max(2) > tol
        self.skip = self.area(*skip); m = ndimage.binary_opening(m & ~self.skip, iterations=2); lab, n = ndimage.label(m)
        if n == 0: raise SystemExit('キャラを背景から分けられない。背景を透過した画像が必要')
        size = np.bincount(lab.ravel())[1:]; self.mask = close_pin(np.isin(lab, np.nonzero(size > size.max() * .002)[0] + 1))
        ys, xs = np.nonzero(self.mask); self.K = (ys.max() - ys.min() + 1) / height
        self.GY = ys.max() + 1; self.GX = (xs.min() + xs.max()) / 2 if cx is None else cx; self.height = height
    def flat(self):
        """描かれた影を元の色に戻したイラスト"""
        a = self.img[..., :3].copy()
        for h, b in self.args['shade']: a[np.abs(a - rgb(h)).max(2) <= 18] = rgb(b)
        return a
    def area(self, *polys):
        """画素の多角形で囲んだ範囲"""
        im = Image.new('1', (self.W, self.H)); d = ImageDraw.Draw(im); [d.polygon([tuple(p) for p in q], fill=1) for q in polys]; return np.array(im)
    def lines(self):
        """line で指定した輪郭線の範囲。同じ色でも太い所（黒い目など）は残す。"""
        L = np.zeros((self.H, self.W), bool)
        for h, w, box in self.args['line']:
            m = np.abs(self.img[..., :3] - rgb(h)).max(2) <= 40
            if box: k = np.zeros_like(m); k[box[1]:box[3], box[0]:box[2]] = True; m &= k
            m &= self.mask; q, n = ndimage.label(ndimage.binary_opening(m, iterations=int(w // 2 + 1))); solid = np.isin(q, np.nonzero(np.bincount(q.ravel()) >= (3 * w) ** 2)[0]) & (q > 0)
            L |= m & ~ndimage.binary_dilation(solid, iterations=2)
        return L
    def points(self, mask):
        """線のマスクを、溝（crease）に使う 3D の点にする"""
        y, x = np.nonzero(skeletonize(mask)); return np.c_[self.world(x, y)]
    def world(self, px, py): return (px - self.GX) / self.K, (self.GY - py) / self.K
    def pixel(self, x, z): return x * self.K + self.GX, self.GY - z * self.K
    def size(self, px): return px / self.K
    def color_mask(self, *hexes, tol=18, box=None, vs=()):
        """指定色の範囲。box=(x0,y0,x1,y1) 画素で切る。vs=隣り合う色を渡すと、境目のぼけを半分ずつ分ける（細い線・小さい絵向き）。"""
        m = np.zeros((self.H, self.W), bool)
        for h in hexes: m |= np.abs(self.img[..., :3] - rgb(h)).max(2) <= tol
        if vs: dist = lambda h: np.linalg.norm(self.img[..., :3] - rgb(h), axis=2); m = np.min([dist(h) for h in hexes], 0) < np.min([dist(h) for h in vs], 0)
        m &= self.mask
        if box: k = np.zeros_like(m); k[box[1]:box[3], box[0]:box[2]] = True; m &= k
        return m if vs else ndimage.binary_opening(m)
    def parts(self, mask, min_px=60, fill=True, eps=.3, grow=0, soft=1.):
        """マスクを島ごとに [(3D座標の輪郭, 情報)] で返す。大きい順。grow=輪郭線の太さの半分だけ広げる画素。soft=縁のぎざぎざをならす幅。左右は反転で済ませず別々に使う。"""
        lab, n = ndimage.label(mask); out = []
        for i in range(1, n + 1):
            m = lab == i; area = int(m.sum())
            if area < min_px: continue
            if fill: m = ndimage.binary_fill_holes(m)
            if grow: m = ndimage.binary_dilation(m, iterations=grow)
            c = max(measure.find_contours(ndimage.gaussian_filter(np.pad(m, 4).astype(float), soft), .5) or measure.find_contours(np.pad(m, 4).astype(float), .5), key=len) - 4
            c = measure.approximate_polygon(c, eps)[:-1]; ys, xs = np.nonzero(m); x, z = self.world(xs.mean(), ys.mean())
            out.append(([self.world(p[1], p[0]) for p in c],
                        dict(area=area, center=(round(float(x), 3), round(float(z), 3)), w=round(float(self.size(np.ptp(xs) + 1)), 3), h=round(float(self.size(np.ptp(ys) + 1)), 3))))
        return sorted(out, key=lambda t: -t[1]['area'])
    def widths(self, n=16):
        """高さごとの輪郭の区間（3D座標）。胴や頭の寸法はこの表から決め、目分量にしない。"""
        rows = []
        for z in np.linspace(self.height * .98, self.height * .02, n):
            r = self.mask[min(int(self.pixel(0, z)[1]), self.H - 1)]; d = np.flatnonzero(np.diff(np.r_[0, r.astype(int), 0]))
            rows.append((round(float(z), 3), [tuple(round(float((v - self.GX) / self.K), 3) for v in p) for p in d.reshape(-1, 2)]))
        return rows

def palette(path, n=10):
    """よく使われている色 [(#hex, 割合)]。"""
    a = np.array(Image.open(path).convert('RGBA')).reshape(-1, 4); return palette_of(a[a[:, 3] > 200][:, :3], n)
def palette_of(a, n):
    a = np.asarray(a).astype(int); u, c = np.unique(a // 8 * 8 + 4, axis=0, return_counts=True); out = []
    for i in np.argsort(-c):
        if all(np.abs(u[i] - p).max() > 20 for p, _ in out): out.append((u[i], c[i] / len(a)))
        if len(out) == n: break
    near = lambda p: np.median(a[np.abs(a - p).max(1) <= 8], 0).astype(int)
    return [('#%02x%02x%02x' % tuple(near(p)), round(float(f), 4)) for p, f in out]

# ---------- 2. 形を作る ----------
def reset(): bpy.ops.wm.read_factory_settings(use_empty=True)
def link(o): bpy.context.scene.collection.objects.link(o); return o
def _mesh(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(map(int, f)) for f in F]); me.validate()
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    me.shade_smooth(); return link(bpy.data.objects.new(name, me))
def _tree(o): return BVHTree.FromPolygons([v.co for v in o.data.vertices], [p.vertices for p in o.data.polygons])
def coords(o):
    v = np.empty(len(o.data.vertices) * 3); o.data.vertices.foreach_get('co', v); return v.reshape(-1, 3)
def set_coords(o, v): o.data.vertices.foreach_set('co', np.asarray(v).ravel()); o.data.update()

def blob(name, elems, voxel=.015, smooth=12):
    """だ円体 [(中心, 半径xyz, 回転度xyz か None)] を1つのなめらかなメッシュに合体。"""
    bm = bmesh.new()
    for c, r, rot in elems:
        g = bmesh.ops.create_uvsphere(bm, u_segments=48, v_segments=24, radius=1)['verts']
        R = Euler([math.radians(a) for a in (rot or (0, 0, 0))]).to_matrix()
        for v in g: v.co = R @ Vector([a * b for a, b in zip(v.co, r)]) + Vector(c)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free(); o = link(bpy.data.objects.new(name, me)); return fuse(name, [o], voxel, smooth)

def fuse(name, objs, voxel=.015, smooth=12):
    """重なった部品を1つの閉じた面にする（ボクセル合体＋体積を保つならし）。面が消えるので色や UV は合体の後に付ける。"""
    bm = bmesh.new()
    for o in objs: bm.from_mesh(o.data)
    me = bpy.data.meshes.new(name); bm.to_mesh(me); bm.free()
    for o in objs: bpy.data.objects.remove(o)
    o = link(bpy.data.objects.new(name, me)); m = o.modifiers.new('r', 'REMESH'); m.mode = 'VOXEL'; m.voxel_size = voxel
    if smooth: s = o.modifiers.new('s', 'LAPLACIANSMOOTH'); s.iterations = smooth; s.lambda_factor = .8; s.use_volume_preserve = True
    new = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    o.modifiers.clear(); o.data = new; bpy.data.meshes.remove(me); new.name = o.name = name
    bm = bmesh.new(); bm.from_mesh(new); bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=voxel * .05); bm.to_mesh(new); bm.free(); new.shade_smooth(); return o

def puff(name, fr, area, depth=.8, y=0., voxel=.015, smooth=12):
    """囲んだ範囲にぴったり収まる、丸い立体。正面の形が最初から合うので、丸みのある部品の土台に使う。
    area=マスクか、[画素の多角形]（絵の外や、ほかの部品に隠れた所まで広げてよい）。depth=太さに対する奥行き。y=前後の位置（数か、y(x, z) の関数）。"""
    if isinstance(area, np.ndarray): m, x0, y0 = area, 0, 0
    else:
        a = np.vstack([np.array(q, float) for q in area]); x0, y0 = np.floor(a.min(0)).astype(int) - 2; w, h = np.ceil(np.ptp(a, axis=0)).astype(int) + 5
        im = Image.new('1', (int(w), int(h))); d = ImageDraw.Draw(im); [d.polygon([(p[0] - x0, p[1] - y0) for p in q], fill=1) for q in area]; m = np.array(im)
    f = max(1, int(voxel * fr.K / 3)); m = np.pad(m, 2 * f)[::f, ::f]; sk, dist = medial_axis(m, return_distance=True); c = np.argwhere(sk) * f - 2 * f; r = fr.size(dist[sk] * f)
    cx, cz = fr.world(c[:, 1] + x0 + f / 2, c[:, 0] + y0 + f / 2); pad = 3 * voxel; gx = np.arange((cx - r).min() - pad, (cx + r).max() + pad, voxel); gz = np.arange((cz - r).min() - pad, (cz + r).max() + pad, voxel)
    X, Z = np.meshgrid(gx, gz, indexing='ij'); q = np.c_[X.ravel(), Z.ravel()]; F = np.concatenate([(r ** 2 - (a[:, :1] - cx) ** 2 - (a[:, 1:] - cz) ** 2).max(1) for a in np.array_split(q, len(q) // 4000 + 1)]).reshape(X.shape)
    Y = y(X, Z) if callable(y) else np.full_like(X, y); D = r.max() * depth + pad; gy = np.arange(Y[F > 0].min() - D, Y[F > 0].max() + D, voxel)
    V, T, _, _ = measure.marching_cubes(F[:, None, :] - ((gy[None, :, None] - Y[:, None, :]) / depth) ** 2, 0); V = V * voxel + [gx[0], gy[0], gz[0]]
    return fuse(name, [_mesh(name, V, T)], voxel, smooth)

def lathe(name, profile, at, axis, seg=64):
    """回転体（筒・円すい・球・輪・ボタンなど）。profile=[(半径, 軸方向の位置)] を端から順に。両端は閉じる。"""
    Q = Vector(axis).to_track_quat('Z', 'Y').to_matrix(); a = np.linspace(0, 2 * np.pi, seg, endpoint=False); n = len(profile)
    k = np.arange(n * seg).reshape(n, seg)
    V = [Q @ Vector((max(r, 1e-4) * np.cos(t), max(r, 1e-4) * np.sin(t), h)) + Vector(at) for r, h in profile for t in a]
    o = _mesh(name, V, [(k[i, j], k[i, (j+1) % seg], k[i+1, (j+1) % seg], k[i+1, j]) for i in range(n - 1) for j in range(seg)] + [tuple(k[0]), tuple(k[-1])])
    bm = bmesh.new(); bm.from_mesh(o.data)
    for e in bm.edges: e.smooth = e.calc_face_angle(0) < math.radians(35)                   # 段の角はくっきり
    bm.to_mesh(o.data); bm.free(); return o

def strands(o, n=13, depth=.05, tip=.08, seed=1):
    """かたまりに、上から下へ流れる束の溝を付け、下端を束ごとにとがらせる。髪・毛並み・わらなど、絵に無い面の情報量を足すとき用（推定と記録する）。"""
    v = coords(o); lo, hi = v.min(0), v.max(0); c = (lo + hi) / 2; a = np.arctan2(v[:, 1] - c[1], v[:, 0] - c[0]) / (2 * np.pi) % 1; q = np.random.default_rng(seed); w = q.uniform(.7, 1.3, n); e = np.r_[0, np.cumsum(w / w.sum())]
    i = np.clip(np.searchsorted(e, a, 'right') - 1, 0, n - 1); u = (a - e[i]) / (e[i + 1] - e[i]); g = 1 - np.sin(np.pi * u) ** .7; h = np.clip((v[:, 2] - lo[2]) / (hi[2] - lo[2]), 0, 1)
    v[:, :2] -= (v[:, :2] - c[:2]) / np.maximum(np.linalg.norm(v[:, :2] - c[:2], axis=1), .15 * np.ptp(v[:, 0]))[:, None] * (depth * g * np.clip((1 - h) * 3, 0, 1))[:, None]
    v[:, 2] += tip * (g - .5) * np.clip(1 - h * 2.5, 0, 1); set_coords(o, v); o['crease'] = True; return o

def round_poly(q, n=2):
    """手で囲んだ多角形の角を丸める"""
    q = np.array(q, float)
    for _ in range(n): r = np.roll(q, -1, 0); q = np.stack([q * .75 + r * .25, q * .25 + r * .75], 1).reshape(-1, 2)
    return [tuple(p) for p in q]

def cut_flat(o, z=0.):
    """絵が切れている所などを、水平に切って平らなふたをする"""
    bm = bmesh.new(); bm.from_mesh(o.data); r = bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, -1), clear_outer=True)
    e = [x for x in bm.edges if x.is_boundary]
    if e: bmesh.ops.holes_fill(bm, edges=e)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free(); return o

def surface_y(on, x, z):
    """正面から見て (x, z) にある、いちばん手前の面の y。部品を載せる位置を目分量にしない。"""
    h = [r.y for o in on if (r := _tree(o).ray_cast(Vector((x, -50, z)), Vector((0, 1, 0)))[0])]
    if not h: raise ValueError(f'({x:.2f}, {z:.2f}) に面が無い')
    return min(h)

def dent(o, poly, depth, edge=.05):
    """正面から見た輪郭の中を、奥へへこませる（開いた口など）。黒く塗って穴に見せる代わりに使う。"""
    v = coords(o); P = np.array(poly); x, z = v[:, 0], v[:, 2]; inn = np.zeros(len(v), bool); front = np.zeros(len(v), bool)
    for a, b in zip(P, np.roll(P, -1, 0)):
        with np.errstate(all='ignore'): inn ^= ((a[1] > z) != (b[1] > z)) & (x < (b[0] - a[0]) * (z - a[1]) / (b[1] - a[1]) + a[0])
    o.data.vertices.foreach_get('normal', n := np.empty(len(v) * 3)); front = n.reshape(-1, 3)[:, 1] < 0
    Q = np.vstack([a + (b - a) * t for a, b in zip(P, np.roll(P, -1, 0)) for t in np.linspace(0, 1, 9)]); d = np.clip(cKDTree(Q).query(v[:, [0, 2]])[0] / edge, 0, 1)
    v[:, 1] += np.where(inn & front, depth * d * d * (3 - 2 * d), 0); set_coords(o, v); return o

def _tri(poly, step, crease=None):
    """輪郭の中を三角形で埋める。戻り値: 点, 三角形, 縁までの距離"""
    P = np.array(poly, float); Q = np.vstack([P, P[:1]]); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    t = np.linspace(0, s[-1], max(12, int(s[-1] / (step * .6))), endpoint=False); B = np.c_[np.interp(t, s, Q[:, 0]), np.interp(t, s, Q[:, 1])]
    x, z = B.T; x1, z1 = np.roll(x, -1), np.roll(z, -1)
    def inside(q):
        X, Z = q[:, :1], q[:, 1:]; dz = np.where(z1 == z, 1e-12, z1 - z)
        return (((z > Z) != (z1 > Z)) & (X < (x1 - x) * (Z - z) / dz + x)).sum(1) % 2 == 1
    g = np.stack(np.meshgrid(np.arange(x.min(), x.max(), step), np.arange(z.min(), z.max(), step)), -1).reshape(-1, 2)
    g = g[inside(g)]; tree = cKDTree(B)
    if len(g): g = g[tree.query(g)[0] > step * .6]
    if crease is not None and len(crease):                                        # 溝の底に点を並べる（ぎざぎざ防止）
        c = np.asarray(crease); c = c[inside(c)]; c = c[tree.query(c)[0] > step * .6]; left = np.ones(len(c), bool); t = cKDTree(c) if len(c) else None; keep = []
        for i in range(len(c)):
            if left[i]: keep.append(i); left[t.query_ball_point(c[i], step * .8)] = False
        if keep: g = np.vstack([g[cKDTree(c).query(g)[0] > step * .6], c[keep]])
    r = delaunay_2d_cdt([Vector(p) for p in np.vstack([B, g])], [], [list(range(len(B)))], 1, 1e-6)   # 縁を守る三角形分割
    V = np.array([tuple(p) for p in r[0]]); return V, np.array(r[2]), tree.query(V)[0]
def _shell(name, front, back, T):
    """表と裏の点を縁の壁でつないだ閉じたメッシュ"""
    n = len(front); E = np.sort(np.vstack([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); u, c = np.unique(E, axis=0, return_counts=True)
    F = [tuple(t) for t in T] + [tuple(t[::-1] + n) for t in T] + [(a, b, b + n, a + n) for a, b in u[c == 1]]
    return _mesh(name, np.vstack([front, back]), F)

def _crease(V, d, c, step):                                        # 線の所で厚みを落として溝にし、溝のでこぼこをならす
    if c is None or not len(c): return d
    g = cKDTree(c).query(V)[0]; d = np.minimum(d, g); i = np.nonzero((g < 3 * step) & (d > step))[0]; t = cKDTree(V); e = d.copy()
    e[i] = [d[q].mean() for q in t.query_ball_point(V[i], 1.8 * step)]; i = np.nonzero(g < step * .5)[0]; e[i] = [d[q].mean() for q in t.query_ball_point(V[i], 1.8 * step)]; return e

def inflate(name, poly, thick, y=0., step=.02, edge=.01, power=.5, crease=None):
    """輪郭をふくらませて厚みを付ける（耳・ひれ・羽・布など薄い部品）。thick=いちばん厚い所の半分。crease=溝にする線の点（fr.points）。"""
    V, T, d = _tri(poly, step, crease); d = _crease(V, d, crease, step); Y = y(V[:, 0], V[:, 1]) if callable(y) else y; h = edge + thick * (1 - (1 - d / d.max()) ** 2) ** power
    mk = lambda s: np.c_[V[:, 0], Y + s * h, V[:, 1]]; o = _shell(name, mk(-1), mk(1), T)
    if crease is not None: o['crease'] = True
    return o

def decal(name, on, poly, lift=.004, puff=0., step=.012, sink=.01, crease=None, round=None, drape=0., side=1):
    """正面から見た輪郭のまま on（オブジェクトのリスト）の表面に載せる。目鼻・ボタン・板金など、面に沿う厚みのある部品用。puff でぷっくり、round=縁の丸みの幅、crease=溝にする線の点（束・ひだ・継ぎ目）、drape=下の段差をならす幅。side=-1 で真後ろの面に載せる（横向きの絵の、反対側の目など）。色だけの絵柄には使わず print_front。
    厚みは正面方向だけに付けるので、正面の形はイラストからずれない。"""
    trees = [_tree(o) for o in on]
    V, T, d = _tri(poly, step, crease); d = _crease(V, d, crease, step); y = np.full(len(V), np.nan)
    for i, (x, z) in enumerate(V):
        hit = [side * h.y for t in trees if (h := t.ray_cast(Vector((x, -50 * side, z)), Vector((0, side, 0)))[0])]
        if hit: y[i] = min(hit)
    ok = ~np.isnan(y)
    if ok.mean() < .5: raise ValueError(f'{name}: 載せる面が無い（位置か on を確認）')
    if not ok.all(): y[~ok] = y[ok][cKDTree(V[ok]).query(V[~ok])[1]]
    if drape: q = cKDTree(V).query_ball_point(V, drape / 2); y = np.array([y[i].min() for i in q]); y = np.array([y[i].mean() for i in q])
    h = lift + puff * np.sqrt(np.clip(1 - (1 - np.minimum(d / (round or d.max()), 1)) ** 2, 0, 1))
    o = _shell(name, np.c_[V[:, 0], side * (y - h), V[:, 1]], np.c_[V[:, 0], side * (y + sink), V[:, 1]], T); t = _tree(o); [join(o, p) for p, q in zip(on, trees) if t.overlap(q)]
    if crease is not None: o['crease'] = True
    return o

def join(a, b):
    """a は b に付いている、と宣言する。gate.py は、宣言の無い食い込みと、宣言したのに触れていない所を不合格にする。"""
    a['joins'] = json.dumps(sorted(set(json.loads(a.get('joins', '[]'))) | {b.name}))

def slab(name, poly, depth, bevel=.04, y=0., step=.015, why='角ばった部品'):
    """輪郭をまっすぐ奥へ押し出し、縁だけ丸める。箱・板・機械・看板など角ばった部品の土台。depth=奥行き。"""
    V, T, d = _tri(poly, step); b = min(bevel, depth / 2 * .98); h = depth / 2 - b * (1 - np.sqrt(np.clip(1 - (1 - np.minimum(d / b, 1)) ** 2, 0, 1)))
    o = _shell(name, np.c_[V[:, 0], y - h, V[:, 1]], np.c_[V[:, 0], y + h, V[:, 1]], T); mark(o, 'hard', why); return o

def mark(o, kind, why):
    """gate.py の決まりの例外を、理由つきで宣言する。'hard'=角ばるのが正しい（折れ目を見ない） 'flat'=薄いのが正しい（厚みを見ない） 'free'=浮いているのが正しい（離れた部品にしない）。
    使った例外は判定に全部出る。判定を通すために使わない。"""
    if kind not in ('hard', 'flat', 'free'): raise ValueError(kind)
    o['mark_' + kind] = why

def tube(name, pts, r, ends, seg=16, step=.02):
    """ひも・棒・腕・枝など線状の部品。pts=通る点、r=太さ（点ごとのリストなら先細りにできる）、ends=(始点の付け先, 終点の付け先)。付け先はオブジェクトか、先が宙に浮くのが正しいときだけ 'free'。"""
    P = np.array(pts, float); s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]; t = np.linspace(0, s[-1], max(8, int(s[-1] / step)))
    P = np.c_[tuple(PchipInterpolator(s, P[:, i])(t) for i in range(3))]; rr = np.full(len(t), r) if np.isscalar(r) else np.maximum(PchipInterpolator(s, r)(t), 1e-3); T = np.gradient(P, axis=0); T /= np.linalg.norm(T, axis=1)[:, None]
    N = np.cross(T[0], [0, 0, 1] if abs(T[0][2]) < .9 else [1, 0, 0]); V = []; a = np.linspace(0, 2 * np.pi, seg, endpoint=False)[:, None]
    for p, d, w in zip(P, T, rr): N = N - d * (N @ d); N /= np.linalg.norm(N); V.append(p + w * (np.cos(a) * N + np.sin(a) * np.cross(d, N)))
    m = len(P); F = [(i*seg+j, i*seg+(j+1) % seg, (i+1)*seg+(j+1) % seg, (i+1)*seg+j) for i in range(m - 1) for j in range(seg)] + [tuple(range(seg)), tuple(range((m-1)*seg, m*seg))]
    o = _mesh(name, np.vstack(V), F); o['line'] = json.dumps(dict(ends=[e if isinstance(e, str) else e.name for e in ends], p=[P[0].tolist(), P[-1].tolist()], r=float(rr.max())))
    [join(o, e) for e in ends if not isinstance(e, str)]; return o

def print_front(o, base, items, name=None, px=2048, rough=.30, spec=.56, back=()):
    """縞・ロゴ・ほっぺなどの絵柄を、表面の色として刷る（厚みを付けない）。items=[(#hex, 輪郭)] を順に重ねる。
    items は正面を向いた面、back は後ろを向いた面に乗る。back に同じ輪郭を渡すと、縁で切れずに後ろへ続く。"""
    v = coords(o); lo = v.min(0); sz = max(np.ptp(v[:, 0]), np.ptp(v[:, 2])) * 1.04; x0, z0 = lo[0] - sz * .02, lo[2] - sz * .02; w = 2 * px / sz; A = []; w1 = 512 / sz
    sil = Image.new('1', (512, 512)); d = ImageDraw.Draw(sil); [d.polygon([((v[i, 0] - x0) * w1, (z0 + sz - v[i, 2]) * w1) for i in p.vertices], fill=1) for p in o.data.polygons]
    near = ndimage.distance_transform_edt(~ndimage.binary_erosion(np.array(sil), iterations=5), return_distances=False, return_indices=True)     # 縁の色は、少し内側の色を外へ延ばす
    Y, X = np.mgrid[:px, :px]; j = (Y * 512 // px, X * 512 // px); edge = near[0][j] != j[0]; edge |= near[1][j] != j[1]; ey, ex = near[0][j][edge] * px // 512, near[1][j][edge] * px // 512
    for it in (items, back):
        im = Image.new('RGB', (px * 2, px * 2), base); d = ImageDraw.Draw(im); [d.polygon([((x - x0) * w, (z0 + sz - z) * w) for x, z in q], fill=h) for h, q in it]; a = np.array(im.resize((px, px), Image.LANCZOS)); a[edge] = a[ey, ex]; A.append(a[::-1] / 255)
    n = name or o.name + '_print'; img = bpy.data.images.new(n, px * 2, px); img.pixels.foreach_set(np.dstack([np.hstack(A), np.ones((px, px * 2))]).astype(np.float32).ravel()); img.pack()
    me = o.data; t = BVHTree.FromPolygons([q.co for q in me.vertices], [p.vertices for p in me.polygons]); uv = np.full((len(me.loops), 2), .004)
    for p in me.polygons:
        s = -1 if p.normal.y < 0 else 1
        if (s < 0 or back) and not t.ray_cast(p.center + Vector((0, s * .01 * sz, 0)), Vector((0, s, 0)))[0]:
            for l in p.loop_indices: q = v[me.loops[l].vertex_index]; uv[l] = ((q[0] - x0) / sz + (s > 0)) / 2, (q[2] - z0) / sz
    (me.uv_layers.get('front') or me.uv_layers.new(name='front')).data.foreach_set('uv', uv.ravel())
    m = material(n, base, rough, spec); x = m.node_tree.nodes.new('ShaderNodeTexImage'); x.image = img
    m.node_tree.links.new(x.outputs[0], next(b for b in m.node_tree.nodes if b.type == 'BSDF_PRINCIPLED').inputs['Base Color']); return paint(o, m)

# ---------- 3. イラストに合わせる・測る ----------
def silhouette(fr, objs):
    """正面の影絵（平行投影）。レンダーせずに三角形を塗るので速い。"""
    im = Image.new('1', (fr.W, fr.H)); d = ImageDraw.Draw(im)
    for o in objs:
        v = coords(o); px, py = fr.pixel(v[:, 0], v[:, 2])
        for p in o.data.polygons: d.polygon([(px[i], py[i]) for i in p.vertices], fill=1)
    return np.array(im) & ~fr.skip
def _contour(m): return np.concatenate([c[:, ::-1] for c in measure.find_contours(np.pad(close_pin(m), 1).astype(float), .5) if len(c) > 30]) - 1

def fit_front(fr, objs, target=None, iters=4, limit=.02, sigma=.02, force=False):
    """正面の輪郭をイラストへ寄せる仕上げ。x と z だけ動かし、奥行きは変えない。limit（高さとの比）より大きいずれは直さない。
    無理に寄せると一致率は上がるのに細い所がつぶれ、ひだが出る。初回の平均ずれが高さの 0.5% を超えたら止まるので、先に部品の寸法を直す。objs と同じずれが要る部品は一緒に渡す。面に載せる部品は、この後で作る。"""
    target = fr.mask if target is None else target; ta = _contour(target); S = 4; lim = limit * fr.height * fr.K
    for it in range(iters):
        r = _contour(silhouette(fr, objs)); dist, j = cKDTree(ta).query(r); ok = dist < lim; disp = ta[j[ok]] - r[ok]; r = r[ok]
        print(f'  fit {it}: 平均 {dist.mean():.2f}px 最大 {dist.max():.1f}px 範囲外 {(~ok).mean():.1%}')
        if it == 0 and not force and (dist.mean() > .005 * fr.height * fr.K or (~ok).mean() > .03): raise SystemExit('土台がずれすぎ。compare の図を見て、部品の位置と大きさを直してからやり直す')
        n = (fr.H // S + 1, fr.W // S + 1); num = np.zeros(n + (2,)); den = np.zeros(n); g = np.clip((r / S).astype(int), 0, [n[1] - 1, n[0] - 1])
        np.add.at(num, (g[:, 1], g[:, 0]), disp); np.add.at(den, (g[:, 1], g[:, 0]), 1); F = np.zeros_like(num); left = np.ones(n)
        for s in (sigma, sigma * 4):                     # 近くは細かく、遠くは広くぼかした量
            sg = s * fr.height * fr.K / S; b = ndimage.gaussian_filter(den, sg); w = np.clip(b / max(b.max() * .03, 1e-9), 0, 1) * left
            F += np.stack([ndimage.gaussian_filter(num[..., k], sg) for k in (0, 1)], -1) / np.maximum(b, 1e-9)[..., None] * w[..., None]; left -= w
        for o in objs:
            v = coords(o); px, py = fr.pixel(v[:, 0], v[:, 2]); q = [py / S, px / S]
            v[:, 0] += ndimage.map_coordinates(F[..., 0], q, order=1, mode='nearest') / fr.K
            v[:, 2] -= ndimage.map_coordinates(F[..., 1], q, order=1, mode='nearest') / fr.K; set_coords(o, v)

def compare(fr, objs, out, target=None, boxes=None):
    """イラストとの一致。赤=イラストだけ、青=3D だけ。boxes={'部分の名前':(x0,y0,x1,y1)} で部分ごとにも測る。"""
    A = fr.mask if target is None else target; B = silhouette(fr, objs); iou = lambda a, b: float((a & b).sum() / max(1, (a | b).sum()))
    d = cKDTree(_contour(A)).query(_contour(B))[0]; r = dict(IoU=round(iou(A, B), 4), 平均ずれpx=round(float(d.mean()), 2), 最大ずれpx=round(float(d.max()), 1))
    for k, (x0, y0, x1, y1) in (boxes or {}).items(): r[k] = round(iou(A[y0:y1, x0:x1], B[y0:y1, x0:x1]), 4)
    im = np.full((fr.H, fr.W, 3), 255, np.uint8); im[A & B] = 205; im[A & ~B] = (230, 40, 40); im[~A & B] = (40, 90, 230); Image.fromarray(im).save(out); print('一致', r); return r
def color_match(fr, png, out=None):
    """正面レンダー（front.png）とイラストの 50% 重ね。目・鼻・口・模様の位置を目で見るため。"""
    r = Image.open(png).convert('RGBA'); s = max(fr.W, fr.H); r = r.resize((s, s)); cx, cy = fr.W / 2, fr.H / 2
    r = r.crop((int(s/2 - cx), int(s/2 - cy), int(s/2 - cx) + fr.W, int(s/2 - cy) + fr.H)); bg = Image.new('RGBA', r.size, 'white')
    a = Image.alpha_composite(bg, Image.fromarray(fr.img.astype('uint8'))); b = Image.alpha_composite(bg, r)
    im = Image.new('RGB', (fr.W * 3, fr.H)); [im.paste(x.convert('RGB'), (fr.W * i, 0)) for i, x in enumerate((a, b, Image.blend(a, b, .5)))]
    im.thumbnail((2400, 2400)); im.save(out or os.path.splitext(png)[0] + '_match.png')

def mesh_report(objs):
    """壊れていないか。非多様体と自己交差がどちらも 0 で合格。見た目の合格とは別。"""
    res = {}
    for o in objs:
        bm = bmesh.new(); bm.from_mesh(o.data); nm = sum(not e.is_manifold for e in bm.edges); bmesh.ops.triangulate(bm, faces=bm.faces); bm.faces.ensure_lookup_table()
        t = BVHTree.FromBMesh(bm); f = [{v.index for v in x.verts} for x in bm.faces]
        res[o.name] = dict(非多様体=nm, 自己交差=sum(1 for a, b in t.overlap(t) if a < b and not f[a] & f[b]), 面=len(o.data.polygons)); bm.free()
    for k, v in res.items(): print('OK' if v['非多様体'] + v['自己交差'] == 0 else 'NG', k, v)
    return res

# ---------- 4. 質感・光・レンダー ----------
def material(name, hexcol, rough=.30, spec=.56, coat=0., sss=0., metal=0.):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == 'BSDF_PRINCIPLED').inputs
    b['Base Color'].default_value = linear(hexcol); m.diffuse_color = linear(hexcol); b['Roughness'].default_value = rough; b['Specular IOR Level'].default_value = spec
    b['Coat Weight'].default_value = coat; b['Metallic'].default_value = metal; b['Subsurface Weight'].default_value = sss; return m
def paint(o, m): o.data.materials.clear(); o.data.materials.append(m); return o

def stage(fr, exposure=-.25, floor=True):
    """大きな円形ライト4灯。やわらかいマスコット向け。光はキャラの高さに合わせて拡大する。"""
    sc = bpy.context.scene; h = fr.height; w = bpy.data.worlds.new('World'); sc.world = w; w.use_nodes = True
    bg = next(n for n in w.node_tree.nodes if n.type == 'BACKGROUND'); bg.inputs[0].default_value = (1, 1, 1, 1); bg.inputs[1].default_value = .3
    for n, W, s, p in (('Key', 345, 11, (1.8, -3.2, 2.8)), ('Fill', 200, 14, (-2.8, -2.6, 1.0)), ('Top', 145, 10, (0, 1.6, 4)), ('Rim', 250, 6, (1.6, 2.4, 1.6))):
        l = bpy.data.lights.new(n, 'AREA'); l.shape = 'DISK'; l.energy = W * h * h; l.size = s * h; o = link(bpy.data.objects.new(n, l)); o.location = Vector(p) * h
        o.rotation_euler = (Vector((0, 0, h / 2)) - o.location).to_track_quat('-Z', 'Y').to_euler(); o.visible_camera = False
    if floor:
        bpy.ops.mesh.primitive_plane_add(size=h * 30); f = bpy.context.object; f.name = 'Floor'; f.is_shadow_catcher = True
    sc.camera = link(bpy.data.objects.new('Camera', bpy.data.cameras.new('Camera'))); sc.render.film_transparent = True
    sc.render.engine = 'CYCLES'; sc.cycles.use_denoising = True; sc.view_settings.view_transform = 'Standard'; sc.view_settings.exposure = exposure

VIEWS = dict(front=0, three_quarter=45, side=90, back=180, back_quarter=135, left=-90)
def render(fr, out, views=('front', 'three_quarter', 'side', 'back'), res=700, samples=32, tag=''):
    """全方向とも同じ縮尺の平行投影。正面はイラストと同じ枠。"""
    sc = bpy.context.scene; c = sc.camera; os.makedirs(out, exist_ok=True); fs = []; c.data.type = 'ORTHO'; c.data.ortho_scale = max(fr.W, fr.H) / fr.K
    x0, z0 = fr.world(fr.W / 2, fr.H / 2); v = np.vstack([coords(o) for o in bpy.data.objects if o.type == 'MESH' and o.name != 'Floor']); mid = (v.min(0) + v.max(0)) / 2; far = fr.height * 8
    c.data.clip_end = far * 4; sc.render.resolution_x = sc.render.resolution_y = res; sc.cycles.samples = samples
    for n in views:
        a = math.radians(VIEWS[n]); t = Vector((x0, 0, z0)) if n == 'front' else Vector((mid[0], mid[1], z0)); el = 0 if n == 'front' else .12
        c.location = t + Vector((math.sin(a), -math.cos(a), el)) * far; c.rotation_euler = (t - c.location).to_track_quat('-Z', 'Y').to_euler()
        sc.render.filepath = os.path.abspath(f'{out}/{tag}{n}.png'); bpy.ops.render.render(write_still=True); fs.append(sc.render.filepath)
    return fs
def sheet(files, out, cols=4, bg='#f2eeea', cell=600):
    """画像を同じ大きさで並べる。files=[(見出し, パス)]。"""
    rows = -(-len(files) // cols); im = Image.new('RGB', (cols * cell, rows * (cell + 36)), bg); d = ImageDraw.Draw(im)
    for i, (t, p) in enumerate(files):
        a = Image.open(p).convert('RGBA'); f = cell / max(a.size); a = a.resize((round(a.width * f), round(a.height * f))); x, y = i % cols * cell, i // cols * (cell + 36); im.paste(a, (x, y + 36), a); d.text((x + 12, y + 8), t, fill='#333', font=ImageFont.load_default(20))
    im.save(out); return out
def shift(o, d):
    """部品を動かす。線状の部品が持つ端の位置も一緒に動かす"""
    set_coords(o, coords(o) + np.asarray(d, float))
    if 'line' in o: L = json.loads(o['line']); L['p'] = [[float(a + b) for a, b in zip(p, d)] for p in L['p']]; o['line'] = json.dumps(L)
def apply_fix(fr, f):
    """tune.py が見つけた補正を1つ当てる"""
    O = bpy.data.objects; q = [O[n] for n in f.get('parts', []) if n in O]
    if f['op'] == 'shift': [shift(o, f['by']) for o in q]
    elif f['op'] == 'depth':                                            # 奥行きだけ伸び縮み
        for o in q: v = coords(o); m = (v[:, 1].min() + v[:, 1].max()) / 2; v[:, 1] = m + (v[:, 1] - m) * f['by']; set_coords(o, v)
    elif f['op'] == 'flip': [o.data.flip_normals() for o in q]
    elif f['op'] == 'fit_front': fit_front(fr, q, iters=f.get('iters', 4))
    elif f['op'] == 'exposure': bpy.context.scene.view_settings.exposure += f['by']
    else: raise ValueError(f"知らない補正: {f['op']}")
def apply_fixes(fr, path):
    """build のスクリプトで save の直前に呼ぶ。tune.py の fixes.json をもう一度当てる"""
    for f in json.load(open(path)): apply_fix(fr, f)
def save(out, name, fr=None):
    """既存のファイルがあれば止まる。版は必ず新しいフォルダへ。fr を渡すと測り方の設定も残り、gate.py が使う。"""
    if fr: bpy.context.scene['i2b_frame'] = json.dumps(fr.args)
    p = os.path.abspath(f'{out}/{name}'); os.makedirs(out, exist_ok=True)
    if os.path.exists(p + '.blend'): raise SystemExit(f'すでにある: {p}.blend 。新しいフォルダ名にする')
    bpy.ops.wm.save_as_mainfile(filepath=p + '.blend')
    for o in bpy.data.objects: o.select_set(o.type == 'MESH' and o.name != 'Floor')
    bpy.ops.export_scene.gltf(filepath=p + '.glb', export_format='GLB', use_selection=True, export_apply=True)
