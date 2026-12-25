"""gate: 合格値と照らして、モデルを機械で判定し、レビュー用の画像を出す。モデルは読むだけで変えない。
  判定: python3 gate.py v1/model.blend character.png --out v1/gate [--stage base|face|final] [--base 前の版.blend]
        base=土台 / face=＋色 / final=＋光と .glb（既定）。--base は、正面を変えない直しで、正面が前の版と同じかも見る。
  最終: python3 gate.py v1/model.blend character.png --out v1/gate --review v1/review.json   （先に判定を流しておく）
終了コード 0=合格 1=不合格 2=未検証あり。測れなかった項目は合格にしない。合格は「数値で分かる不具合が無い」の意味で、似ているか・かわいいかは別に見る。"""
import argparse, hashlib, json, os, sys, traceback
import numpy as np, bpy, bmesh, i2bkit as k
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from PIL import Image, ImageOps
from scipy import ndimage
from scipy.spatial import cKDTree

LIMITS = {   # 合格値（長さはキャラの高さとの比）。通すために緩めない。変えるのはユーザーが決めたときだけ
    '輪郭の一致':       ('>=', .990, 'base'),    # 正面の影絵の重なり
    '輪郭ずれ平均':     ('<=', .0015, 'base'),
    '輪郭ずれ最大':     ('<=', .010, 'base'),    # とがった先やすき間など、1か所だけの崩れ
    '接地':             ('<=', .010, 'base'),    # いちばん下と床の差
    '穴':               ('<=', 0, 'base'),       # 開いた縁の辺
    '非多様体':         ('<=', 0, 'base'),       # 3枚以上の面が集まる辺など
    '裏返り':           ('<=', 0, 'base'),       # 面が内向きの部品
    '自己交差':         ('<=', 0, 'base'),
    '面の重なり':       ('<=', 0, 'base'),       # 同じ場所に2枚ある面（ちらつきの原因）
    '折れ目':           ('<=', .010, 'base'),    # 大きな部品で 40°超に折れる辺の割合（ひだ・筋）
    '厚み':             ('>=', .50, 'base'),     # 大きな部品の 奥行き÷(正面から見た太さ=中に入る一番大きい円の直径)
    '離れた部品':       ('<=', 0, 'base'),       # 本体までつながっていない部品
    '予定外の食い込み': ('<=', 0, 'base'),       # join で宣言していない部品どうしの交わり
    '外れた接続':       ('<=', 0, 'base'),       # 宣言したのに触れていない
    '線の端':           ('<=', 0, 'base'),       # 付け先に届いていない、線状の部品の端
    '色の場所':         ('>=', .90, 'face'),     # 色の島ごとの、イラストと 3D の重なりの最小
    '材質なし':         ('<=', 0, 'face'),
    '正面の変化':       ('<=', 0, 'face'),       # 前の版と 12/255 を超えて違うマス（--base のとき）
    '白飛び':           ('<=', .002, 'final'),   # 真っ白につぶれた割合（白い部品も含む）
    'glb の欠け':       ('<=', 0, 'final'),      # 消えた部品・材質
    'glb の大きさ差':   ('<=', .001, 'final'),
    'glb の穴':         ('<=', 0, 'final'),
    'glb の見た目':     ('<=', 0, 'final'),      # 元モデルと正面の色が違うマス
}
STAGE = dict(base=0, face=1, final=2); BIG = .05                    # 体積が全体の 5% 以上なら大きな部品
ANGLES = [('front', 0, 0), ('45', 45, 8), ('side', 90, 0), ('back 45', 135, 8), ('back', 180, 0), ('left', -90, 0), ('top', 0, 89.9), ('bottom', 0, -89.9)]

def bake(objs):                                                     # モディファイアと位置を反映した写しにする
    dg = bpy.context.evaluated_depsgraph_get(); new = [(o, bpy.data.meshes.new_from_object(o.evaluated_get(dg)), o.matrix_world.copy()) for o in objs]
    for o, me, mw in new: me.transform(mw); o.modifiers.clear(); o.parent = None; o.data = me; o.matrix_world.identity()
    bpy.context.view_layer.update()
def load(p):
    bpy.ops.wm.open_mainfile(filepath=os.path.abspath(p)); s = bpy.context.scene.get('i2b_frame')
    if not s: raise RuntimeError('測り方の設定が無い: k.save(out, name, fr) で保存し直す')
    o = [o for o in bpy.data.objects if o.type == 'MESH' and o.name != 'Floor' and not o.hide_render]; bake(o); return json.loads(s), o

# ---------- 測る ----------
def check_front(fr, objs, R):
    A, B = fr.mask, k.silhouette(fr, objs); H = fr.height * fr.K; ca, cb = k._contour(A), k._contour(B)
    d = np.r_[cKDTree(ca).query(cb)[0], cKDTree(cb).query(ca)[0]] / H
    R('輪郭の一致', (A & B).sum() / (A | B).sum()); R('輪郭ずれ平均', d.mean()); w = np.r_[cb, ca][d.argmax()]; R('輪郭ずれ最大', d.max(), '画素 (%d, %d)' % tuple(w))
    R('接地', abs(min(k.coords(o)[:, 2].min() for o in objs)) / fr.height)

def wide(fr, o): m = np.pad(k.silhouette(fr, [o]), 1); return 2 * fr.size(ndimage.distance_transform_edt(m).max())
def check_mesh(fr, objs, R):
    """戻り値は、画像に印を付ける場所"""
    H = fr.height; C = {n: {} for n in ('穴', '非多様体', '自己交差', '面の重なり')}; T = {}; vol = {}; box = {}; sharp = {}; spots = []; flip = []
    for o in objs:
        n = o.name; bm = bmesh.new(); bm.from_mesh(o.data); op = [e for e in bm.edges if e.is_boundary]; nm = [e for e in bm.edges if not e.is_manifold and not e.is_boundary]
        C['穴'][n], C['非多様体'][n] = len(op), len(nm); spots += [(e.verts[0].co + e.verts[1].co) / 2 for e in (op + nm)[:40]]; vol[n] = bm.calc_volume(signed=True)
        if vol[n] <= 0: flip.append(n)
        a = np.array([e.calc_face_angle(0) for e in bm.edges]); sharp[n] = float((a > np.radians(40)).mean()); box[n] = np.ptp(k.coords(o), axis=0)
        bmesh.ops.triangulate(bm, faces=bm.faces); bm.faces.ensure_lookup_table(); t = BVHTree.FromBMesh(bm); f = [{v.index for v in x.verts} for x in bm.faces]
        x = [i for i, j in t.overlap(t) if i < j and not f[i] & f[j]]; C['自己交差'][n] = len(x); spots += [bm.faces[i].calc_center_median() for i in x[:40]]
        c = np.array([x.calc_center_median() for x in bm.faces]); q = np.array([x.normal for x in bm.faces]); T[n] = (t, c, q); d, j = cKDTree(c).query(c, k=2)
        w = np.nonzero((d[:, 1] < 1e-5 * H) & (np.abs((q * q[j[:, 1]]).sum(1)) > .99))[0]; C['面の重なり'][n] = len(w); spots += [Vector(c[i]) for i in w[:40]]; bm.free()
    names = list(T); touch = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            ov = T[a][0].overlap(T[b][0])
            if ov: touch[a, b] = Vector(np.mean([T[a][1][x] for x, _ in ov], 0)); touch[b, a] = touch[a, b]
            w = 0                                                   # 別の部品の面と、同じ平面で重なっていないか
            for c, q in zip(T[a][1], T[a][2]) if ov else ():
                p, m, _, d = T[b][0].find_nearest(Vector(c), 1e-4 * H)
                if p and abs(m.dot(Vector(q))) > .9998 and not any(t[0].ray_cast(Vector(c) + Vector(q) * 1e-3 * H, Vector(q), .03 * H)[0] for t in T.values()): w += 1; spots += [p] if w < 40 else []
            if w: C['面の重なり'][f'{a}×{b}'] = w
    for n in C: R(n, sum(C[n].values()), ', '.join(f'{a}:{v}' for a, v in C[n].items() if v))
    R('裏返り', len(flip), ', '.join(flip)); tot = sum(map(abs, vol.values())); big = [n for n in names if abs(vol[n]) >= BIG * tot]
    has = lambda n, *a: any(x in bpy.data.objects[n] for x in a)
    c = [n for n in big if not has(n, 'crease', 'mark_hard')]; w = max(c, key=sharp.get) if c else ''; R('折れ目', sharp[w] if c else 0, w)
    c = [n for n in big if not has(n, 'mark_flat')]; thin = {n: float(box[n][1] / wide(fr, bpy.data.objects[n])) for n in c}; w = min(thin, key=thin.get) if c else ''; R('厚み', thin[w] if c else 1, w)
    root = max(names, key=lambda n: abs(vol[n])); seen = {root} | {n for n in names if has(n, 'mark_free')}; todo = list(seen)
    while todo:
        a = todo.pop(); new = {b for b in names if (a, b) in touch} - seen; seen |= new; todo += new
    R('離れた部品', len(set(names) - seen), ', '.join(sorted(set(names) - seen))); say = {tuple(sorted((o.name, b))) for o in objs for b in json.loads(o.get('joins', '[]'))}
    got = {tuple(sorted(p)) for p in touch}; R('予定外の食い込み', len(got - say), ', '.join('×'.join(p) for p in sorted(got - say))); spots += [touch[p] for p in got - say]
    R('外れた接続', len(say - got), ', '.join('×'.join(p) for p in sorted(say - got))); bad = []
    for o in objs:
        if 'line' not in o: continue
        L = json.loads(o['line'])
        for e, p in zip(L['ends'], L['p']):
            if e == 'free': continue
            q, m, _, d = T[e][0].find_nearest(Vector(p)) if e in T else (None,) * 4     # 端の中心が、付け先の中か、面から半径以内
            if not q or (d > L['r'] and (Vector(p) - q).dot(m) > 0): bad.append(f'{o.name}→{e}'); spots.append(Vector(p))
    R('線の端', len(bad), ', '.join(bad)); return spots, {p: touch[p] for p in got}

# ---------- 描く ----------
def look(fr, objs, az=0, el=0, fit=True, clip=0):
    sc = bpy.context.scene; c = bpy.data.objects.get('GateCam') or k.link(bpy.data.objects.new('GateCam', bpy.data.cameras.new('GateCam'))); sc.camera = c; c.data.type = 'ORTHO'
    far = fr.height * 8; v = np.vstack([k.coords(o) for o in objs]); lo, hi = v.min(0), v.max(0)
    t = Vector((lo + hi) / 2) if fit else Vector((fr.world(fr.W / 2, 0)[0], 0, fr.world(0, fr.H / 2)[1])); c.data.ortho_scale = float(max(hi[2] - lo[2], np.hypot(*(hi - lo)[:2]))) * 1.06 if fit else max(fr.W, fr.H) / fr.K
    a, e = np.radians(az), np.radians(el); d = Vector((np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e))); c.location = t + d * far
    c.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); c.data.clip_end = far * 3; c.data.clip_start = far if clip else .01; return c
def shot(path, res, samples=4):
    sc = bpy.context.scene; r = sc.render; r.engine = 'CYCLES'; sc.cycles.device = 'CPU'; sc.cycles.samples = samples; sc.cycles.use_denoising = samples > 8; r.film_transparent = True; r.use_compositing = False
    r.resolution_percentage = 100; r.resolution_x = r.resolution_y = res; r.image_settings.file_format = 'PNG'; r.image_settings.color_mode = 'RGBA'; r.filepath = os.path.abspath(path); bpy.ops.render.render(write_still=True)
    return np.array(Image.open(path).convert('RGBA')).astype(int)
def plain(): v = bpy.context.scene.view_settings; v.view_transform = 'Standard'; v.look = 'None'; v.exposure = 0; v.gamma = 1
def flat(fr, objs, path, res=1000):
    """光を使わず、材質の色だけで正面を描く"""
    plain(); [bpy.data.objects.remove(o) for o in list(bpy.data.objects) if o not in objs]
    for m in {m for o in objs for m in o.data.materials if m}:
        nt = m.node_tree; b = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if not b: continue
        i = b.inputs['Base Color']; e = nt.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = i.default_value
        if i.is_linked: nt.links.new(i.links[0].from_socket, e.inputs[0])
        nt.links.new(e.outputs[0], next(n for n in nt.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0])
    look(fr, objs, fit=False); return shot(path, res)
def blocks(a, b): n = len(a) // 4; return int((np.abs(a - b).max(2).reshape(n, 4, n, 4).mean((1, 3)) > 12).sum())

ISLES = []     # 色の島の測定結果 (重なり, 色, どちらに無いか, x, z, 大きさ)。tune.py が使う
def check_color(fr, objs, R, g):
    ISLES.clear(); n = [o.name for o in objs if not any(o.data.materials)]; R('材質なし', len(n), ', '.join(n)); res = len(g); s = max(fr.W, fr.H)
    i = np.clip(((np.arange(res) + .5) * s / res).astype(int), 0, s - 1); iy, ix = i - (s - fr.H) // 2, i - (s - fr.W) // 2     # イラストを同じ枠にそろえる
    ok = ((iy >= 0) & (iy < fr.H))[:, None] & ((ix >= 0) & (ix < fr.W)); yy, xx = np.clip(iy, 0, fr.H - 1)[:, None], np.clip(ix, 0, fr.W - 1)
    a, M = fr.flat()[yy, xx], (fr.mask & ~fr.lines())[yy, xx] & ok; E = (fr.skip | ndimage.binary_dilation(fr.lines(), iterations=2))[yy, xx] & ok; near = lambda im, h: np.abs(im[..., :3] - k.rgb(h)).max(2) <= 18; done = np.zeros_like(M); bad = []
    grow = lambda m: ndimage.binary_dilation(m, iterations=max(1, round(.003 * fr.height * fr.K * res / s))); G = (g[..., 3] > 200) & ~E & ok
    for h, _ in k.palette_of(a[M], 24):
        A = ndimage.binary_opening(near(a, h) & M & ~done); B = ndimage.binary_opening(near(g, h) & G)
        if A.sum() < .0004 * M.sum(): continue
        done |= near(a, h) & M
        for P, Q, t in ((A, grow(B), '3Dに無い'), (B, grow(near(a, h) & M), '3Dだけにある')):
            lab, n = ndimage.label(P); size = np.bincount(lab.ravel(), minlength=n + 1); hit = np.bincount(lab.ravel(), Q.ravel(), n + 1)
            for j in range(1, n + 1):
                if size[j] >= .0004 * M.sum():
                    y, x = ndimage.center_of_mass(lab == j); wx, wz = fr.world(x * s / res - (s - fr.W) / 2, y * s / res - (s - fr.H) / 2); bad.append((hit[j] / size[j], f'{h} が{t} (x={wx:.2f}, z={wz:.2f})')); ISLES.append((hit[j] / size[j], h, t, float(wx), float(wz), int(size[j])))
    if (done & M).sum() < .8 * M.sum(): raise RuntimeError('ぼかしの多い絵で、色の島に分けられない。目で見て判定する')
    bad.sort(); R('色の場所', bad[0][0], ' / '.join(f'{v:.2f} {n}' for v, n in bad[:5] if v < LIMITS['色の場所'][1]))

def exceptions(objs):
    """作った人が宣言した例外。レビューする人が、理由が正しいかを見る"""
    J = {'mark_hard': '角ばり', 'mark_flat': '薄さ', 'mark_free': '浮き', 'crease': '溝'}; return [f'{o.name}: {J[a]}({o[a] if a != "crease" else "折れ目を見ない"})' for o in objs for a in J if a in o]
def facts(objs): v = np.vstack([k.coords(o) for o in objs]); return np.r_[v.min(0), v.max(0)], len(objs), {m.name for o in objs for m in o.data.materials if m}
def check_glb(path, fr, was, R, g, out):
    glb = os.path.splitext(path)[0] + '.glb'; a, n, mats = was
    k.reset(); bpy.ops.import_scene.gltf(filepath=glb); new = [o for o in bpy.data.objects if o.type == 'MESH']; bake(new); v = np.vstack([k.coords(o) for o in new]); hole = 0
    lost = mats - {m.name for o in new for m in o.data.materials if m}; R('glb の欠け', abs(n - len(new)) + len(lost), ', '.join(sorted(lost))); R('glb の大きさ差', np.abs(a - np.r_[v.min(0), v.max(0)]).max() / fr.height)
    for o in new: bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6 * fr.height); hole += sum(not e.is_manifold for e in bm.edges); bm.free()
    R('glb の穴', hole); bpy.context.scene.world = None; R('glb の見た目', blocks(g, flat(fr, new, f'{out}/flat_glb.png')))

def views(fr, objs, out, res=450):
    """全方向の見た目・灰色・逆光寄りの暗い光"""
    sc = bpy.context.scene; F = []
    for n, az, el in ANGLES:
        f = bpy.data.objects.get('Floor'); look(fr, objs, az, el); p = f'{out}/v_{n}.png'; 
        if f: f.hide_render = el < -45
        shot(p, res, 12); F.append((n, p))
        q = p[:-4] + '_g.png'; im = Image.open(p).convert('RGBA'); L = ImageOps.grayscale(im.convert('RGB')); Image.merge('RGBA', (L, L, L, im.split()[3])).save(q)
    k.sheet(F, f'{out}/1_見た目.png', cell=res); k.sheet([(n + ' gray', p[:-4] + '_g.png') for n, p in F], f'{out}/2_無彩色.png', cell=res)

def paint_mode(objs, mode):
    """clay=灰色 / back=青が表・赤が裏 / wire=面の線"""
    m = bpy.data.materials.new('gate_' + mode); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear(); N = nt.nodes.new; L = nt.links.new; e = N('ShaderNodeEmission'); L(e.outputs[0], N('ShaderNodeOutputMaterial').inputs[0])
    g = N('ShaderNodeNewGeometry'); w = N('ShaderNodeLayerWeight'); f = N('ShaderNodeMath'); f.operation = 'MULTIPLY_ADD'; f.inputs[1].default_value = -.75; f.inputs[2].default_value = 1; L(w.outputs['Facing'], f.inputs[0]); L(f.outputs[0], e.inputs[1])
    x = N('ShaderNodeMix'); x.data_type = 'RGBA'; A, B = x.inputs['A'], x.inputs['B']; L(x.outputs['Result'], e.inputs[0]); A.default_value, B.default_value = ((.12, .3, .75, 1), (.9, .02, .02, 1)) if mode == 'back' else ((.75, .75, .75, 1), (.02, .03, .1, 1))
    if mode == 'wire': i = N('ShaderNodeWireframe'); i.use_pixel_size = True; i.inputs[0].default_value = .5; L(i.outputs[0], x.inputs['Factor'])
    elif mode == 'back': L(g.outputs['Backfacing'], x.inputs['Factor'])
    else: x.inputs['Factor'].default_value = 0
    for o in objs: o.data.materials.clear(); o.data.materials.append(m); [setattr(p, 'material_index', 0) for p in o.data.polygons]

def structure(fr, objs, out, spots, touch, res=450):
    """裏返し・ワイヤー・断面・つなぎ目の拡大。不具合の場所には桃色の印"""
    plain(); H = fr.height; mk = []; m = bpy.data.materials.new('mark'); m.use_nodes = True; e = m.node_tree.nodes.new('ShaderNodeEmission'); e.inputs[0].default_value = (1, 0, .6, 1); m.node_tree.links.new(e.outputs[0], next(n for n in m.node_tree.nodes if n.type == 'OUTPUT_MATERIAL').inputs[0])
    for p in spots[:80]: bpy.ops.mesh.primitive_ico_sphere_add(radius=.008 * H, location=p); o = bpy.context.object; o.data.materials.append(m); mk.append(o)
    def run(tag, V, size, **a):
        F = []
        for n, az, el, clip in V: look(fr, objs, az, el, clip=clip); p = f'{out}/{tag}_{n}.png'; shot(p, size); F.append((n, p))
        return F
    A8 = [(n, a, e, 0) for n, a, e in ANGLES]; paint_mode(objs, 'back'); k.sheet(run('b', A8, res), f'{out}/3_面の裏表.png', cell=res)
    k.sheet(run('c', [('cut side', 90, 0, 1), ('cut front', 0, 0, 1), ('cut top', 0, 89.9, 1)], 700), f'{out}/5_断面.png', cols=3, cell=700)
    paint_mode(objs, 'wire'); k.sheet(run('w', A8, 900), f'{out}/4_ワイヤー.png', cell=900); Z = []
    for i, (n, p) in enumerate([('NG', p) for p in spots[:4]] + [(' - '.join(q), p) for q, p in list(touch.items())[:12]]):  # つなぎ目を、外側の斜めから寄って見る
        a = p - Vector((0, 0, p.z)); c = look(fr, objs, float(np.degrees(np.arctan2(a.x, -a.y))) if a.length > .05 * H else 35, 15); d = c.rotation_euler.to_quaternion()
        c.location = p + d @ Vector((0, 0, 1)) * H * 8; c.data.ortho_scale = .22 * H; q = f'{out}/z_{i}.png'; shot(q, 600); Z.append((n, q))
    if Z: k.sheet(Z, f'{out}/6_つなぎ目.png', cell=600)
    [bpy.data.objects.remove(o) for o in mk]

# ---------- 判定 ----------
REVIEW = ['実物と工程', '線材の両端', '凹凸と模様と光の分離', '材質', '明暗と視点', '名前を伏せて伝わるか', '版の突合', '追加攻撃']   # 全キャラ共通で必ず見る項目
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
def final(a):
    """機械の判定とレビュー記録をまとめる。S0〜S3 が1件でも残れば不合格、見ていない所があれば未検証"""
    g = json.load(open(f'{a.out}/gate.json')); r = json.load(open(a.review)); ng, un = [], []; h = sha(a.model); rounds = r.get('回', [])
    if g['判定'] != '合格' or g['stage'] != 'final': ng.append('機械の判定が合格していない')
    if g['sha'] != h: un.append('判定の後でモデルが変わった')
    if not rounds: un.append('レビューの記録が無い'); rounds = [{}]
    z = rounds[-1]
    if z.get('sha') != h: un.append('最後のレビューが今のモデルのものでない')
    if not z.get('評価者') or z.get('評価者') == r.get('実装者'): un.append('作った人と評価者が分かれていない')
    for n in REVIEW + r.get('種類別', []):
        v = z.get('項目', {}).get(n, {}); s = v.get('結果'); ok = s == '合格' or (s == '該当なし' and v.get('根拠'))
        if not ok or not v.get('根拠'): (ng if s == '不合格' else un).append(f'{n}: {s or "記録なし"}')
    ng += [f"{x['級']} {x['内容']}" for x in z.get('指摘', [])]; un += [f"検査できず: {x}" for x in z.get('検査不能', [])]
    s = '不合格' if ng else '未検証' if un else '合格'; print('最終:', s, *[f'\n  - {x}' for x in ng + un]); print('ユーザーの承認:', r.get('ユーザー承認') or 'まだ（この合格とは別）'); return s

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('model'); ap.add_argument('image'); ap.add_argument('--out', required=True); ap.add_argument('--stage', choices=list(STAGE), default='final'); ap.add_argument('--base'); ap.add_argument('--review'); ap.add_argument('--no-images', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); code = {'合格': 0, '不合格': 1, '未検証': 2}
    if a.review: sys.exit(code[final(a)])
    rows, why = {}, []
    def R(name, v, note=''):
        op, lim, _ = LIMITS[name]; v = float(v); ok = np.isfinite(v) and (v >= lim if op == '>=' else v <= lim); rows[name] = dict(値=round(v, 5), 基準=f'{op} {lim}', 結果='合格' if ok else '不合格', 場所=str(note))
    def run(f, *x):                                                 # 途中で止まった検査は、合格でなく未検証にする
        try: return f(*x)
        except Exception as e: why.append(f'{f.__name__}: {e}'); traceback.print_exc()
    st = STAGE[a.stage]; prev = None; h = sha(a.model); fr = None
    if a.base: args, o = load(a.base); prev = flat(k.Frame(a.image, **args), o, f'{a.out}/flat_base.png')
    args, objs = load(a.model); fr = k.Frame(a.image, **args); run(check_front, fr, objs, R); was = facts(objs); ex = exceptions(objs); spots, touch = run(check_mesh, fr, objs, R) or ([], {})
    def light():
        if not any(o.type == 'LIGHT' for o in bpy.data.objects): raise RuntimeError('ライトが無い')
        look(fr, objs, fit=False); return shot(f'{a.out}/front.png', 1000, 16)
    b = run(light) if st == 2 else None
    if st == 2 and not a.no_images: run(views, fr, objs, a.out)
    if st:
        g = run(flat, fr, objs, f'{a.out}/flat.png'); run(check_color, fr, objs, R, g)
        if prev is not None: R('正面の変化', blocks(g, prev))
    if b is not None: G = g[..., 3] > 200; R('白飛び', ((b[..., :3].min(2) >= 252) & G).sum() / G.sum())
    if not a.no_images: run(structure, fr, objs, a.out, spots, touch)
    if st == 2: run(check_glb, a.model, fr, was, R, g, a.out)
    for n, (op, lim, s) in LIMITS.items():
        if STAGE[s] <= st and n not in rows and (n != '正面の変化' or a.base): rows[n] = dict(値=None, 基準=f'{op} {lim}', 結果='未検証', 場所='')
    for n, r in rows.items(): print(f"{r['結果']}  {n}  {r['値']}  (基準 {r['基準']})  {r['場所'] if r['結果'] != '合格' else ''}")
    s = [r['結果'] for r in rows.values()]; res = '不合格' if '不合格' in s else '未検証' if '未検証' in s or why else '合格'
    json.dump(dict(model=a.model, sha=h, stage=a.stage, 判定=res, 項目=rows, 測れなかった理由=why, 例外=ex, 接続=['×'.join(p) for p in touch]), open(f'{a.out}/gate.json', 'w'), ensure_ascii=False, indent=1)
    out = f'立体にしない線 {(fr.lines() & fr.mask).sum() / fr.mask.sum():.1%}・測らない所 {fr.skip.sum() / fr.mask.sum():.1%}'; print('機械の判定:', res, *why, '|', out, '| 次は', a.out, 'の画像 1〜6 を開いて見る'); print('宣言された例外:', '、'.join(ex) or 'なし'); sys.stdout.flush(); sys.exit(code[res])
if __name__ == '__main__': main()
