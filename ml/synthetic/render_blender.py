"""Render synthetic Root frames in Blender (Cycles, GPU) from the Tabletop Simulator mod assets. Runs INSIDE Blender.

Usage (normally via ml/synthetic/generate.py):
  blender -b --factory-startup --python ml/synthetic/render_blender.py -- <assets_dir> <out_raw_dir> <first> <count> <seed> [die_atlas.png]
Per frame k writes <out_raw_dir>/k.png (RGB), k_id.png (16-bit, R = instance index / 1000, 0 = nothing) and k.json
(instances: class name, id, convex hull of the projected mesh in pixels -> amodal area for the visibility test).
Asset files are only read as data (OBJ / PNG); nothing from the mod is executed.
"""
import glob, json, math, os, random, sys

import bpy, bmesh
from mathutils import Vector, Matrix, Euler
from mathutils.geometry import convex_hull_2d
from bpy_extras.object_utils import world_to_camera_view

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import assets as AS  # noqa: E402  (ml/synthetic/assets.py, plain data)

LABEL_IDS = {'marquise_warrior': 0, 'eyrie_warrior': 1, 'alliance_warrior': 2, 'vagabond': 3, 'eyrie_building': 5,
             'alliance_building': 6, 'alliance_token': 7, 'marquise_score': 12, 'eyrie_score': 13, 'alliance_score': 14,
             'vagabond_score': 15, 'die': 16}  # checked against ml/classes.py by generate.py

argv = sys.argv[sys.argv.index('--') + 1:]
ADIR, OUT, FIRST, COUNT, SEED = argv[0], argv[1], int(argv[2]), int(argv[3]), int(argv[4])
DIE_ATLAS = argv[5] if len(argv) > 5 else None
os.makedirs(OUT, exist_ok=True)
CROWD = bool(os.environ.get('SYNTHETIC_CROWD'))  # crowded scenes (big mixed piles, score stacks), camera on them
VIEWS = os.environ.get('SYNTHETIC_VIEWS', '')
V7 = bool(os.environ.get('SYNTHETIC_V7'))  # dataset v7: scene types, decor, room, light presets, descriptions
FRAME_K = 0


def afile(fid):
    return glob.glob(os.path.join(ADIR, fid + '*'))[0]


# ---------------------------------------------------------------- scene setup
def setup_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'OPTIX'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == 'OPTIX'
    sc.cycles.device = 'GPU'
    sc.cycles.use_denoising = True
    sc.cycles.denoiser = 'OPTIX'
    sc.cycles.max_bounces = 4
    sc.cycles.caustics_reflective = sc.cycles.caustics_refractive = False
    sc.render.use_persistent_data = True
    sc.render.dither_intensity = 0
    sc.render.image_settings.file_format = 'PNG'
    sc.render.image_settings.color_mode = 'RGB'
    coll = bpy.data.collections.new('templates')
    sc.collection.children.link(coll)
    sc.view_layers[0].layer_collection.children['templates'].exclude = True
    return sc, coll


def img_node(nt, path, cs='sRGB'):
    n = nt.nodes.new('ShaderNodeTexImage')
    n.image = bpy.data.images.load(path, check_existing=True)
    n.image.colorspace_settings.name = cs
    n.interpolation = 'Cubic'
    return n


def principled(name, color=(0.8, 0.8, 0.8), rough=0.55, tex=None, tint=(1, 1, 1), hsv=False):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    nt = m.node_tree
    p = nt.nodes['Principled BSDF']
    p.inputs['Roughness'].default_value = rough
    p.inputs['Base Color'].default_value = (*color, 1)
    if tex:
        t = img_node(nt, tex)
        mul = nt.nodes.new('ShaderNodeMix')
        mul.data_type = 'RGBA'
        mul.blend_type = 'MULTIPLY'
        mul.inputs['Factor'].default_value = 1.0
        nt.links.new(t.outputs['Color'], mul.inputs['A'])
        mul.inputs['B'].default_value = (*tint, 1)
        out = mul.outputs['Result']
        if hsv:  # per-frame washed-out print look (board): saturation / value driven from the material
            h = nt.nodes.new('ShaderNodeHueSaturation')
            h.name = 'HSV'
            nt.links.new(out, h.inputs['Color'])
            out = h.outputs['Color']
        nt.links.new(out, p.inputs['Base Color'])
    return m


def paint_color(path):
    """v7.6: the meeple's paint = median colour of the printed face without the black line art, converted sRGB ->
    linear (the shader works in linear; v7.5 fed sRGB values as linear, so the sides came out pale / sky blue)."""
    import numpy as np
    im = bpy.data.images.load(path, check_existing=True)
    px = np.array(im.pixels[:], dtype=np.float32).reshape(-1, 4)  # byte images: sRGB-encoded values in 0..1
    rgb = px[:, :3]
    luma = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    keep = (luma > 0.3) & (px[:, 3] > 0.5)  # drop the black eyes / outlines and transparent pixels
    c = np.median(rgb[keep], axis=0) if keep.any() else np.median(rgb, axis=0)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return tuple(float(v) for v in lin)


def tex_edge_color(path):
    """mean colour of a thin ring 4-8 % inside the image border (the painted wood colour of a token)."""
    im = bpy.data.images.load(path, check_existing=True)
    w, h = im.size
    px = list(im.pixels[:])  # linear float RGBA, rows bottom-up
    cs = []
    for fx, fy in [(0.06, 0.5), (0.94, 0.5), (0.5, 0.06), (0.5, 0.94), (0.1, 0.1), (0.9, 0.9)]:
        i = (int(fy * (h - 1)) * w + int(fx * (w - 1))) * 4
        if px[i + 3] > 0.5:
            cs.append(px[i:i + 3])
    if not cs:
        return (0.5, 0.4, 0.3)
    c = [sum(v[k] for v in cs) / len(cs) for k in range(3)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]  # v7.6: sRGB -> linear
    return tuple(x * 0.85 for x in c)


def outline(shape, size, n=10):
    if shape == 'rect':
        w, h = size
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    r = size / 2
    if shape == 'circle':
        return [(r * math.cos(2 * math.pi * i / 40), r * math.sin(2 * math.pi * i / 40)) for i in range(40)]
    if shape == 'rect':
        w, h = size
        return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]
    rc = size * 0.14  # rounded square
    pts = []
    for cx, cy, a0 in [(r - rc, r - rc, 0), (-r + rc, r - rc, 90), (-r + rc, -r + rc, 180), (r - rc, -r + rc, 270)]:
        for i in range(n + 1):
            a = math.radians(a0 + 90 * i / n)
            pts.append((cx + rc * math.cos(a), cy + rc * math.sin(a)))
    return pts


def prism(name, pts, h, mats, coll, bevel=0.0006):
    """extruded outline; top face UV = normalised xy, bottom mirrored; material 0 top, 1 bottom, 2 sides."""
    me = bpy.data.meshes.new(name)
    bm = bmesh.new()
    xs, ys = [p[0] for p in pts], [p[1] for p in pts]
    x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
    bot = [bm.verts.new((x, y, 0)) for x, y in pts]
    top = [bm.verts.new((x, y, h)) for x, y in pts]
    ft = bm.faces.new(top)
    fb = bm.faces.new(list(reversed(bot)))
    ft.material_index, fb.material_index = 0, 1
    n = len(pts)
    for i in range(n):
        f = bm.faces.new([bot[i], bot[(i + 1) % n], top[(i + 1) % n], top[i]])
        f.material_index = 2
    uv = bm.loops.layers.uv.new()
    for f in bm.faces:
        for l in f.loops:
            x, y, z = l.vert.co
            u, v = (x - x0) / (x1 - x0), (y - y0) / (y1 - y0)
            l[uv].uv = (u, v) if f.material_index != 1 else (1 - u, v)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    for m in mats:
        me.materials.append(m)
    coll.objects.link(ob)
    if bevel:
        b = ob.modifiers.new('bevel', 'BEVEL')
        b.width = bevel
        b.segments = 2
        b.limit_method = 'ANGLE'
    return ob


def import_mesh(name, obj_id, tex_id, mod_scale, tint, width, coll):
    before = set(bpy.data.objects)
    bpy.ops.wm.obj_import(filepath=afile(obj_id), forward_axis='NEGATIVE_Z', up_axis='Y')
    new = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    ob = new[0]
    if len(new) > 1:
        with bpy.context.temp_override(active_object=ob, selected_editable_objects=new):
            bpy.ops.object.join()
    # the importer leaves the mesh in OBJ axes (x width, y height, z thickness: the meeple lies on its face, Tabletop Simulator stands it
    # up with rotX=90). Apply the Tabletop Simulator scale per OBJ axis and stand it up: OBJ y -> Blender z (base on z=0), OBJ z -> -y.
    sx, sy, sz = mod_scale
    me = ob.data
    for v in me.vertices:
        v.co = Vector((v.co.x * sx, -v.co.z * sz, v.co.y * sy))
    xs = [v.co.x for v in me.vertices]
    k = width / (max(xs) - min(xs))
    mn = Vector([min(v.co[i] for v in me.vertices) for i in range(3)])
    mx = Vector([max(v.co[i] for v in me.vertices) for i in range(3)])
    c = (mn + mx) / 2
    for v in me.vertices:
        v.co = Vector(((v.co.x - c.x) * k, (v.co.y - c.y) * k, (v.co.z - mn.z) * k))
    for p in me.polygons:
        p.use_smooth = False
    bm = bmesh.new()  # v7.5: the OBJ has every face's vertices split; weld them so the sides can be shaded smooth
    bm.from_mesh(me)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-6)
    bm.to_mesh(me)
    bm.free()
    me.materials.clear()
    me.materials.append(principled(name + '_mat', tex=afile(tex_id), tint=tint, rough=0.5))
    # v7.5: the printed face only on front / back (normals +-Y after the axis remap); the sides are plain painted wood:
    # flat colour sampled from the texture (times the tint) with a faint wood-grain noise, instead of stretched texture bands
    side = tuple(a * b for a, b in zip(paint_color(afile(tex_id)), tint))
    ms = principled(name + '_side', color=side, rough=0.55)
    nt = ms.node_tree
    ns = nt.nodes.new('ShaderNodeTexWave')
    ns.inputs['Scale'].default_value = 60.0
    ns.inputs['Distortion'].default_value = 6.0
    mix = nt.nodes.new('ShaderNodeMix')
    mix.data_type = 'RGBA'
    mix.blend_type = 'MULTIPLY'
    mix.inputs['Factor'].default_value = 0.08
    mix.inputs['A'].default_value = (*side, 1)
    nt.links.new(ns.outputs['Color'], mix.inputs['B'])
    nt.links.new(mix.outputs['Result'], nt.nodes['Principled BSDF'].inputs['Base Color'])
    me.materials.append(ms)
    for p in me.polygons:
        p.material_index = 0 if abs(p.normal.y) > 0.7 else 1
        p.use_smooth = p.material_index == 1  # the curved sides are one smooth surface (flat facets showed as bands)
    face_mat = {}
    for p in me.polygons:
        for e in p.edge_keys:
            face_mat.setdefault(e, set()).add(p.material_index)
    for e in me.edges:  # crisp edge between the printed front/back and the sides
        e.use_edge_sharp = len(face_mat.get(tuple(sorted(e.vertices)), ())) > 1
    for cl in list(ob.users_collection):
        cl.objects.unlink(ob)
    coll.objects.link(ob)
    ob.name = name
    ob.location = (0, 0, 0)
    ob.rotation_euler = (0, 0, 0)
    return ob


def dodecahedron(name, diam, mat, coll):
    phi = (1 + 5 ** 0.5) / 2
    vs = [(x, y, z) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    for a in (-1, 1):
        for b in (-1, 1):
            vs += [(0, a / phi, b * phi), (a / phi, b * phi, 0), (a * phi, 0, b / phi)]
    bm = bmesh.new()
    for v in vs:
        bm.verts.new(v)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    bmesh.ops.dissolve_limit(bm, angle_limit=0.01, verts=bm.verts, edges=bm.edges)
    r = 3 ** 0.5
    s = diam / 2 / r
    for v in bm.verts:
        v.co *= s
    uv = bm.loops.layers.uv.new()
    for i, f in enumerate(bm.faces):  # atlas 4x3 cells: face i -> cell i
        c = f.calc_center_median()
        n = f.normal
        u = (f.verts[0].co - c).normalized()
        w = n.cross(u)
        cu, cv = (i % 4 + 0.5) / 4, 1 - (i // 4 + 0.5) / 3
        R = max((v.co - c).length for v in f.verts)
        for l in f.loops:
            d = l.vert.co - c
            l[uv].uv = (cu + d.dot(u) / R * 0.12, cv + d.dot(w) / R * 0.16)
    bm.normal_update()
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    me.materials.append(mat)
    b = ob.modifiers.new('bevel', 'BEVEL')
    b.width = diam * 0.04
    b.segments = 2
    coll.objects.link(ob)
    return ob


class Library:
    """templates: name -> list of (object, info) variants"""

    def __init__(self, coll):
        self.t = {}
        self.coll = coll
        for name, vs in AS.MESHES.items():
            self.t[name] = [(import_mesh(f'{name}_{i}', o, tx, sc, tint, AS.MESH_WIDTH[name], coll), dict(kind='mesh'))
                            for i, (o, tx, sc, tint) in enumerate(vs)]
        for name, d in AS.TILES.items():
            self.t[name] = []
            for i, tid in enumerate(d['top']):
                tid, tint = tid if isinstance(tid, tuple) else (tid, (1, 1, 1))
                tp = afile(tid)
                side = d.get('side') or tuple(a * b for a, b in zip(tex_edge_color(tp), tint))
                mt = principled(f'{name}_{i}_top', tex=tp, rough=0.45, tint=tint)
                mb = principled(f'{name}_{i}_bot', tex=afile(d['back']), rough=0.5) if d.get('back') else \
                    principled(f'{name}_{i}_bot', color=side, rough=0.6)
                ms = principled(f'{name}_{i}_side', color=side, rough=0.6)
                ob = prism(f'{name}_{i}', outline(d['shape'], d['size']), d['h'], [mt, mb, ms], coll,
                           bevel=min(0.0006, d['h'] * 0.2))
                self.t[name].append((ob, dict(kind='tile', h=d['h'], hr=d.get('hr'), size=d['size'])))
        # die: white / cream / orange / blue D12 with digits 0-3
        self.t['die'] = []
        # Root dice are only white D12 with thin serif digits 0-3 (coloured dice exist only as decor 'other_dice', no box)
        for i, col in enumerate([(0.92, 0.92, 0.9)]):
            m = principled(f'die_{i}', tex=DIE_ATLAS, tint=col, rough=0.3) if DIE_ATLAS else principled(f'die_{i}', color=col)
            self.t['die'].append((dodecahedron(f'die_{i}', 0.02, m, coll), dict(kind='die', w=1.0)))
        # maps
        self.maps = {}
        for fid in AS.MAPS:
            p = afile(fid)
            im = bpy.data.images.load(p, check_existing=True)
            W, H = AS.BOARD_W, AS.BOARD_W * im.size[1] / im.size[0]
            mt = principled('map_' + fid, tex=p, rough=0.7, hsv=True)
            mb = principled('mapb_' + fid, color=(0.1, 0.12, 0.1), rough=0.8)
            ms = principled('maps_' + fid, color=(0.08, 0.08, 0.07), rough=0.8)
            self.maps[fid] = (prism('map_' + fid, outline('rect', (W, H)), 0.003, [mt, mb, ms], coll, bevel=0.0005), W, H)
        self.flats = []
        for fid in AS.FLATS:
            p = afile(fid)
            im = bpy.data.images.load(p, check_existing=True)
            w = random.uniform(0.2, 0.3) if im.size[0] > 1000 else 0.065
            h = w * im.size[1] / im.size[0]
            mt = principled('flat_' + fid, tex=p, rough=0.6)
            mo = principled('flatb_' + fid, color=(0.6, 0.55, 0.45), rough=0.7)
            self.flats.append(prism('flat_' + fid, outline('rect', (w, h)), 0.002, [mt, mo, mo], coll, bevel=0.0003))


# ---------------------------------------------------------------- per-frame content
class Frame:
    def __init__(self, sc, lib, rnd):
        self.sc, self.lib, self.r = sc, lib, rnd
        self.objs, self.inst = [], []
        self.occ = []  # (x, y, radius, top z) footprints
        self.dense = False
        self.focus = {}  # crowd mode: name -> world xy the camera should look at
        self.coll = bpy.data.collections.new('frame')
        sc.collection.children.link(self.coll)

    def add(self, tmpl, loc, rot, label=None):
        ob = tmpl.copy()
        self.coll.objects.link(ob)
        ob.location = loc
        ob.rotation_euler = rot
        self.objs.append(ob)
        if label:
            ob.pass_index = len(self.inst) + 1
            self.inst.append((ob, label))
        else:
            ob.pass_index = 0
        return ob

    def free(self, x, y, rad):
        return all((x - a) ** 2 + (y - b) ** 2 >= (rad + c) ** 2 for a, b, c, _ in self.occ)

    def spot(self, cx, cy, spread, rad, tries=40):
        r = self.r
        if self.dense:  # crowded: of many free candidates take the one closest to the centre -> pieces touch
            best = None
            for t in range(200):
                s = spread * (1 + t / 25)
                ang, d = r.uniform(0, 2 * math.pi), s * math.sqrt(r.random())
                x, y = cx + d * math.cos(ang), cy + d * math.sin(ang)
                if self.free(x, y, rad) and (best is None or d < best[0]):
                    best = (d, x, y)
            return best[1:] if best else None
        for t in range(tries):
            s = spread * (1 + t / 15)
            ang, d = r.uniform(0, 2 * math.pi), s * math.sqrt(r.random())
            x, y = cx + d * math.cos(ang), cy + d * math.sin(ang)
            if self.free(x, y, rad):
                return x, y
        return None

    def piece(self, name, cx, cy, spread, z0=0.0, label=True, lying=None):
        """place one piece near (cx, cy) on the surface at height z0; returns True if placed"""
        r = self.r
        tmpl, info = r.choice(self.lib.t[name]) if name != 'die' else \
            r.choices(self.lib.t['die'], weights=[i['w'] for _, i in self.lib.t['die']])[0]
        yaw = r.uniform(0, 2 * math.pi)
        if info['kind'] == 'mesh':
            if lying is None:
                lying = r.random() < 0.03  # knocked over; real meeples stand
            rad = 0.0125 if lying else 0.0095
            xy = self.spot(cx, cy, spread, rad)
            if not xy:
                return False
            if lying:  # on its back or front; thickness of the meeple ~ 0.0095
                me = tmpl.data
                th = max(v.co.y for v in me.vertices) - min(v.co.y for v in me.vertices)
                sgn = r.choice([-1, 1])
                rot = Euler((sgn * math.pi / 2, 0, yaw), 'XYZ')
                loc = (xy[0], xy[1], z0 + th / 2)
                # mesh origin is at the bottom centre; after the X rotation the y-extent becomes height
                self.add(tmpl, loc, rot, LABEL_NAME(name, label))
                self.occ.append((*xy, rad, z0 + th))
                return True
            tilt = (r.gauss(0, 0.03), r.gauss(0, 0.03), yaw)
            self.add(tmpl, (xy[0], xy[1], z0), tilt, LABEL_NAME(name, label))
            self.occ.append((*xy, rad, z0 + 0.025))
            return True
        if info['kind'] == 'die':
            xy = self.spot(cx, cy, spread, 0.011)
            if not xy:
                return False
            # rest on a random pentagon face: rotate a face normal to -Z
            faces = tmpl.data.polygons
            f = faces[r.randrange(len(faces))]
            q = f.normal.rotation_difference(Vector((0, 0, -1)))
            e = (Matrix.Rotation(yaw, 4, 'Z') @ q.to_matrix().to_4x4()).to_euler()
            ob = self.add(tmpl, (xy[0], xy[1], 0), e, LABEL_NAME(name, label))
            inr = 0.02 / 2 / 3 ** 0.5 * 1.1135  # inradius of the dodecahedron
            ob.location.z = z0 + inr
            self.occ.append((*xy, 0.011, z0 + 0.02))
            return True
        rad = info['size'] * 0.62
        xy = self.spot(cx, cy, spread, rad)
        if not xy:
            return False
        flip = r.random() < 0.05
        rot = (math.pi if flip else 0, 0, yaw)
        h = self.thick(info)
        ob = self.add(tmpl, (xy[0], xy[1], z0 + (h if flip else 0)), rot, LABEL_NAME(name, label))
        ob.scale.z = h / info['h']
        self.occ.append((*xy, rad, z0 + h))
        return True

    def thick(self, info):
        """tiles: thin cardboard-like 1.5-2.0 mm unless the asset says otherwise (wood, ruins)"""
        return self.r.uniform(*info['hr']) if info.get('hr') else info['h']

    def stacked(self, name, x, y, z0):
        tmpl, info = self.r.choice(self.lib.t[name])
        h = self.thick(info)
        ob = self.add(tmpl, (x + self.r.gauss(0, 0.0025), y + self.r.gauss(0, 0.0025), z0), (0, 0, self.r.gauss(0, 0.3)),
                      LABEL_NAME(name, True))
        ob.scale.z = h / info['h']
        return z0 + h

    def clear(self):
        for ob in self.objs:
            bpy.data.objects.remove(ob, do_unlink=True)
        bpy.data.collections.remove(self.coll)


def LABEL_NAME(name, label):
    return name if (label and name in LABEL_IDS) else None


def table_material(r, kind=None):
    m = bpy.data.materials.get('table') or bpy.data.materials.new('table')
    m.use_nodes = True
    nt = m.node_tree
    for n in list(nt.nodes):
        if n.type != 'OUTPUT_MATERIAL':
            nt.nodes.remove(n)
    p = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(p.outputs[0], nt.nodes['Material Output'].inputs[0])
    kind = kind or r.choice(['wood', 'wood', 'wood', 'cloth', 'plain'])
    tc = nt.nodes.new('ShaderNodeTexCoord')
    if kind == 'wood':
        base = [r.uniform(0.04, 0.35), 0, 0]  # linear: brown wood, not salmon
        base[1] = base[0] * r.uniform(0.45, 0.65)
        base[2] = base[0] * r.uniform(0.2, 0.4)
        if r.random() < 0.3:  # dark / grey laminate
            g = r.uniform(0.05, 0.25)
            base = [g * 1.1, g, g * 0.9]
        mp = nt.nodes.new('ShaderNodeMapping')
        mp.inputs['Scale'].default_value = (r.uniform(1, 4), r.uniform(15, 40), 1)
        mp.inputs['Rotation'].default_value = (0, 0, r.uniform(0, math.pi))
        nt.links.new(tc.outputs['Object'], mp.inputs['Vector'])
        wv = nt.nodes.new('ShaderNodeTexWave')
        wv.inputs['Scale'].default_value = r.uniform(0.5, 2)
        wv.inputs['Distortion'].default_value = r.uniform(2, 10)
        wv.inputs['Detail'].default_value = 4
        nt.links.new(mp.outputs[0], wv.inputs['Vector'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = (*[c * 0.65 for c in base], 1)
        ramp.color_ramp.elements[1].color = (*base, 1)
        nt.links.new(wv.outputs['Fac'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], p.inputs['Base Color'])
        p.inputs['Roughness'].default_value = r.uniform(0.25, 0.6)
    else:
        if kind == 'cloth':  # neutral grey / white / black cloth
            base = [r.uniform(0.03, 0.7)] * 3
            base = [b * r.uniform(0.92, 1.08) for b in base]
        else:  # muted colour (beige, grey-blue, dark green felt ...)
            g = r.uniform(0.03, 0.4)
            base = [g * r.uniform(0.8, 1.15) for _ in range(3)]
        ns = nt.nodes.new('ShaderNodeTexNoise')
        ns.inputs['Scale'].default_value = r.uniform(50, 400)
        nt.links.new(tc.outputs['Object'], ns.inputs['Vector'])
        ramp = nt.nodes.new('ShaderNodeValToRGB')
        ramp.color_ramp.elements[0].color = (*[c * 0.8 for c in base], 1)
        ramp.color_ramp.elements[1].color = (*[min(1, c * 1.1) for c in base], 1)
        nt.links.new(ns.outputs['Fac'], ramp.inputs['Fac'])
        nt.links.new(ramp.outputs['Color'], p.inputs['Base Color'])
        p.inputs['Roughness'].default_value = r.uniform(0.6, 0.95)
    return m


def kelvin_rgb(t):
    """approximate blackbody colour (Tanner Helland), normalised"""
    t /= 100
    rr = 255 if t <= 66 else 329.7 * (t - 60) ** -0.1332
    g = 99.47 * math.log(t) - 161.1 if t <= 66 else 288.1 * (t - 60) ** -0.0755
    b = 255 if t >= 66 else (0 if t <= 19 else 138.5 * math.log(t - 10) - 305.0)
    c = [max(0, min(255, v)) / 255 for v in (rr, g, b)]
    m = max(c)
    return tuple(v / m for v in c)


# ---------------------------------------------------------------- one frame
def build_frame(sc, lib, rnd, table):
    F = Frame(sc, lib, rnd)
    r = rnd
    # table + board
    table.data.materials[0] = table_material(r)
    fid = r.choices(list(AS.MAPS), weights=list(AS.MAPS.values()))[0]
    board, BW, BH = lib.maps[fid]
    byaw = r.uniform(0, 2 * math.pi)
    b = F.add(board, (0, 0, 0), (0, 0, byaw))
    hsv = board.data.materials[0].node_tree.nodes['HSV']
    hsv.inputs['Saturation'].default_value = r.uniform(0.75, 1.05)
    hsv.inputs['Value'].default_value = r.uniform(0.85, 1.1)
    Rb = Matrix.Rotation(byaw, 2)
    TOP = 0.003

    def bxy(u, v):  # normalised map coords (x right, y down) -> world xy
        p = Rb @ Vector(((u - 0.5) * BW, (0.5 - v) * BH))
        return p.x, p.y

    def off_board(dist=(0.04, 0.2)):
        for _ in range(50):
            side = r.random() * 2 * math.pi
            d = r.uniform(*dist)
            x, y = (BW / 2 + d) * math.cos(side), (BH / 2 + d) * math.sin(side)
            x = max(-BW / 2 - dist[1], min(BW / 2 + dist[1], x))
            y = max(-BH / 2 - dist[1], min(BH / 2 + dist[1], y))
            if abs(x) > BW / 2 + 0.015 or abs(y) > BH / 2 + 0.015:
                p = Rb @ Vector((x, y))
                return p.x, p.y
        return bxy(1.15, 0.5)

    # distractor flats on the table (player boards, cards), outside the board
    for i in range(r.randint(0, 4)):
        fl = r.choice(lib.flats)
        x, y = off_board((0.12, 0.35))
        F.add(fl, (x, y, 0.0021 * i), (0, 0, r.uniform(0, 2 * math.pi)))
    # factions in play (rare ones boosted)
    present = {f: CROWD or r.random() < p for f, p in [('marquise', 0.85), ('eyrie', 0.85), ('alliance', 0.85), ('vagabond', 0.85)]}
    cl = [bxy(u, v) for u, v in AS.CLEARINGS]
    spread = AS.CLEARING_R * BW * 0.8
    # buildings / tokens in clearings first (slots), then warriors around them
    if present['marquise']:
        for _ in range(r.randint(0, 9)):
            c = r.choice(cl); F.piece('marquise_building', *c, spread * 0.6, TOP)
        for _ in range(r.randint(0, 6)):
            c = r.choice(cl); F.piece('marquise_wood', *c, spread, TOP)
        if r.random() < 0.7:
            F.piece('marquise_keep_token', *r.choice(cl), spread, TOP)
    if present['eyrie']:
        for _ in range(r.randint(1, 7)):
            F.piece('eyrie_building', *r.choice(cl), spread * 0.6, TOP)
    if present['alliance']:
        for _ in range(r.choices([0, 1, 2, 3], [0.2, 0.35, 0.3, 0.15])[0]):
            F.piece('alliance_building', *r.choice(cl), spread * 0.6, TOP)
        for _ in range(r.randint(1, 10)):
            F.piece('alliance_token', *r.choice(cl), spread, TOP)
    for _ in range(r.randint(0, 4)):
        F.piece('ruins_building', *r.choice(cl), spread * 0.5, TOP, label=False)
    if CROWD:  # big mixed piles: 2-3 clearings with 15-25 warriors of 2-3 factions + buildings/tokens among them
        F.dense = True
        ws = ['marquise_warrior', 'eyrie_warrior', 'alliance_warrior']
        for c in r.sample(cl, r.randint(2, 3)):
            for nm in r.sample(['eyrie_building', 'alliance_building', 'alliance_token', 'marquise_building', 'alliance_token'], 2):
                F.piece(nm, *c, 0.012, TOP)
            fac = r.sample(ws, r.randint(2, 3))
            for _ in range(r.randint(15, 25)):
                F.piece(r.choice(fac), *c, 0.012, TOP)
            if r.random() < 0.6:
                F.piece('vagabond', *c, 0.012, TOP)
            F.focus.setdefault('clearing', c)
        for j in range(r.randint(1, 2)):  # big supply piles off the board
            c = off_board((0.05, 0.15))
            nm = r.choice(ws)
            for _ in range(r.randint(12, 20)):
                F.piece(nm, *c, 0.012, 0)
            F.focus.setdefault('pile', c)
        F.dense = False
    # warriors: clumps in clearings
    nwar = {'marquise_warrior': (0, 25), 'eyrie_warrior': (0, 20), 'alliance_warrior': (0, 10)}
    for name, (a, bmax) in nwar.items():
        if not present[name.split('_')[0]]:
            continue
        n = r.randint(a, bmax)
        while n > 0:
            c = r.choice(cl)
            k = min(n, r.choice([1, 1, 2, 3, 4, 6]))
            for _ in range(k):
                F.piece(name, *c, spread, TOP)
            n -= k
    if present['vagabond']:
        for _ in range(r.choices([1, 2], [0.75, 0.25])[0]):
            F.piece('vagabond', *r.choice(cl), spread, TOP)
        for _ in range(r.randint(0, 5)):  # items in the ruin-item row or near the board
            if r.random() < 0.6:
                F.piece('vagabond_item', *bxy(*r.choice(AS.ITEM_ROW)), 0.004, TOP, label=False)
            else:
                F.piece('vagabond_item', *off_board((0.03, 0.15)), 0.03, 0)
    # score markers on the track (stacked when equal), plus spare markers off-board
    cells = {}
    fs = [f for f in ['marquise', 'eyrie', 'alliance', 'vagabond'] if present[f] or r.random() < 0.3]
    r.shuffle(fs)
    if len(fs) >= 2 and (CROWD or r.random() < 0.3):  # equal scores: 2-4 markers stacked on one cell
        n = r.randint(2, len(fs))
        cells[r.randint(0, 30)] = [f + '_score' for f in fs[:n]]
        fs = fs[n:]
    for f in fs:
        k = r.randint(0, 30) if r.random() < 0.8 else r.randint(0, 3)
        cells.setdefault(k, []).append(f + '_score')
    for k, names in cells.items():
        x, y = bxy(AS.TRACK['x0'] + k * AS.TRACK['dx'] + r.gauss(0, 0.002), AS.TRACK['y'] + r.gauss(0, 0.003))
        z = TOP
        for nm in names:
            z = F.stacked(nm, x, y, z)
        F.occ.append((x, y, 0.009, z))
        if len(names) >= 2:
            F.focus['stack'] = (x, y)
    for _ in range(r.choices([0, 1, 2, 3], [0.6, 0.2, 0.12, 0.08])[0]):
        F.piece(r.choice(['marquise_score', 'eyrie_score', 'alliance_score', 'vagabond_score']), *off_board((0.02, 0.15)), 0.02, 0)
    # dice
    if r.random() < 0.85:
        c = off_board((0.02, 0.12)) if r.random() < 0.5 else r.choice(cl)
        for _ in range(r.choices([1, 2, 3], [0.2, 0.7, 0.1])[0]):
            F.piece('die', *c, 0.03, TOP if on_board(c, Rb, BW, BH) else 0)
    # supply piles off the board
    for name in ['marquise_warrior', 'eyrie_warrior', 'alliance_warrior', 'eyrie_building', 'alliance_token',
                 'alliance_building', 'marquise_building', 'marquise_wood']:
        if r.random() < 0.25:
            c = off_board((0.03, 0.18))
            nmax = 3 if name == 'alliance_building' else 7 if name == 'eyrie_building' else 10
            for _ in range(r.randint(2, nmax)):
                F.piece(name, *c, 0.02, 0)
    return F, BW, BH, Rb


def on_board(c, Rb, BW, BH):
    p = Rb.inverted() @ Vector(c)
    return abs(p.x) < BW / 2 and abs(p.y) < BH / 2


def setup_camera_lights(sc, rnd, BW, BH, Rb, cam, lights, world, focus=None):
    r = rnd
    if r.random() < 0.5:
        W, H, hfov = 1280, 960, math.radians(r.uniform(62, 95))
    else:
        W, H, hfov = 1920, 1080, math.radians(r.uniform(55, 75))
    sc.render.resolution_x, sc.render.resolution_y = W, H
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.angle = hfov
    q = r.random()  # look at: a clearing (where the pieces are), the board centre, or anywhere on the board
    if q < 0.55:
        u, v = r.choice(AS.CLEARINGS)
        u, v = u + r.gauss(0, 0.05), v + r.gauss(0, 0.05)
    else:
        u, v = (0.5, 0.5) if q < 0.7 else (r.uniform(0.05, 0.95), r.uniform(0.05, 0.97))
    t = Rb @ Vector(((u - 0.5) * BW, (0.5 - v) * BH))
    T = Vector((t.x, t.y, 0.003))
    tilt = math.radians(r.uniform(0, 45))
    az = r.uniform(0, 2 * math.pi)
    # visible width at the target, m: mostly board-filling views, 30 % wide whole-table views (tiny pieces, like the scanner)
    vw = math.exp(r.uniform(math.log(0.22), math.log(1.2)) if r.random() < 0.7 else r.uniform(math.log(1.2), math.log(2.6)))
    if VIEWS == 'cycle':  # pilot review: frame k cycles top-down / oblique / close-up oblique
        mode = FRAME_K % 3
        if mode == 0:
            tilt, vw = math.radians(r.uniform(0, 6)), math.exp(r.uniform(math.log(0.35), math.log(1.0)))
        elif mode == 1:
            tilt, vw = math.radians(r.uniform(30, 45)), math.exp(r.uniform(math.log(0.4), math.log(1.2)))
        else:
            tilt, vw = math.radians(r.uniform(30, 45)), r.uniform(0.15, 0.25)
            u, v = r.choice(AS.CLEARINGS)
            t = Rb @ Vector(((u - 0.5) * BW, (0.5 - v) * BH))
            T = Vector((t.x, t.y, 0.003))
    if CROWD and focus:  # frame k cycles: clearing top-down / oblique / close-up, score stack top-down / oblique, pile
        mode = FRAME_K % 6
        key = {0: 'clearing', 1: 'clearing', 2: 'clearing', 3: 'stack', 4: 'stack', 5: 'pile'}[mode]
        x, y = focus.get(key) or focus['clearing']
        T = Vector((x, y, 0.003))
        tilt = math.radians([r.uniform(0, 5), r.uniform(35, 45), r.uniform(35, 45), r.uniform(0, 5), r.uniform(35, 45),
                             r.uniform(30, 45)][mode])
        vw = [r.uniform(0.25, 0.35), r.uniform(0.3, 0.45), r.uniform(0.15, 0.2), r.uniform(0.12, 0.16),
              r.uniform(0.12, 0.16), r.uniform(0.4, 0.6)][mode]
    d = vw / 2 / math.tan(hfov / 2)
    pos = T + d * Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)))
    cam.location = pos
    fwd = (T - pos).normalized()
    roll = r.gauss(0, math.radians(4)) + (r.uniform(0, 2 * math.pi) if tilt < 0.05 else 0)
    cam.rotation_euler = (fwd.to_track_quat('-Z', 'Y').to_matrix() @ Matrix.Rotation(roll, 3, 'Z')).to_euler()
    cam.data.dof.use_dof = False  # DOF blurred + overexposed the close-ups (pilot 2 review)
    cam.data.dof.focus_distance = d
    cam.data.dof.aperture_fstop = r.uniform(1.8, 6)
    # lights: key area light (soft shadows) + optional fill, world ambient; colour temperature
    k = kelvin_rgb(r.uniform(4300, 6300))  # narrow: faction colours must stay recognisable
    key, fill = lights
    el, azl = math.radians(r.uniform(30, 85)), r.uniform(0, 2 * math.pi)
    dist = r.uniform(1.2, 2.5)
    key.location = (dist * math.cos(el) * math.cos(azl), dist * math.cos(el) * math.sin(azl), dist * math.sin(el))
    key.rotation_euler = (-key.location).to_track_quat('-Z', 'Y').to_euler()
    key.data.size = r.uniform(0.1, 1.8)
    key.data.energy = r.uniform(8, 40) * dist ** 2
    key.data.color = k
    fill.hide_render = r.random() < 0.5
    el2, az2 = math.radians(r.uniform(20, 70)), r.uniform(0, 2 * math.pi)
    fill.location = (2 * math.cos(el2) * math.cos(az2), 2 * math.cos(el2) * math.sin(az2), 2 * math.sin(el2))
    fill.rotation_euler = (-fill.location).to_track_quat('-Z', 'Y').to_euler()
    fill.data.size = r.uniform(0.5, 2.5)
    fill.data.energy = r.uniform(10, 60)
    fill.data.color = kelvin_rgb(r.uniform(4500, 6800))
    bg = world.node_tree.nodes['Background']
    kw = kelvin_rgb(r.uniform(5500, 7000))
    bg.inputs['Color'].default_value = (*kw, 1)
    bg.inputs['Strength'].default_value = r.uniform(0.05, 0.4)
    sc.view_settings.view_transform = r.choice(['Standard'] * 5 + ['AgX'])
    sc.view_settings.exposure = r.gauss(-0.1, 0.25)
    sc.cycles.samples = r.choice([32, 48, 64])
    return W, H


def project(sc, cam, ob, W, H, dg):
    ev = ob.evaluated_get(dg)
    me = ev.to_mesh()
    M = ob.matrix_world
    pts, behind = [], False
    for v in me.vertices:
        p = world_to_camera_view(sc, cam, M @ v.co)
        if p.z <= 0:
            behind = True
        pts.append((p.x * W, (1 - p.y) * H))
    ev.to_mesh_clear()
    hull = [pts[i] for i in convex_hull_2d(pts)]
    return [[round(x, 1), round(y, 1)] for x, y in hull], behind


# ---------------------------------------------------------------- v7: scene types, decor, room, light presets, descriptions
# (SYNTHETIC_V7=1) maximum variety for dataset v7; every frame also gets a one-line Ukrainian description + "scene" params
SCENES_V7 = [  # type, weight, description (uk), camera focus preference
    ('normal', 0.20, 'звичайна партія в розпалі', 'any'),
    ('clearing_all', 0.08, 'галявина з усіма типами фігурок', 'clearing'),
    ('cats_birds_crowd', 0.09, 'скупчення котів і птахів, між ними гнізда птахів', 'clearing'),
    ('alliance_spread', 0.07, 'Альянс по всій мапі, всюди жетони симпатії', 'any'),
    ('score_stacks', 0.07, 'стопки маркерів очок на треку', 'stack'),
    ('supply_piles', 0.07, 'купки запасу фігурок біля дошки', 'pile'),
    ('dice_roll', 0.06, 'кидок кубиків у бою', 'dice'),
    ('vagabond_closeup', 0.07, 'Єнот крупним планом', 'vagabond'),
    ('empty_setup', 0.06, 'порожня дошка або розставлення на початку гри', 'any'),
    ('cluttered_table', 0.08, 'дуже захаращений стіл', 'any'),
    ('mixed_crowd', 0.08, 'великі змішані купи воїнів', 'clearing'),
    ('late_game', 0.07, 'пізня гра, дошка заповнена фігурками', 'any'),
]
FACTION_UK = {'marquise': 'коти', 'eyrie': 'птахи', 'alliance': 'Альянс', 'vagabond': 'Єнот'}
LIGHTS_V7 = [('daylight_window', 0.22, 'денне світло з вікна'), ('warm_lamp', 0.17, 'тепле світло лампи'),
             ('overhead_office', 0.20, 'офісне світло згори'), ('hard_spot', 0.13, 'одне жорстке точкове світло'),
             ('dim_evening', 0.12, 'приглушене вечірнє світло'), ('mixed', 0.16, 'змішане світло: вікно й лампа')]
DECOR_UK = {'mug': 'чашка', 'glass': 'склянка', 'phone': 'телефон', 'pen': 'ручка', 'notebook': 'блокнот',
            'game_box': 'коробка гри', 'box_lid': 'кришка коробки', 'coaster': 'підставка під чашку',
            'bowl': 'миска із закусками', 'other_dice': 'кубики інших ігор', 'other_tokens': 'жетони інших ігор',
            'lamp': 'настільна лампа', 'cable': 'кабель', 'plant': 'вазон', 'spectacles': 'окуляри',
            'boards_cards': 'планшети фракцій і картки'}
TABLE_UK = {'wood': 'дерев\'яний стіл', 'cloth': 'стіл під тканиною', 'plain': 'однотонний стіл',
            'plastic': 'пластиковий стіл', 'stone': 'кам\'яна стільниця'}
VIEW_UK = {'top': 'згори', 'oblique': 'під кутом', 'steep': 'низько, під гострим кутом'}
SCALE_UK = {'closeup': 'крупний план', 'clearing': 'одна галявина', 'board': 'вся дошка', 'table': 'увесь стіл'}


def wchoice(r, items):
    return r.choices(items, weights=[it[1] for it in items])[0]


def mat(name, color, rough=0.5, metal=0.0, transmission=0.0, emission=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    p = m.node_tree.nodes['Principled BSDF']
    p.inputs['Base Color'].default_value = (*color, 1)
    p.inputs['Roughness'].default_value = rough
    p.inputs['Metallic'].default_value = metal
    if transmission:
        p.inputs['Transmission Weight'].default_value = transmission
        p.inputs['IOR'].default_value = 1.45
    if emission:
        p.inputs['Emission Color'].default_value = (*color, 1)
        p.inputs['Emission Strength'].default_value = emission
    return m


def bm_obj(name, bm, mats, coll):
    me = bpy.data.meshes.new(name)
    bm.normal_update()
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    for m in mats:
        me.materials.append(m)
    coll.objects.link(ob)
    return ob


def cyl(bm, r1, r2, h, z0=0.0, seg=32, mi=0, x=0.0, y=0.0):
    res = bmesh.ops.create_cone(bm, cap_ends=True, segments=seg, radius1=r1, radius2=r2, depth=h,
                                matrix=Matrix.Translation((x, y, z0 + h / 2)))
    for f in {f for v in res['verts'] for f in v.link_faces}:
        f.material_index = mi


def box(bm, sx, sy, sz, z0=0.0, mi=0, x=0.0, y=0.0):
    res = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((x, y, z0 + sz / 2)) @ Matrix.Diagonal((sx, sy, sz, 1)))
    for f in {f for v in res['verts'] for f in v.link_faces}:
        f.material_index = mi


def sphere(bm, rad, x, y, z, sx=1, sy=1, sz=1, mi=0, seg=12):
    res = bmesh.ops.create_uvsphere(bm, u_segments=seg, v_segments=seg // 2, radius=rad,
                                    matrix=Matrix.Translation((x, y, z)) @ Matrix.Diagonal((sx, sy, sz, 1)))
    for f in {f for v in res['verts'] for f in v.link_faces}:
        f.material_index = mi


def bevel(ob, w, seg=2):
    b = ob.modifiers.new('bevel', 'BEVEL')
    b.width = w
    b.segments = seg
    b.limit_method = 'ANGLE'
    return ob


class Decor:
    """procedural props (no labels): name -> list of (template object, footprint radius m)"""

    def __init__(self, coll, lib):
        rr = random.Random(11)
        self.t = {}
        ceramic = [(0.8, 0.8, 0.78), (0.6, 0.08, 0.06), (0.1, 0.2, 0.45), (0.85, 0.7, 0.2), (0.05, 0.05, 0.05), (0.3, 0.5, 0.35)]

        def add(name, ob, rad):
            self.t.setdefault(name, []).append((ob, rad))

        for i, c in enumerate(ceramic):  # mug: body + coffee + handle
            bm = bmesh.new()
            cyl(bm, 0.04, 0.04, 0.095)
            cyl(bm, 0.036, 0.036, 0.002, z0=0.082, mi=1)
            res = bmesh.ops.create_cone(bm, cap_ends=True, segments=12, radius1=0.006, radius2=0.006, depth=0.05,
                                        matrix=Matrix.Translation((0.05, 0, 0.05)))
            add('mug', bevel(bm_obj(f'mug{i}', bm, [mat(f'mug{i}', c, 0.2), mat('coffee', (0.08, 0.03, 0.01), 0.1)], coll), 0.002), 0.055)
        for i in range(2):
            bm = bmesh.new()
            cyl(bm, 0.033, 0.03, 0.11)
            cyl(bm, 0.03, 0.03, 0.06, z0=0.004, mi=1)
            add('glass', bm_obj(f'glass{i}', bm, [mat('glass', (0.95, 0.97, 1.0), 0.02, transmission=1.0),
                                                  mat('drink', [(0.9, 0.85, 0.6), (0.35, 0.1, 0.05)][i], 0.05, transmission=0.6)], coll), 0.04)
        for i, c in enumerate([(0.02, 0.02, 0.02), (0.6, 0.6, 0.62), (0.15, 0.2, 0.35)]):
            bm = bmesh.new()
            box(bm, 0.075, 0.155, 0.008)
            box(bm, 0.068, 0.145, 0.0005, z0=0.008, mi=1)
            add('phone', bevel(bm_obj(f'phone{i}', bm, [mat(f'phone{i}', c, 0.3, 0.6), mat('screen', (0.01, 0.01, 0.015), 0.05)], coll), 0.003), 0.085)
        for i, c in enumerate([(0.05, 0.1, 0.5), (0.02, 0.02, 0.02), (0.6, 0.05, 0.05), (0.8, 0.8, 0.8)]):
            bm = bmesh.new()
            res = bmesh.ops.create_cone(bm, cap_ends=True, segments=10, radius1=0.0045, radius2=0.0045, depth=0.14,
                                        matrix=Matrix.Translation((0, 0, 0.0045)) @ Matrix.Rotation(math.pi / 2, 4, 'Y'))
            add('pen', bm_obj(f'pen{i}', bm, [mat(f'pen{i}', c, 0.3)], coll), 0.07)
        for i, c in enumerate([(0.05, 0.05, 0.05), (0.5, 0.1, 0.1), (0.1, 0.3, 0.15), (0.7, 0.6, 0.4), (0.2, 0.3, 0.6)]):
            bm = bmesh.new()
            box(bm, 0.15, 0.21, 0.012)
            box(bm, 0.145, 0.205, 0.008, z0=0.002, x=0.004, mi=1)
            add('notebook', bevel(bm_obj(f'nb{i}', bm, [mat(f'nb{i}', c, 0.6), mat('paper', (0.85, 0.84, 0.8), 0.8)], coll), 0.001), 0.13)
        # game box and lid: no box art in the mods -> plain coloured box with a simple stripe / checker pattern (never the map)
        for i, (c1, c2) in enumerate([((0.55, 0.12, 0.08), (0.75, 0.6, 0.3)), ((0.1, 0.2, 0.35), (0.8, 0.8, 0.75)),
                                      ((0.15, 0.3, 0.12), (0.6, 0.5, 0.3)), ((0.08, 0.08, 0.08), (0.7, 0.55, 0.15))]):
            mt = mat(f'boxtop{i}', c1, 0.5)
            nt = mt.node_tree
            pat = nt.nodes.new('ShaderNodeTexChecker' if i % 2 else 'ShaderNodeTexWave')
            pat.inputs['Scale'].default_value = 3.0 if i % 2 else 2.0
            if i % 2:
                pat.inputs['Color1'].default_value = (*c1, 1)
                pat.inputs['Color2'].default_value = (*c2, 1)
                nt.links.new(pat.outputs['Color'], nt.nodes['Principled BSDF'].inputs['Base Color'])
            else:
                rp = nt.nodes.new('ShaderNodeValToRGB')
                rp.color_ramp.elements[0].color = (*c1, 1)
                rp.color_ramp.elements[1].color = (*c2, 1)
                rp.color_ramp.interpolation = 'CONSTANT'
                rp.color_ramp.elements[1].position = 0.8
                nt.links.new(pat.outputs['Fac'], rp.inputs['Fac'])
                nt.links.new(rp.outputs['Color'], nt.nodes['Principled BSDF'].inputs['Base Color'])
            ms = mat(f'boxside{i}', c1, 0.5)
            for h, nm in [(0.075, 'game_box'), (0.03, 'box_lid')]:
                ob = prism(f'{nm}{i}', outline('rect', (0.28, 0.28)), h, [mt, ms, ms], coll, bevel=0.002)
                add(nm, ob, 0.2)
        for i in range(2):
            bm = bmesh.new()
            cyl(bm, 0.05, 0.05, 0.004, seg=40)
            add('coaster', bm_obj(f'coaster{i}', bm, [mat(f'cork{i}', [(0.45, 0.3, 0.17), (0.3, 0.3, 0.32)][i], 0.9)], coll), 0.05)
        for i, c in enumerate([(0.85, 0.85, 0.82), (0.2, 0.35, 0.6)]):
            bm = bmesh.new()
            sphere(bm, 0.07, 0, 0, 0.035, sz=0.5, seg=24)
            for j in range(14):
                sphere(bm, 0.009, rr.uniform(-0.035, 0.035), rr.uniform(-0.035, 0.035), 0.055 + rr.uniform(0, 0.01), mi=1, seg=8)
            add('bowl', bm_obj(f'bowl{i}', bm, [mat(f'bowl{i}', c, 0.25), mat('snack', (0.75, 0.5, 0.15), 0.6)], coll), 0.075)
        for i, c in enumerate([(0.7, 0.05, 0.05), (0.05, 0.4, 0.1), (0.02, 0.02, 0.02), (0.1, 0.2, 0.7), (0.9, 0.6, 0.05)]):
            # other games' dice: coloured d6 cubes and d20s, never white, never a D12 with 0-3
            bm = bmesh.new()
            if i % 2 == 0:
                box(bm, 0.016, 0.016, 0.016)
                ob = bevel(bm_obj(f'odie{i}', bm, [mat(f'odie{i}', c, 0.3)], coll), 0.002)
            else:
                bmesh.ops.create_icosphere(bm, subdivisions=1, radius=0.011, matrix=Matrix.Translation((0, 0, 0.0)))
                ob = bm_obj(f'odie{i}', bm, [mat(f'odie{i}', c, 0.25)], coll)
            add('other_dice', ob, 0.012)
            bm = bmesh.new()
            if i % 2:
                cyl(bm, 0.011, 0.011, 0.004, seg=20)
            else:
                box(bm, 0.009, 0.009, 0.009)
            add('other_tokens', bm_obj(f'otok{i}', bm, [mat(f'otok{i}', c, 0.5)], coll), 0.012)
        for i, c in enumerate([(0.05, 0.05, 0.05), (0.75, 0.75, 0.72)]):
            bm = bmesh.new()
            cyl(bm, 0.08, 0.075, 0.025, seg=40)
            cyl(bm, 0.008, 0.008, 0.45, z0=0.025)
            cyl(bm, 0.03, 0.08, 0.1, z0=0.45, mi=0)
            add('lamp', bm_obj(f'lamp{i}', bm, [mat(f'lamp{i}', c, 0.3, 0.5)], coll), 0.09)
        for i, c in enumerate([(0.02, 0.02, 0.02), (0.85, 0.85, 0.85)]):
            cu = bpy.data.curves.new(f'cable{i}', 'CURVE')
            cu.dimensions = '3D'
            cu.bevel_depth = 0.0025
            sp = cu.splines.new('BEZIER')
            sp.bezier_points.add(5)
            x, y = 0.0, 0.0
            for p in sp.bezier_points:
                p.co = (x, y, 0.0025)
                p.handle_left_type = p.handle_right_type = 'AUTO'
                x += rr.uniform(0.06, 0.12)
                y += rr.uniform(-0.08, 0.08)
            ob = bpy.data.objects.new(f'cable{i}', cu)
            cu.materials.append(mat(f'cable{i}', c, 0.4))
            coll.objects.link(ob)
            add('cable', ob, 0.0)
        bm = bmesh.new()
        cyl(bm, 0.06, 0.045, 0.1, seg=24)
        for j in range(16):
            a, el = rr.uniform(0, 2 * math.pi), rr.uniform(0.2, 1.2)
            sphere(bm, 0.03, 0.04 * math.cos(a), 0.04 * math.sin(a), 0.12 + 0.05 * el, sx=1.6, sy=0.6, sz=0.25, mi=1, seg=10)
        add('plant', bm_obj('plant', bm, [mat('pot', (0.55, 0.25, 0.12), 0.8), mat('leaf', (0.05, 0.3, 0.06), 0.5)], coll), 0.09)
        bm = bmesh.new()
        for sx in (-0.03, 0.03):
            bmesh.ops.create_cone(bm, cap_ends=False, segments=24, radius1=0.024, radius2=0.024, depth=0.003,
                                  matrix=Matrix.Translation((sx, 0, 0.012)) @ Matrix.Rotation(math.pi / 2, 4, 'X'))
        box(bm, 0.012, 0.002, 0.002, z0=0.02)
        box(bm, 0.002, 0.13, 0.002, z0=0.012, x=-0.054, y=0.065)
        box(bm, 0.002, 0.13, 0.002, z0=0.012, x=0.054, y=0.065)
        add('spectacles', bm_obj('spectacles', bm, [mat('frame', (0.05, 0.04, 0.03), 0.3)], coll), 0.08)
        self.flats = lib.flats


def room_setup(sc, coll):
    """floor + 4 walls + a window (emissive) built once; colours re-rolled per frame"""
    objs = {}
    bpy.ops.mesh.primitive_plane_add(size=12, location=(0, 0, -0.75))
    objs['floor'] = bpy.context.active_object
    for i, (x, y, rz) in enumerate([(3.2, 0, math.pi / 2), (-3.2, 0, math.pi / 2), (0, 3.2, 0), (0, -3.2, 0)]):
        bpy.ops.mesh.primitive_plane_add(size=1, location=(x, y, 0.75), rotation=(math.pi / 2, 0, rz))
        w = bpy.context.active_object
        w.scale = (6.4, 3.0, 1)
        objs[f'wall{i}'] = w
    bpy.ops.mesh.primitive_plane_add(size=1, location=(3.19, 0.6, 0.9), rotation=(math.pi / 2, 0, math.pi / 2))
    win = bpy.context.active_object
    win.scale = (1.4, 1.2, 1)
    objs['window'] = win
    objs['floor'].data.materials.append(mat('floor', (0.3, 0.25, 0.2), 0.6))
    wm = mat('wall', (0.7, 0.7, 0.68), 0.9)
    for i in range(4):
        objs[f'wall{i}'].data.materials.append(wm)
    win.data.materials.append(mat('window', (0.9, 0.95, 1.0), 0.5, emission=3.0))
    for o in objs.values():
        o.visible_shadow = False
    return objs


def table_v7(r, table):
    kind = r.choices(['wood', 'cloth', 'plain', 'plastic', 'stone'], [0.4, 0.15, 0.15, 0.15, 0.15])[0]
    m = table_material(r, kind if kind in ('wood', 'cloth', 'plain') else 'plain')
    nt = m.node_tree
    p = [n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'][0]
    if kind == 'plastic':
        g = r.uniform(0.3, 0.85)
        ramp = [n for n in nt.nodes if n.type == 'VALTORGB'][0]
        ramp.color_ramp.elements[0].color = (g * 0.97, g * 0.97, g * 0.95, 1)
        ramp.color_ramp.elements[1].color = (g, g, g * 0.98, 1)
        p.inputs['Roughness'].default_value = r.uniform(0.15, 0.4)
    elif kind == 'stone':  # marble-ish: voronoi veins over grey / beige
        g = r.uniform(0.25, 0.75)
        tc = [n for n in nt.nodes if n.type == 'TEX_COORD'][0]
        vo = nt.nodes.new('ShaderNodeTexVoronoi')
        vo.feature = 'DISTANCE_TO_EDGE'
        vo.inputs['Scale'].default_value = r.uniform(3, 10)
        nt.links.new(tc.outputs['Object'], vo.inputs['Vector'])
        rp = nt.nodes.new('ShaderNodeValToRGB')
        rp.color_ramp.elements[0].color = (g * 0.6, g * 0.6, g * 0.62, 1)
        rp.color_ramp.elements[0].position = 0.0
        rp.color_ramp.elements[1].color = (g, g * 0.98, g * 0.95, 1)
        rp.color_ramp.elements[1].position = 0.06
        nt.links.new(vo.outputs['Distance'], rp.inputs['Fac'])
        nt.links.new(rp.outputs['Color'], p.inputs['Base Color'])
        p.inputs['Roughness'].default_value = r.uniform(0.15, 0.45)
    table.data.materials[0] = m
    return kind


def build_v7(sc, lib, decor, r, table, room):
    F = FrameV7(sc, lib, r)
    stype, _, sdesc, focus_pref = wchoice(r, SCENES_V7)
    # table (size, position relative to the board, material), room colours
    tw, td = r.uniform(1.3, 2.2), r.uniform(1.0, 1.5)
    ox, oy = r.uniform(-(tw / 2 - 0.42), tw / 2 - 0.42), r.uniform(-(td / 2 - 0.4), td / 2 - 0.4)
    table.scale = (tw / 6, td / 6, 1)
    table.location = (ox, oy, -0.0001)
    tkind = table_v7(r, table)
    room['floor'].data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = \
        (*[r.uniform(0.05, 0.4) * k for k in (1, 0.85, 0.7)], 1)
    g = r.uniform(0.3, 0.85)
    room['wall0'].data.materials[0].node_tree.nodes['Principled BSDF'].inputs['Base Color'].default_value = \
        (g * r.uniform(0.9, 1.05), g * r.uniform(0.9, 1.05), g * r.uniform(0.85, 1.0), 1)

    board, BW, BH = lib.maps['6338f1d3ca32']
    byaw = r.uniform(0, 2 * math.pi)
    F.add(board, (0, 0, 0), (0, 0, byaw))
    hsv = board.data.materials[0].node_tree.nodes['HSV']
    hsv.inputs['Saturation'].default_value = r.uniform(0.75, 1.05)
    hsv.inputs['Value'].default_value = r.uniform(0.85, 1.1)
    Rb = Matrix.Rotation(byaw, 2)
    TOP = 0.003

    def bxy(u, v):
        p = Rb @ Vector(((u - 0.5) * BW, (0.5 - v) * BH))
        return p.x, p.y

    F.add_solid([bxy(0, 0), bxy(1, 0), bxy(1, 1), bxy(0, 1)], 0.0, TOP)  # the board: pieces sit on it, decor stays off it

    def on_table(x, y, m=0.03):
        return abs(x - ox) < tw / 2 - m and abs(y - oy) < td / 2 - m

    def off_board(dist=(0.04, 0.2)):
        for _ in range(80):
            side = r.random() * 2 * math.pi
            d = r.uniform(*dist)
            x, y = (BW / 2 + d) * math.cos(side), (BH / 2 + d) * math.sin(side)
            x = max(-BW / 2 - dist[1], min(BW / 2 + dist[1], x))
            y = max(-BH / 2 - dist[1], min(BH / 2 + dist[1], y))
            if abs(x) > BW / 2 + 0.015 or abs(y) > BH / 2 + 0.015:
                p = Rb @ Vector((x, y))
                if on_table(p.x, p.y, 0.06):
                    return p.x, p.y
        return None

    # factions: 1-4 in any mix, scene types force the ones they need
    need = {'cats_birds_crowd': ['marquise', 'eyrie'], 'alliance_spread': ['alliance'], 'vagabond_closeup': ['vagabond']}.get(stype, [])
    allf = ['marquise', 'eyrie', 'alliance', 'vagabond']
    nf = r.choices([1, 2, 3, 4], [0.12, 0.25, 0.3, 0.33])[0]
    fs = set(need) | set(r.sample(allf, nf))
    present = {f: f in fs for f in allf}
    dens = {'empty_setup': r.uniform(0.0, 0.2), 'late_game': r.uniform(1.1, 1.6), 'cluttered_table': r.uniform(0.3, 1.0)}.get(
        stype, r.uniform(0.25, 1.1))
    cl = [bxy(u, v) for u, v in AS.CLEARINGS]
    spread = AS.CLEARING_R * BW * 0.8
    focus = {}

    def n_(a, b):
        return int(round(r.randint(a, b) * dens))

    # decor first (off the board), so that pieces avoid it
    nd = r.randint(8, 15) if stype == 'cluttered_table' else r.choices([0, 1, 2, 3, 4, 5], [0.12, 0.2, 0.22, 0.2, 0.15, 0.11])[0]
    decor_used = []
    for i in range(nd):
        name = r.choice(list(decor.t) + ['boards_cards', 'boards_cards'])
        xy = off_board((0.08, 0.45))
        if not xy:
            continue
        Rz = Matrix.Rotation(r.uniform(0, 2 * math.pi), 3, 'Z')
        if name == 'boards_cards':
            ok = F.put(r.choice(lib.flats), Rz, *xy, 0.05, 0.0)
        else:
            tmpl, rad = r.choice(decor.t[name])
            ok = F.put(tmpl, Rz, *xy, 0.05, 0.0)
            if ok and name in ('other_dice', 'other_tokens'):  # a few of them
                for _ in range(r.randint(1, 5)):
                    t2, _ = r.choice(decor.t[name])
                    F.put(t2, Matrix.Rotation(r.uniform(0, 6.3), 3, 'Z'), *xy, 0.03, 0.0)
        if ok:
            decor_used.append(name)

    # board content, scaled by density
    if present['marquise']:
        for _ in range(n_(0, 9)):
            F.pc('marquise_building', *r.choice(cl), spread * 0.6, TOP)
        for _ in range(n_(0, 6)):
            F.pc('marquise_wood', *r.choice(cl), spread, TOP)
        if r.random() < 0.7:
            F.pc('marquise_keep_token', *r.choice(cl), spread, TOP)
    if present['eyrie']:
        for _ in range(max(1, n_(1, 7))):
            F.pc('eyrie_building', *r.choice(cl), spread * 0.6, TOP)
    if present['alliance']:
        for _ in range(min(3, n_(0, 3))):
            F.pc('alliance_building', *r.choice(cl), spread * 0.6, TOP)
        for _ in range(n_(1, 10)):
            F.pc('alliance_token', *r.choice(cl), spread, TOP)
    for _ in range(r.randint(0, 4)):
        F.pc('ruins_building', *r.choice(cl), spread * 0.5, TOP, label=False)

    # scene-type specials (placed before the generic warriors so they get their space)
    F.dense = True
    if stype in ('clearing_all', 'cats_birds_crowd', 'mixed_crowd', 'dice_roll', 'vagabond_closeup'):
        c = r.choice(cl)
        focus['clearing'] = c
        if stype == 'clearing_all':
            for nm in ['marquise_warrior', 'eyrie_warrior', 'alliance_warrior', 'vagabond', 'eyrie_building',
                       'alliance_building', 'alliance_token', 'marquise_building', 'marquise_wood', 'die']:
                for _ in range(r.randint(1, 3) if nm.endswith('warrior') else 1):
                    F.pc(nm, *c, 0.015, TOP)
        elif stype == 'cats_birds_crowd':
            for c2 in [c] + r.sample(cl, r.randint(0, 2)):
                for _ in range(r.randint(1, 3)):
                    F.pc('eyrie_building', *c2, 0.012, TOP)
                for _ in range(r.randint(10, 22)):
                    F.pc(r.choice(['marquise_warrior', 'eyrie_warrior']), *c2, 0.012, TOP)
        elif stype == 'mixed_crowd':
            ws = ['marquise_warrior', 'eyrie_warrior', 'alliance_warrior']
            for c2 in [c] + r.sample(cl, r.randint(1, 2)):
                for nm in r.sample(['eyrie_building', 'alliance_building', 'alliance_token', 'marquise_building'], 2):
                    F.pc(nm, *c2, 0.012, TOP)
                fac = r.sample(ws, r.randint(2, 3))
                for _ in range(r.randint(15, 25)):
                    F.pc(r.choice(fac), *c2, 0.012, TOP)
        elif stype == 'dice_roll':
            for _ in range(r.randint(2, 6)):
                F.pc(r.choice([f + '_warrior' for f in ('marquise', 'eyrie', 'alliance') if present[f]] or ['marquise_warrior']),
                        *c, 0.012, TOP)
            dc = c if r.random() < 0.5 else (off_board((0.03, 0.12)) or c)
            for _ in range(2):
                F.pc('die', *dc, 0.03, TOP if on_board(dc, Rb, BW, BH) else 0)
            focus['dice'] = dc
        elif stype == 'vagabond_closeup':
            F.pc('vagabond', *c, 0.008, TOP)
            focus['vagabond'] = c
            for _ in range(r.randint(0, 5)):
                F.pc(r.choice(['marquise_warrior', 'eyrie_warrior', 'alliance_warrior', 'alliance_token', 'eyrie_building']),
                        *c, 0.015, TOP)
    if stype == 'alliance_spread':
        for c2 in r.sample(cl, r.randint(6, 10)):
            F.pc('alliance_token', *c2, spread, TOP)
            if r.random() < 0.4:
                F.pc('alliance_warrior', *c2, spread, TOP)
    if stype in ('supply_piles', 'mixed_crowd', 'cluttered_table'):
        for j in range(r.randint(1, 3) if stype == 'supply_piles' else r.randint(0, 1)):
            c2 = off_board((0.05, 0.15))
            if not c2:
                continue
            nm = r.choice(['marquise_warrior', 'eyrie_warrior', 'alliance_warrior', 'alliance_token', 'eyrie_building'])
            nmax = {'eyrie_building': 7, 'alliance_token': 10}.get(nm, 20)
            for _ in range(r.randint(min(8, nmax), nmax)):
                F.pc(nm, *c2, 0.012, 0)
            focus.setdefault('pile', c2)
    F.dense = False

    # generic warriors in clumps
    if stype != 'empty_setup':
        for name, (a, bmax) in {'marquise_warrior': (0, 25), 'eyrie_warrior': (0, 20), 'alliance_warrior': (0, 10)}.items():
            if not present[name.split('_')[0]]:
                continue
            n = n_(a, bmax)
            while n > 0:
                c = r.choice(cl)
                k = min(n, r.choice([1, 1, 2, 3, 4, 6]))
                for _ in range(k):
                    F.pc(name, *c, spread, TOP)
                n -= k
    else:  # setup: one cat warrior per clearing, a few roosts, most markers at 0
        if present['marquise']:
            for c in r.sample(cl, r.randint(0, len(cl))):
                F.pc('marquise_warrior', *c, spread * 0.5, TOP)
    if present['vagabond'] and stype != 'vagabond_closeup':
        for _ in range(r.choices([1, 2], [0.8, 0.2])[0]):
            F.pc('vagabond', *r.choice(cl), spread, TOP)
    if present['vagabond']:
        for _ in range(r.randint(0, 5)):
            F.pc('vagabond_item', *bxy(*r.choice(AS.ITEM_ROW)), 0.004, TOP, label=False)

    # score markers: stacks for equal scores (always in score_stacks / setup at 0)
    cells = {}
    sf = [f for f in allf if present[f]]
    r.shuffle(sf)
    if stype == 'empty_setup' and r.random() < 0.6:
        cells[0] = [f + '_score' for f in sf]
        sf = []
    elif len(sf) >= 2 and (stype == 'score_stacks' or r.random() < 0.3):
        n = r.randint(2, len(sf))
        cells[r.randint(0, 30)] = [f + '_score' for f in sf[:n]]
        sf = sf[n:]
    for f in sf:
        cells.setdefault(r.randint(0, 30) if r.random() < 0.8 else r.randint(0, 3), []).append(f + '_score')
    for k, names in cells.items():
        x, y = bxy(AS.TRACK['x0'] + k * AS.TRACK['dx'] + r.gauss(0, 0.002), AS.TRACK['y'] + r.gauss(0, 0.003))
        z = TOP
        for nm in names:
            z = F.stk(nm, x, y, z) if z is not None else None
        if len(names) >= 2 or (stype == 'score_stacks' and 'stack' not in focus):
            focus['stack'] = (x, y)
    # dice elsewhere
    if stype != 'dice_roll' and r.random() < 0.6:
        c = (off_board((0.02, 0.12)) if r.random() < 0.5 else None) or r.choice(cl)
        for _ in range(r.choices([1, 2, 3], [0.3, 0.6, 0.1])[0]):
            F.pc('die', *c, 0.03, TOP if on_board(c, Rb, BW, BH) else 0)
    # small supply piles
    for name in ['marquise_warrior', 'eyrie_warrior', 'alliance_warrior', 'eyrie_building', 'alliance_token', 'marquise_building']:
        if present[name.split('_')[0]] and r.random() < 0.15:
            c = off_board((0.03, 0.18))
            if c:
                for _ in range(r.randint(2, 6)):
                    F.pc(name, *c, 0.02, 0)
    F.focus = focus
    scene = dict(type=stype, factions=[f for f in allf if present[f]], density=round(dens, 2), decor=decor_used,
                 table=tkind)
    return F, BW, BH, Rb, scene, sdesc, focus_pref


def camera_v7(sc, r, BW, BH, Rb, cam, focus, focus_pref, scene):
    if r.random() < 0.5:
        W, H, hfov = 1280, 960, math.radians(r.uniform(60, 95))
    else:
        W, H, hfov = 1920, 1080, math.radians(r.uniform(55, 75))
    sc.render.resolution_x, sc.render.resolution_y = W, H
    cam.data.sensor_fit = 'HORIZONTAL'
    cam.data.angle = hfov
    view = r.choices(['top', 'oblique', 'steep'], [0.3, 0.45, 0.25])[0]
    tilt = math.radians({'top': r.uniform(0, 10), 'oblique': r.uniform(15, 45), 'steep': r.uniform(45, 60)}[view])
    key = {'clearing': 'clearing', 'stack': 'stack', 'pile': 'pile', 'dice': 'dice', 'vagabond': 'vagabond'}.get(focus_pref)
    has_focus = key in focus
    scale = r.choices(['closeup', 'clearing', 'board', 'table'], [0.35, 0.35, 0.18, 0.12] if has_focus else [0.15, 0.3, 0.37, 0.18])[0]
    vw = {'closeup': r.uniform(0.12, 0.25), 'clearing': r.uniform(0.25, 0.45), 'board': r.uniform(0.5, 1.1),
          'table': math.exp(r.uniform(math.log(1.1), math.log(2.6)))}[scale]
    if has_focus and scale in ('closeup', 'clearing'):
        x, y = focus[key]
        T = Vector((x + r.gauss(0, 0.01), y + r.gauss(0, 0.01), 0.003))
    elif scale in ('closeup', 'clearing'):
        u, v = r.choice(AS.CLEARINGS) if r.random() < 0.8 else (AS.TRACK['x0'] + r.randint(0, 30) * AS.TRACK['dx'], AS.TRACK['y'])
        t = Rb @ Vector(((u - 0.5) * BW, (0.5 - v) * BH))
        T = Vector((t.x, t.y, 0.003))
    else:
        u, v = (0.5 + r.gauss(0, 0.1), 0.5 + r.gauss(0, 0.1))
        t = Rb @ Vector(((u - 0.5) * BW, (0.5 - v) * BH))
        T = Vector((t.x, t.y, 0.003))
    az = r.uniform(0, 2 * math.pi)
    d = vw / 2 / math.tan(hfov / 2)
    for _ in range(20):  # keep the camera inside the room (walls at 3.2 m)
        pos = T + d * Vector((math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)))
        if abs(pos.x) < 2.9 and abs(pos.y) < 2.9:
            break
        tilt *= 0.85
    cam.location = pos
    fwd = (T - pos).normalized()
    roll = r.gauss(0, math.radians(3)) + (r.uniform(0, 2 * math.pi) if view == 'top' else 0)
    cam.rotation_euler = (fwd.to_track_quat('-Z', 'Y').to_matrix() @ Matrix.Rotation(roll, 3, 'Z')).to_euler()
    cam.data.dof.use_dof = False
    scene['view'] = dict(kind=view, scale=scale, tilt_deg=round(math.degrees(tilt), 1), visible_width_m=round(vw, 3),
                         hfov_deg=round(math.degrees(hfov), 1), resolution=[W, H], room_visible=bool(view != 'top' and scale == 'table'))
    return W, H


def lights_v7(sc, r, lights, world, room, scene):
    key, fill = lights
    preset, _, ldesc = wchoice(r, LIGHTS_V7)

    def place(L, el, az, dist, size, energy_k, temp):
        el, az = math.radians(el), az
        L.location = (dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el))
        L.rotation_euler = (-L.location).to_track_quat('-Z', 'Y').to_euler()
        L.data.size = size
        L.data.energy = energy_k * dist ** 2
        L.data.color = kelvin_rgb(temp)
        L.hide_render = False

    az = r.uniform(0, 2 * math.pi)
    fill.hide_render = True
    ex = r.gauss(-0.1, 0.2)
    win = room['window']
    win.hide_render = True
    if preset == 'daylight_window':
        t = r.uniform(5600, 6500)
        place(key, r.uniform(15, 40), az, r.uniform(2.0, 2.8), r.uniform(1.5, 2.5), r.uniform(15, 40), t)
        wst, wt = r.uniform(0.2, 0.5), 6500
        win.hide_render = False
    elif preset == 'warm_lamp':
        t = r.uniform(4000, 4600)
        place(key, r.uniform(45, 75), az, r.uniform(0.7, 1.3), r.uniform(0.15, 0.35), r.uniform(10, 30), t)
        wst, wt = r.uniform(0.03, 0.12), 4800
    elif preset == 'overhead_office':
        t = r.uniform(4800, 5800)
        place(key, r.uniform(80, 90), az, r.uniform(1.5, 2.2), r.uniform(1.0, 2.0), r.uniform(12, 35), t)
        wst, wt = r.uniform(0.15, 0.35), 5800
    elif preset == 'hard_spot':
        t = r.uniform(4500, 5800)
        place(key, r.uniform(40, 80), az, r.uniform(1.0, 2.0), r.uniform(0.02, 0.08), r.uniform(20, 50), t)
        wst, wt = r.uniform(0.02, 0.08), 5500
    elif preset == 'dim_evening':
        t = r.uniform(4000, 4800)
        place(key, r.uniform(30, 70), az, r.uniform(1.0, 2.0), r.uniform(0.3, 1.0), r.uniform(3, 8), t)
        wst, wt = r.uniform(0.03, 0.08), 5000
        ex += r.uniform(0.3, 0.8)
    else:  # mixed: cool window + warm lamp
        t = r.uniform(5600, 6500)
        place(key, r.uniform(15, 40), az, r.uniform(2.0, 2.8), r.uniform(1.5, 2.5), r.uniform(10, 25), t)
        place(fill, r.uniform(45, 75), az + r.uniform(1.5, 4.5), r.uniform(0.7, 1.3), r.uniform(0.15, 0.35), r.uniform(8, 20),
              r.uniform(4000, 4500))
        wst, wt = r.uniform(0.1, 0.3), 6000
        win.hide_render = False
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (*kelvin_rgb(wt), 1)
    bg.inputs['Strength'].default_value = wst
    sc.view_settings.view_transform = r.choice(['Standard'] * 5 + ['AgX'])
    sc.view_settings.exposure = ex
    sc.cycles.samples = r.choice([32, 48, 64])
    scene['light'] = dict(preset=preset, kelvin=round(t), ambient=round(wst, 3), exposure=round(ex, 2))
    return ldesc


def describe_v7(scene, sdesc, ldesc):
    v = scene['view']
    view = SCALE_UK[v['scale']] + ' ' + VIEW_UK[v['kind']] if v['scale'] in ('closeup',) else \
        VIEW_UK[v['kind']] + ', ' + SCALE_UK[v['scale']]
    fac = ', '.join(FACTION_UK[f] for f in scene['factions'])
    parts = [sdesc, view, ldesc, f'фракції: {fac}', TABLE_UK[scene['table']]]
    dec = []
    for d in scene['decor']:
        if DECOR_UK[d] not in dec:
            dec.append(DECOR_UK[d])
    if dec:
        parts.append('на столі: ' + ', '.join(dec))
    if v.get('room_visible'):
        parts.append('видно кімнату')
    return '; '.join(parts)


# ---- v7 placement: exact convex footprints (rotated mesh hull) + z ranges, no interpenetration
import numpy as np  # noqa: E402  (Blender ships numpy)

EPS_Z = 5e-5  # tiny gap so touching surfaces are not counted as intersecting
_VCACHE = {}


def tmpl_verts(tmpl):
    if tmpl.name not in _VCACHE:
        if tmpl.type == 'MESH':
            v = np.array([vv.co[:] for vv in tmpl.data.vertices], dtype=np.float64)
        else:  # curve (cable): control points, padded by the bevel radius
            pts = [p.co[:] for s in tmpl.data.splines for p in s.bezier_points]
            bd = tmpl.data.bevel_depth
            v = np.array([(x + dx, y + dy, z + dz) for x, y, z in pts for dx in (-bd, bd) for dy in (-bd, bd)
                          for dz in (-bd, bd)], dtype=np.float64)
        _VCACHE[tmpl.name] = v
    return _VCACHE[tmpl.name]


def hull2(pts):
    idx = convex_hull_2d([tuple(p) for p in pts])
    return [tuple(pts[i]) for i in idx]


def sat(p, q, eps=-1e-4):
    """convex polygons are closer than -eps (0.1 mm gap required: touching pieces stay just apart)"""
    for poly in (p, q):
        n = len(poly)
        for i in range(n):
            x1, y1 = poly[i]
            x2, y2 = poly[(i + 1) % n]
            nx, ny = y2 - y1, x1 - x2
            L = math.hypot(nx, ny)
            if L < 1e-12:
                continue
            nx, ny = nx / L, ny / L
            a = [nx * x + ny * y for x, y in p]
            b = [nx * x + ny * y for x, y in q]
            if max(a) <= min(b) + eps or max(b) <= min(a) + eps:
                return False
    return True


class FrameV7(Frame):
    def __init__(self, sc, lib, rnd):
        super().__init__(sc, lib, rnd)
        self.solids = []  # (poly, zmin, zmax, bbox)

    def hits(self, poly, z0, z1, segmented=None):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        bb = (min(xs), max(xs), min(ys), max(ys))
        for sp, a, b, sb in self.solids:
            if z1 <= a + 1e-6 or z0 >= b - 1e-6:
                continue
            if bb[1] < sb[0] or sb[1] < bb[0] or bb[3] < sb[2] or sb[3] < bb[2]:
                continue
            if sat(poly, sp):
                return True
        return False

    def add_solid(self, poly, z0, z1):
        xs, ys = [p[0] for p in poly], [p[1] for p in poly]
        self.solids.append((poly, z0, z1, (min(xs), max(xs), min(ys), max(ys))))

    def put(self, tmpl, R, cx, cy, spread, z0, label=None, sz=1.0, dense=False, tries=40, exact_xy=False):
        """place tmpl rotated by R (3x3) with its lowest point at z0 near (cx, cy) without overlapping anything"""
        V = tmpl_verts(tmpl).copy()
        V[:, 2] *= sz
        Rn = np.array(R)
        W = V @ Rn.T
        zmin, zmax = W[:, 2].min(), W[:, 2].max()
        hl = hull2(W[:, :2])
        r = self.r
        if exact_xy:
            cands = [(cx, cy)]
        elif dense:
            cands = []
            for t in range(160):
                s = spread * (1 + t / 30)
                a, d = r.uniform(0, 2 * math.pi), s * math.sqrt(r.random())
                cands.append((d, cx + d * math.cos(a), cy + d * math.sin(a)))
            cands = [(x, y) for _, x, y in sorted(cands)]
        else:
            cands = []
            for t in range(tries):
                s = spread * (1 + t / 15)
                a, d = r.uniform(0, 2 * math.pi), s * math.sqrt(r.random())
                cands.append((cx + d * math.cos(a), cy + d * math.sin(a)))
        for x, y in cands:
            poly = [(px + x, py + y) for px, py in hl]
            if not self.hits(poly, z0, z0 + zmax - zmin):
                ob = self.add(tmpl, (x, y, z0 - zmin + EPS_Z), R.to_euler(), label)
                if sz != 1.0:
                    ob.scale.z = sz
                self.add_solid(poly, z0, z0 + zmax - zmin + 2 * EPS_Z)
                return ob
        self.failed = getattr(self, 'failed', 0) + 1
        return None

    def pc(self, name, cx, cy, spread, z0=0.0, label=True, dense=None, lying=None):
        r = self.r
        tmpl, info = r.choice(self.lib.t[name]) if name != 'die' else \
            r.choices(self.lib.t['die'], weights=[i['w'] for _, i in self.lib.t['die']])[0]
        Rz = Matrix.Rotation(r.uniform(0, 2 * math.pi), 3, 'Z')
        sz = 1.0
        if info['kind'] == 'mesh':
            if lying is None:
                lying = r.random() < 0.07
            if lying:  # knocked over onto its back, face, left or right side
                side = r.choice(['back', 'face', 'left', 'right'])
                Rl = {'back': Matrix.Rotation(math.pi / 2, 3, 'X'), 'face': Matrix.Rotation(-math.pi / 2, 3, 'X'),
                      'left': Matrix.Rotation(math.pi / 2, 3, 'Y'), 'right': Matrix.Rotation(-math.pi / 2, 3, 'Y')}[side]
                R = Rz @ Rl
            else:
                R = Rz @ Matrix.Rotation(r.gauss(0, 0.02), 3, 'X') @ Matrix.Rotation(r.gauss(0, 0.02), 3, 'Y')
        elif info['kind'] == 'die':
            f = tmpl.data.polygons[r.randrange(len(tmpl.data.polygons))]
            R = Rz @ f.normal.rotation_difference(Vector((0, 0, -1))).to_matrix()
        else:
            flip = r.random() < 0.05
            R = Rz @ (Matrix.Rotation(math.pi, 3, 'X') if flip else Matrix.Identity(3))
            sz = self.thick(info) / info['h']
        ok = self.put(tmpl, R, cx, cy, spread, z0, LABEL_NAME(name, label), sz,
                      dense=self.dense if dense is None else dense) is not None
        if ok and info['kind'] == 'mesh':  # count placed warriors only (v7.5; before: attempts incl. failed ones)
            self.n_mesh = getattr(self, 'n_mesh', 0) + 1
            self.n_lying = getattr(self, 'n_lying', 0) + bool(lying)
        return ok

    def stk(self, name, x, y, z0):
        """score marker exactly on top of the stack below (no overlap with anything else)"""
        tmpl, info = self.r.choice(self.lib.t[name])
        sz = self.thick(info) / info['h']
        R = Matrix.Rotation(self.r.gauss(0, 0.3), 3, 'Z')
        for _ in range(10):
            ox, oy = x + self.r.gauss(0, 0.0025), y + self.r.gauss(0, 0.0025)
            ob = self.put(tmpl, R, ox, oy, 0, z0, LABEL_NAME(name, True), sz, exact_xy=True)
            if ob:
                return z0 + info['h'] * sz + 2 * EPS_Z
        return None


def count_intersections(F, dg):
    """exact mesh check: pairs of frame objects whose evaluated meshes intersect (BVH overlap)"""
    from mathutils.bvhtree import BVHTree
    obs = [o for o in F.objs if o.type in ('MESH', 'CURVE')]
    boxes = []
    for o in obs:
        cs = [o.matrix_world @ Vector(c) for c in o.bound_box]
        boxes.append((min(c.x for c in cs), max(c.x for c in cs), min(c.y for c in cs), max(c.y for c in cs),
                      min(c.z for c in cs), max(c.z for c in cs)))
    trees, bad = {}, []

    def tree(i):  # world-space tree of the evaluated mesh (FromObject would be in local coordinates)
        if i not in trees:
            ev = obs[i].evaluated_get(dg)
            me = ev.to_mesh()
            M = obs[i].matrix_world
            trees[i] = BVHTree.FromPolygons([M @ v.co for v in me.vertices], [tuple(p.vertices) for p in me.polygons])
            ev.to_mesh_clear()
        return trees[i]

    for i in range(len(obs)):
        a = boxes[i]
        for j in range(i + 1, len(obs)):
            b = boxes[j]
            if a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2] or a[5] < b[4] or b[5] < a[4]:
                continue
            if tree(i).overlap(tree(j)):
                bad.append([obs[i].name, obs[j].name])
    return bad


def showcase(sc, lib, table, cam, lights, world):
    r = random.Random(0)
    m = table_material(random.Random(3))
    table.data.materials[0] = m
    sc.render.resolution_x = sc.render.resolution_y = 256
    sc.cycles.samples = 64
    sc.view_settings.view_transform = 'Standard'
    cam.data.angle = math.radians(40)
    key, fill = lights
    key.location = (0.6, -0.6, 1.2); key.rotation_euler = (-key.location).to_track_quat('-Z', 'Y').to_euler()
    key.data.size, key.data.energy, key.data.color = 0.8, 25 * 1.8, (1, 1, 1)
    fill.hide_render = True
    world.node_tree.nodes['Background'].inputs['Strength'].default_value = 0.3
    board, BW, BH = lib.maps['6338f1d3ca32']
    for name in LABEL_IDS:
        for vi, (tmpl, info) in enumerate(lib.t[name][:3]):
            for view, (tilt, az) in enumerate([(0, 0), (50, -90)]):
                F = Frame(sc, lib, r)
                F.add(board, (0.05, 0.05, 0), (0, 0, 0))
                ob = F.add(tmpl, (0, 0, 0.003), (0, 0, 0.4), name)
                if info['kind'] == 'die':
                    ob.location.z = 0.003 + 0.0108
                T = Vector((0, 0, 0.012 if info['kind'] == 'mesh' else 0.007))
                d = 0.055
                t, a = math.radians(tilt), math.radians(az)
                cam.location = T + d * Vector((math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t)))
                cam.rotation_euler = (T - cam.location).normalized().to_track_quat('-Z', 'Y').to_euler()
                sc.render.filepath = os.path.join(OUT, f'show_{name}_{vi}_{view}.png')
                bpy.ops.render.render(write_still=True)
                F.clear()


def main():
    sc, tcoll = setup_scene()
    lib = Library(tcoll)
    # table plane, camera, lights, world, ID material
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.0001))
    table = bpy.context.active_object
    table.data.materials.append(bpy.data.materials.new('table'))
    cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam'))
    sc.collection.objects.link(cam)
    sc.camera = cam
    cam.data.clip_start = 0.02
    lights = []
    for nm in ('key', 'fill'):
        L = bpy.data.objects.new(nm, bpy.data.lights.new(nm, 'AREA'))
        L.visible_camera = False
        sc.collection.objects.link(L)
        lights.append(L)
    world = bpy.data.worlds.new('w')
    world.use_nodes = True
    sc.world = world
    idm = bpy.data.materials.new('ID')
    idm.use_nodes = True
    nt = idm.node_tree
    nt.nodes.remove(nt.nodes['Principled BSDF'])
    oi = nt.nodes.new('ShaderNodeObjectInfo')
    dv = nt.nodes.new('ShaderNodeMath'); dv.operation = 'DIVIDE'; dv.inputs[1].default_value = 1000.0
    cc = nt.nodes.new('ShaderNodeCombineColor')
    em = nt.nodes.new('ShaderNodeEmission')
    nt.links.new(oi.outputs['Object Index'], dv.inputs[0])
    nt.links.new(dv.outputs[0], cc.inputs[0])
    nt.links.new(cc.outputs[0], em.inputs['Color'])
    nt.links.new(em.outputs[0], nt.nodes['Material Output'].inputs['Surface'])
    vl = sc.view_layers[0]

    if os.environ.get('SHOWCASE'):  # one close-up per labelled class and variant, for assets_vs_real.jpg
        showcase(sc, lib, table, cam, lights, world)
        return
    if V7:
        solid = table.modifiers.new('solid', 'SOLIDIFY')  # table top with an edge, seen at oblique views
        solid.thickness = 0.03
        solid.offset = -1
        room = room_setup(sc, tcoll)
        for o in room.values():
            for cl_ in list(o.users_collection):
                cl_.objects.unlink(o)
            sc.collection.objects.link(o)
        decor = Decor(tcoll, lib)
    global FRAME_K
    for k in range(FIRST, FIRST + COUNT):
        FRAME_K = k
        rnd = random.Random(SEED * 100003 + k)
        extra = {}
        if V7:
            F, BW, BH, Rb, scene, sdesc, fpref = build_v7(sc, lib, decor, rnd, table, room)
            W, H = camera_v7(sc, rnd, BW, BH, Rb, cam, F.focus, fpref, scene)
            ldesc = lights_v7(sc, rnd, lights, world, room, scene)
            scene['instances'] = len(F.inst)
            scene['placement_failures'] = getattr(F, 'failed', 0)
            scene['warriors_placed'], scene['warriors_lying'] = getattr(F, 'n_mesh', 0), getattr(F, 'n_lying', 0)
            extra = dict(description=describe_v7(scene, sdesc, ldesc), scene=scene,
                         intersections=count_intersections(F, bpy.context.evaluated_depsgraph_get()))
        else:
            F, BW, BH, Rb = build_frame(sc, lib, rnd, table)
            W, H = setup_camera_lights(sc, rnd, BW, BH, Rb, cam, lights, world, F.focus)
        # RGB
        vl.material_override = None
        sc.render.film_transparent = False
        sc.cycles.use_denoising = True
        sc.cycles.filter_width = 1.5
        sc.render.image_settings.color_depth = '8'
        sc.render.filepath = os.path.join(OUT, f'{k:05d}.png')
        bpy.ops.render.render(write_still=True)
        # instance IDs
        samples, dof, vt, ex = sc.cycles.samples, cam.data.dof.use_dof, sc.view_settings.view_transform, sc.view_settings.exposure
        vl.material_override = idm
        sc.render.film_transparent = True
        sc.cycles.samples = 1
        sc.cycles.use_denoising = False
        sc.cycles.filter_width = 0.01
        cam.data.dof.use_dof = False
        sc.view_settings.view_transform = 'Raw'
        sc.view_settings.exposure = 0
        sc.render.image_settings.color_depth = '16'
        sc.render.filepath = os.path.join(OUT, f'{k:05d}_id.png')
        bpy.ops.render.render(write_still=True)
        sc.cycles.samples, cam.data.dof.use_dof, sc.view_settings.view_transform, sc.view_settings.exposure = samples, dof, vt, ex
        dg = bpy.context.evaluated_depsgraph_get()
        inst = []
        for ob, name in F.inst:
            hull, behind = project(sc, cam, ob, W, H, dg)
            inst.append(dict(id=ob.pass_index, name=name, cls=LABEL_IDS[name], hull=hull, behind=behind))
        json.dump(dict(W=W, H=H, seed=SEED, k=k, instances=inst,
                       cam=dict(loc=list(cam.location), hfov=math.degrees(cam.data.angle)), **extra),
                  open(os.path.join(OUT, f'{k:05d}.json'), 'w'))
        F.clear()
        print(f'FRAME {k} done, {len(inst)} labelled instances', flush=True)


main()
