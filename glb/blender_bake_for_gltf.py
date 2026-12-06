"""Bake a Blender scene's node-based materials into plain textures and export a
.glb / .gltf the path tracer can render.

Blender's glTF exporter can only export textures wired straight into a
Principled BSDF. Game-style node setups (decal atlases mixed in through
masks, random per-object offsets, triplanar projection, ...) get dropped. This
script renders each material's final look into textures instead:

  1. every renderable mesh gets its own mesh copy with modifiers applied
  2. a new "BakeUV" map: each material's faces (across all its objects) are
     unwrapped and packed into that material's atlas; objects near the camera
     get more texels
  3. Cycles bakes the diffuse color (and emission, where there is any), a
     tangent-space normal map, roughness and metallic, then transparency
     (decal cut-outs) into the color texture's alpha
  4. materials are replaced by a Principled BSDF using the baked textures
     (roughness / metallic packed into one glTF metallicRoughness texture:
     G = roughness, B = metallic), the old UV maps are removed (BakeUV
     becomes TEXCOORD_0), and the scene is exported to .glb / .gltf

Normal, roughness and metallic are probed at low resolution first: a flat
normal map is skipped, and constant roughness / metallic become plain factors
instead of a texture.

Every baked texture is written to baked_textures_dir (default: next to the
output, "<name>_textures") as soon as it is done, and dropped from memory;
Blender reloads it from there when a later pass edits it. Holding them all in
RAM needed ~44 GB at --scale 0.25. Atlases end up as JPEG (q92), or PNG when
they have alpha.

out.gltf exports glTF + .bin with the texture files referenced where they are
(no re-encoding). Use it for big bakes: a .glb can't exceed 4 GB, and out.glb
embeds every texture into the file.

The input .blend is never saved. Usage:

  blender -b "scene.blend" --python tools/blender_bake_for_gltf.py -- \
      out.glb|out.gltf [baked_textures_dir] [--blend out_baked.blend] [--scale 1.0]

--scale multiplies every atlas size (0.5 for a quick test run).
"""
import math
import os
import shutil
import sys
import time
from collections import defaultdict

import bpy
import numpy as np

argv = sys.argv[sys.argv.index("--") + 1:]
OUT_PATH = argv[0]
SEPARATE = OUT_PATH.lower().endswith(".gltf")  # glTF + .bin + texture files
TEX_DIR = os.path.abspath(argv[1] if len(argv) > 1 and not argv[1].startswith("--")
                          else os.path.splitext(os.path.abspath(OUT_PATH))[0] + "_textures")
WORK_DIR = os.path.join(TEX_DIR, "_work")  # intermediate data, removed at the end
os.makedirs(WORK_DIR, exist_ok=True)
OUT_BLEND = argv[argv.index("--blend") + 1] if "--blend" in argv else None
SCALE = float(argv[argv.index("--scale") + 1]) if "--scale" in argv else 1.0

T0 = time.time()


def log(*a):
    print(f"[bake {time.time() - T0:7.1f}s]", *a, flush=True)


scene = bpy.context.scene
view_layer = bpy.context.view_layer
cam = scene.camera

# ---------------------------------------------------------------- Cycles setup
scene.render.engine = 'CYCLES'
try:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    for dev in ('OPTIX', 'CUDA'):
        prefs.compute_device_type = dev
        prefs.get_devices()
        if any(d.type == dev for d in prefs.devices):
            for d in prefs.devices:
                d.use = d.type == dev
            scene.cycles.device = 'GPU'
            log("cycles device", dev)
            break
except Exception as e:  # CPU fallback
    log("GPU setup failed, using CPU:", e)
scene.cycles.samples = 8
scene.cycles.use_denoising = False
scene.render.bake.margin = 8
scene.render.bake.use_clear = True

# ---------------------------------------------------------------- objects
if bpy.context.object and bpy.context.object.mode != 'OBJECT':
    bpy.ops.object.mode_set(mode='OBJECT')

dg = bpy.context.evaluated_depsgraph_get()
all_mesh = [o for o in scene.objects if o.type == 'MESH']
objs = [o for o in all_mesh if not o.hide_render and o.visible_get()]

# Renderable objects that are hidden in the viewport (e.g. in a hidden
# collection) can't be baked, but the exporter (use_renderable) would still
# write them with their original node materials, which export as raw masks /
# normal maps. Leave them out of the render and the export.
hidden_renderable = [o for o in all_mesh if not o.hide_render and not o.visible_get()]
for o in hidden_renderable:
    o.hide_render = True
if hidden_renderable:
    log(f"{len(hidden_renderable)} viewport-hidden objects left out of the export")


def surface_material(o):
    return o.material_slots[0].material if o.material_slots else None


def has_surface(m):
    if m is None or m.node_tree is None:
        return False
    out = next((n for n in m.node_tree.nodes
                if n.type == 'OUTPUT_MATERIAL' and n.is_active_output), None)
    return bool(out and out.inputs['Surface'].is_linked)


# Volume-only objects (fog containers) would export as opaque boxes: drop them.
dropped = [o.name for o in objs
           if surface_material(o) is not None and not has_surface(surface_material(o))]
objs = [o for o in objs if o.name not in dropped]
for name in dropped:
    log("dropping volume-only object", name)
    bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)
# Non-renderable meshes are left out of the export (use_renderable) anyway.

# Own mesh per object, modifiers applied (so baking and export see the same
# geometry and every object can have unique UVs).
dg = bpy.context.evaluated_depsgraph_get()
for o in objs:
    new_me = bpy.data.meshes.new_from_object(o.evaluated_get(dg), preserve_all_data_layers=True,
                                             depsgraph=dg)
    o.modifiers.clear()
    o.data = new_me
log(f"{len(objs)} objects made single-user, {len(dropped)} volume objects dropped")

# Multi-material objects: everything below bakes and replaces one material per
# object (slot 0), so split them into one object per material first.
# Otherwise faces on the other slots keep their original node materials.
multi = [o for o in objs if len({p.material_index for p in o.data.polygons}) > 1]
if multi:
    before = set(scene.objects)
    bpy.ops.object.select_all(action='DESELECT')
    for o in multi:
        o.select_set(True)
    view_layer.objects.active = multi[0]
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.mesh.separate(type='MATERIAL')
    bpy.ops.object.mode_set(mode='OBJECT')
    bpy.ops.object.select_all(action='DESELECT')
    new_objs = [o for o in scene.objects if o not in before]
    objs += new_objs
    log(f"split {len(multi)} multi-material objects into {len(multi) + len(new_objs)} single-material ones")

# Leave every object with exactly the one material its faces use, in slot 0
# (separate keeps the full slot list on each piece)
for o in objs:
    if len(o.material_slots) <= 1 or not o.data.polygons:
        continue
    idx = o.data.polygons[0].material_index
    m = o.material_slots[idx].material if idx < len(o.material_slots) else None
    o.data.materials.clear()
    o.data.materials.append(m)
    o.material_slots[0].link = 'DATA'
    o.data.polygons.foreach_set("material_index", [0] * len(o.data.polygons))

# Pieces split off above may be volume-only too
dropped2 = [o.name for o in objs
            if surface_material(o) is not None and not has_surface(surface_material(o))]
objs = [o for o in objs if o.name not in dropped2]
for name in dropped2:
    log("dropping volume-only object", name)
    bpy.data.objects.remove(bpy.data.objects[name], do_unlink=True)

# Material-less objects get a plain gray material (Blender's default look).
default_mat = None
for o in objs:
    if surface_material(o) is None:
        if default_mat is None:
            default_mat = bpy.data.materials.new("default_gray")
            default_mat.use_nodes = True
            default_mat.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
        if o.material_slots:
            o.material_slots[0].material = default_mat
        else:
            o.data.materials.append(default_mat)


# ---------------------------------------------------------------- grouping
def world_area(o):
    me = o.data
    mw = o.matrix_world
    tot = 0.0
    for p in me.polygons:
        vs = [mw @ me.vertices[i].co for i in p.vertices]
        for i in range(1, len(vs) - 1):
            tot += (vs[i] - vs[0]).cross(vs[i + 1] - vs[0]).length / 2
    return tot


cam_pos = cam.matrix_world.translation
cam_fwd = -(cam.matrix_world.to_3x3().col[2]).normalized()


def camera_weight(o):
    """Relative texel density: more for objects close to / in front of the camera."""
    c = o.matrix_world @ (sum((v.co for v in o.data.vertices), o.data.vertices[0].co * 0) / max(1, len(o.data.vertices)))
    d = (c - cam_pos)
    dist = max(d.length, 0.5)
    w = min(3.0, max(0.2, 4.0 / dist))
    if d.normalized().dot(cam_fwd) < 0.0:
        w *= 0.35  # behind the camera
    return w


by_mat = defaultdict(list)
for o in objs:
    by_mat[surface_material(o)].append(o)

info = {o.name: (world_area(o), camera_weight(o)) for o in objs}

# Big materials are split over several atlases (material copies), balancing
# weighted area.
MAX_TEX = 8192
groups = []  # (material, [objects], atlas size)
for mat, members in by_mat.items():
    wa = sum(info[o.name][0] * info[o.name][1] ** 2 for o in members)
    total_area = sum(info[o.name][0] for o in members)
    n_split = 1
    if total_area > 1500:
        n_split = 4
    elif total_area > 300:
        n_split = 2
    n_split = min(n_split, len(members))
    buckets = [[] for _ in range(n_split)]
    loads = [0.0] * n_split
    for o in sorted(members, key=lambda o: -info[o.name][0] * info[o.name][1] ** 2):
        k = loads.index(min(loads))
        buckets[k].append(o)
        loads[k] += info[o.name][0] * info[o.name][1] ** 2
    for i, b in enumerate(buckets):
        a = sum(info[o.name][0] for o in b)
        if a > 100:
            size = 8192
        elif a > 10:
            size = 4096
        elif a > 1:
            size = 2048
        elif a > 0.05:
            size = 1024
        else:
            size = 512
        size = max(256, int(size * SCALE))
        m = mat if i == 0 else mat.copy()
        if i > 0:
            m.name = f"{mat.name}_part{i}"
            for o in b:
                o.material_slots[0].material = m
        groups.append((m, b, size))
for m, b, size in groups:
    log(f"group {m.name}: {len(b)} objects, {sum(info[o.name][0] for o in b):.1f} m2, atlas {size}")

# ---------------------------------------------------------------- UVs
scene.tool_settings.use_uv_select_sync = True
for o in objs:
    uv = o.data.uv_layers.new(name="BakeUV")
    o.data.uv_layers.active = uv  # edit target; active_render stays on the original map


def select_only(objects, active):
    for o in view_layer.objects:
        o.select_set(False)
    for o in objects:
        o.hide_set(False)
        o.select_set(True)
    view_layer.objects.active = active


for m, members, size in groups:
    select_only(members, members[0])
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.0)
    bpy.ops.object.mode_set(mode='OBJECT')
    # camera-weighted density: scale each object's islands before packing
    for o in members:
        w = info[o.name][1]
        uvd = o.data.uv_layers["BakeUV"].data
        arr = np.empty(len(uvd) * 2, np.float32)
        uvd.foreach_get("uv", arr)
        arr *= w
        uvd.foreach_set("uv", arr)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.pack_islands(rotate=True, margin=2.0 / size * 2)
    bpy.ops.object.mode_set(mode='OBJECT')
log("UVs packed")

# One object per group: Blender bakes each selected object in its own Cycles
# pass (with a full scene sync each time, ~3 s), so a 228-object group took
# 12 minutes. Joined, every group is a single bake call.
joined_groups = []
for m, members, size in groups:
    if len(members) > 1:
        select_only(members, members[0])
        bpy.ops.object.join()
    o = members[0]
    o.name = f"{m.name}_mesh"
    joined_groups.append((m, [o], size))
groups = joined_groups
objs = [b[0] for _, b, _ in groups]
log(f"joined into {len(objs)} objects")


# ---------------------------------------------------------------- baking
def bake_into(m, members, image, bake_type, **kw):
    nt = m.node_tree
    node = nt.nodes.new('ShaderNodeTexImage')
    node.image = image
    node.name = node.label = "__bake_target"
    for n in nt.nodes:
        n.select = False
    node.select = True
    nt.nodes.active = node
    select_only(members, members[0])
    # Colour/emission passes ignore the rest of the scene, so render only the
    # group being baked: keeps Cycles' per-call scene sync small.
    for o in objs:
        o.hide_render = o not in members
    bpy.ops.object.bake(type=bake_type, uv_layer="BakeUV", **kw)
    nt.nodes.remove(node)


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1 / 2.4) - 0.055)


def srgb_to_linear(x):
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def read_pixels(img):
    """Pixels as an (N, 4) float32 array (foreach_get: no Python float list)."""
    buf = np.empty(img.size[0] * img.size[1] * 4, np.float32)
    img.pixels.foreach_get(buf)
    return buf.reshape(-1, 4)


# Baked images go to TEX_DIR as soon as they're done, and their pixels are
# freed (UNREVIEWED CLAUDE CODE). Saving turns a generated image into a file
# image: Blender reloads it from that file when a later pass reads the pixels,
# and the exporter references the file. The color atlas is stored as lossless
# PNG until the metal-color and transparency passes are done with it.
_file_stems = {}  # image name -> unique file name stem


def store(img, fmt):
    """Write img to TEX_DIR as 'PNG' or 'JPEG' (quality 92), then free its pixels."""
    stem = _file_stems.get(img.name)
    if stem is None:
        stem = base = bpy.path.clean_name(img.name)
        k = 1
        while stem in _file_stems.values():
            k += 1
            stem = f"{base}_{k}"
        _file_stems[img.name] = stem
    path = os.path.join(TEX_DIR, stem + (".jpg" if fmt == 'JPEG' else ".png"))
    old = bpy.path.abspath(img.filepath_raw) if img.source == 'FILE' else None
    if old and not img.has_data:
        _ = img.size[0]  # load the pixels from the old file before the path changes
    img.filepath_raw = path
    img.file_format = fmt
    if fmt == 'JPEG':
        img.save(quality=92)
    else:
        img.save()
    img.buffers_free()
    if old and os.path.normcase(old) != os.path.normcase(path) and os.path.exists(old):
        os.remove(old)


# Glass / transmissive surfaces have no diffuse component, so a DIFFUSE colour
# bake turns them black. Bake their tint instead: Glass / Refraction BSDF ->
# Diffuse BSDF of the same color, Principled transmission -> 0. The exported
# material is then marked transmissive again (KHR_materials_transmission +
# KHR_materials_ior, see "export materials"), so the path tracer renders it as
# glass with the baked tint; viewers without transmission show a frosted,
# opaque surface, about what Blender's Material Preview shows.
GLASS_NODES = ('ShaderNodeBsdfGlass', 'ShaderNodeBsdfRefraction')


def find_glass(tree, seen):
    """IOR of the first glass / transmissive BSDF in tree (or its groups), else None."""
    for n in tree.nodes:
        if n.bl_idname in GLASS_NODES or (
                n.bl_idname == 'ShaderNodeBsdfPrincipled' and
                (n.inputs['Transmission Weight'].is_linked or
                 n.inputs['Transmission Weight'].default_value > 0)):
            ior = n.inputs.get('IOR')
            return float(ior.default_value) if ior is not None and not ior.is_linked else 1.5
        if n.bl_idname == 'ShaderNodeGroup' and n.node_tree and n.node_tree.name not in seen:
            seen.add(n.node_tree.name)
            found = find_glass(n.node_tree, seen)
            if found is not None:
                return found
    return None


def glass_to_diffuse(tree, seen):
    for n in list(tree.nodes):
        if n.bl_idname == 'ShaderNodeBsdfPrincipled':
            t = n.inputs.get('Transmission Weight')
            if t is not None and (t.is_linked or t.default_value > 0):
                for l in list(t.links):
                    tree.links.remove(l)
                t.default_value = 0.0
        elif n.bl_idname in GLASS_NODES:
            d = tree.nodes.new('ShaderNodeBsdfDiffuse')
            d.location = n.location
            src = n.inputs['Color']
            if src.is_linked:
                tree.links.new(src.links[0].from_socket, d.inputs['Color'])
            else:
                d.inputs['Color'].default_value = src.default_value
            for l in list(n.outputs['BSDF'].links):
                tree.links.new(d.outputs['BSDF'], l.to_socket)
            tree.nodes.remove(n)
        elif n.bl_idname == 'ShaderNodeGroup' and n.node_tree and n.node_tree.name not in seen:
            seen.add(n.node_tree.name)
            glass_to_diffuse(n.node_tree, seen)


# Detect first (read-only, per material), then convert: a node group shared by
# several materials is only converted once, but each material is recorded.
glass_ior = {}  # material name -> IOR
for m, _, _ in groups:
    if m.node_tree:
        ior = find_glass(m.node_tree, set())
        if ior is not None:
            glass_ior[m.name] = ior
seen_groups = set()
for m, _, _ in groups:
    if m.name in glass_ior:
        glass_to_diffuse(m.node_tree, seen_groups)
if glass_ior:
    log(f"{len(glass_ior)} glass / transmissive materials: baked as their tint, "
        f"exported as transmissive ({', '.join(sorted(glass_ior))})")

def data_image(name, size, float_buffer=False):
    img = bpy.data.images.new(name, size, size, alpha=False, float_buffer=float_buffer)
    img.colorspace_settings.name = 'Non-Color'
    return img


PROBE = 128
FLAT_NORMAL = np.array([0.5, 0.5, 1.0], np.float32)


def probe_bake(m, members, bake_type, **kw):
    """Low-res float bake of one pass. Returns (RGB pixels, mask of the texels
    the bake wrote). The image starts at -1 and is baked without clearing,
    so texels outside the UV islands (and their margin) keep -1."""
    img = data_image(f"{m.name}_probe", PROBE, float_buffer=True)
    img.pixels.foreach_set(np.full(PROBE * PROBE * 4, -1.0, np.float32))
    scene.render.bake.use_clear = False
    try:
        bake_into(m, members, img, bake_type, **kw)
    finally:
        scene.render.bake.use_clear = True
    px = read_pixels(img)[:, :3].copy()
    bpy.data.images.remove(img)
    return px, px[:, 0] > -0.5


def constant_or_none(values, tol=0.03):
    """The value if `values` is (nearly) constant, else None."""
    if values.size == 0:
        return 1.0
    lo, hi = np.percentile(values, [1, 99])
    return float(np.median(values)) if hi - lo < tol else None


# Ambient Occlusion nodes trace rays into the scene. In a bake that goes
# wrong: a face with an exact duplicate on top of it (common in ripped game
# meshes) reads as fully occluded and bakes black, while its twin bakes
# normally; the renderer then z-fights between the two and shows black/white
# stripes (Dominion's monolith). The path tracer computes occlusion itself,
# so bake every AO node as unoccluded: Color -> white, AO -> 1.
def neutralize_ao(nt, done):
    if nt.as_pointer() in done:
        return 0
    done.add(nt.as_pointer())
    count = 0
    for n in list(nt.nodes):
        if n.type == 'GROUP' and n.node_tree:
            count += neutralize_ao(n.node_tree, done)
        elif n.type == 'AMBIENT_OCCLUSION':
            for out in n.outputs:
                targets = [l.to_socket for l in out.links]
                if not targets:
                    continue
                if out.type == 'RGBA':
                    c = nt.nodes.new('ShaderNodeRGB')
                    c.outputs[0].default_value = (1, 1, 1, 1)
                else:
                    c = nt.nodes.new('ShaderNodeValue')
                    c.outputs[0].default_value = 1.0
                c.location = n.location
                for s in targets:  # a new link into an input replaces the old one
                    nt.links.new(c.outputs[0], s)
            count += 1
    return count


ao_done = set()
n_ao = sum(neutralize_ao(m.node_tree, ao_done) for m, _, _ in groups if m.node_tree)
if n_ao:
    log(f"{n_ao} Ambient Occlusion nodes baked as unoccluded")

results = {}
for m, members, size in groups:
    t = time.time()
    # alpha=True so the transparency pass can be stored in it later
    color = bpy.data.images.new(f"{m.name}_color", size, size, alpha=True)
    color.colorspace_settings.name = 'sRGB'
    bake_into(m, members, color, 'DIFFUSE', pass_filter={'COLOR'})

    # emission: cheap low-res probe first
    probe = bpy.data.images.new(f"{m.name}_eprobe", 128, 128, alpha=False, float_buffer=True)
    bake_into(m, members, probe, 'EMIT')
    pmax = float(read_pixels(probe)[:, :3].max())
    bpy.data.images.remove(probe)
    emit_img, emit_strength = None, 0.0
    if pmax > 1e-4:
        ef = bpy.data.images.new(f"{m.name}_emitf", size, size, alpha=False, float_buffer=True)
        bake_into(m, members, ef, 'EMIT')
        rgb = read_pixels(ef)[:, :3]
        emit_strength = float(np.percentile(rgb.max(axis=1), 99.95)) or float(rgb.max())
        if emit_strength > 1e-4:
            enc = linear_to_srgb(rgb / emit_strength)
            out = np.concatenate([enc, np.ones((len(enc), 1), np.float32)], axis=1)
            emit_img = bpy.data.images.new(f"{m.name}_emit", size, size, alpha=False)
            emit_img.colorspace_settings.name = 'sRGB'
            emit_img.pixels.foreach_set(out.ravel())
            emit_img.update()
        bpy.data.images.remove(ef)
    r = results[m.name] = dict(color=color, emit=emit_img, strength=emit_strength,
                               alpha=False, normal=None, mr=None,
                               roughness=1.0, metallic=0.0, rough_px=None)

    # tangent-space normal map (OpenGL / glTF convention: +Y up), tangents
    # from BakeUV, which becomes TEXCOORD_0 in the export
    scene.render.bake.normal_space = 'TANGENT'
    npx, mask = probe_bake(m, members, 'NORMAL')
    if mask.any() and np.percentile(np.abs(npx[mask] - FLAT_NORMAL).max(axis=1), 99) > 0.02:
        nimg = data_image(f"{m.name}_normal", size)
        bake_into(m, members, nimg, 'NORMAL')
        r["normal"] = nimg

    # roughness (glass is exported smooth, see "export materials")
    if m.name not in glass_ior:
        rpx, rmask = probe_bake(m, members, 'ROUGHNESS')
        const = constant_or_none(rpx[rmask, 0])
        if const is not None:
            r["roughness"] = const
        else:
            rf = data_image(f"{m.name}_roughf", max(256, size // 2), float_buffer=True)
            bake_into(m, members, rf, 'ROUGHNESS')
            # kept on disk (float16) until the metallic pass packs it
            r["rough_px"] = os.path.join(WORK_DIR, f"rough_{len(results):05d}.npy")
            np.save(r["rough_px"], np.clip(read_pixels(rf)[:, 0], 0.0, 1.0).astype(np.float16))
            bpy.data.images.remove(rf)

    rough = "texture" if r["rough_px"] is not None else f"{r['roughness']:.2f}"
    log(f"baked {m.name} ({size}^2) in {time.time() - t:.1f}s"
        + (f", emission strength {emit_strength:.3f}" if emit_img else "")
        + (", normal map" if r["normal"] else ", flat normals")
        + f", roughness {rough}")
    store(color, 'PNG')  # edited again by the metal-color / transparency passes
    if emit_img:
        store(emit_img, 'JPEG')
    if r["normal"]:
        store(r["normal"], 'JPEG')


# ---------------------------------------------------------------- metallic
# Cycles has no metallic bake pass. Like the transparency pass below, make
# metallic the only thing that emits and bake EMIT: every Principled BSDF's
# Emission Color takes its Metallic input (strength 1), every other emission
# is switched off. Mix shaders blend the result like the real material. Every
# change is recorded and undone afterwards, because the transparency pass
# rewires the same (shared) node trees.
#
# The same trick fixes metals' base color: Cycles' DIFFUSE color pass is
# base color * (1 - metallic), so metals bake black. A second EMIT bake of
# base color * metallic is added to it.
overrides = []  # (socket, old default, old from_socket or None)
added_nodes = []  # (node tree, node) created for a bake, removed afterwards


def override(nt, sock, value=None, src=None):
    old_src = sock.links[0].from_socket if sock.is_linked else None
    old_val = tuple(sock.default_value) if hasattr(sock.default_value, "__len__") else sock.default_value
    overrides.append((nt, sock, old_val, old_src))
    for l in list(sock.links):
        nt.links.remove(l)
    if src is not None:
        nt.links.new(src, sock)
    elif value is not None:
        sock.default_value = value


def restore_overrides():
    for nt, sock, val, src in reversed(overrides):
        for l in list(sock.links):
            nt.links.remove(l)
        sock.default_value = val
        if src is not None:
            nt.links.new(src, sock)
    overrides.clear()
    for nt, node in added_nodes:
        nt.nodes.remove(node)
    added_nodes.clear()


def link_or_set(nt, src_sock, dst_sock):
    """Feed dst from whatever feeds src (its link, else its value)."""
    if src_sock.is_linked:
        nt.links.new(src_sock.links[0].from_socket, dst_sock)
    else:
        v = src_sock.default_value
        dst_sock.default_value = tuple(v) if hasattr(v, "__len__") else (v, v, v, 1.0)


def rgba_socket(sockets, name):
    return next(x for x in sockets if x.name == name and x.type == 'RGBA')


def rewire_principled(nt, done, mode):
    """mode 'metallic': emission = Metallic. 'metal_color': emission =
    Base Color * Metallic."""
    if nt.as_pointer() in done:
        return
    done.add(nt.as_pointer())
    for n in list(nt.nodes):
        if n.type == 'GROUP' and n.node_tree:
            rewire_principled(n.node_tree, done, mode)
        elif n.type == 'EMISSION':
            override(nt, n.inputs['Strength'], 0.0)
        elif n.type == 'BSDF_PRINCIPLED':
            met = n.inputs['Metallic']
            if mode == 'metallic':
                if met.is_linked:
                    override(nt, n.inputs['Emission Color'], src=met.links[0].from_socket)
                else:
                    v = met.default_value
                    override(nt, n.inputs['Emission Color'], (v, v, v, 1.0))
            else:
                mul = nt.nodes.new('ShaderNodeMix')
                mul.data_type = 'RGBA'
                mul.blend_type = 'MULTIPLY'
                mul.inputs['Factor'].default_value = 1.0
                added_nodes.append((nt, mul))
                link_or_set(nt, n.inputs['Base Color'], rgba_socket(mul.inputs, 'A'))
                link_or_set(nt, met, rgba_socket(mul.inputs, 'B'))
                override(nt, n.inputs['Emission Color'], src=rgba_socket(mul.outputs, 'Result'))
            override(nt, n.inputs['Emission Strength'], 1.0)


def rewire_all(mode):
    done = set()
    for m, _, _ in groups:
        if m.name not in glass_ior:
            rewire_principled(m.node_tree, done, mode)


rewire_all('metallic')
log(f"metallic: {len(overrides)} sockets rewired")

for m, members, size in groups:
    if m.name in glass_ior:
        continue
    r = results[m.name]
    mpx, mmask = probe_bake(m, members, 'EMIT')
    const = constant_or_none(mpx[mmask, 0])
    met_px = None
    if const is not None:
        r["metallic"] = float(np.clip(const, 0.0, 1.0))
    else:
        mf = data_image(f"{m.name}_metalf", max(256, size // 2), float_buffer=True)
        bake_into(m, members, mf, 'EMIT')
        met_px = np.clip(read_pixels(mf)[:, 0], 0.0, 1.0)
        bpy.data.images.remove(mf)

    # glTF metallicRoughness texture (G = roughness, B = metallic), only if
    # either one varies. Both channels are filled and both inputs linked,
    # with factor 1, so the exporter writes exactly this image.
    if r["rough_px"] is not None or met_px is not None:
        n = max(256, size // 2) ** 2
        g = (np.load(r["rough_px"]).astype(np.float32) if r["rough_px"] is not None
             else np.full(n, r["roughness"], np.float32))
        b = met_px if met_px is not None else np.full(n, r["metallic"], np.float32)
        mr = data_image(f"{m.name}_mr", max(256, size // 2))
        mr.pixels.foreach_set(np.stack([np.ones(n, np.float32), g, b,
                                        np.ones(n, np.float32)], axis=1).ravel())
        mr.update()
        store(mr, 'JPEG')
        r["mr"] = mr
    if r["rough_px"] is not None:
        os.remove(r["rough_px"])
    r["rough_px"] = None
    r["has_metal"] = met_px is not None or r["metallic"] > 0.004
    log(f"metallic {m.name}: " + ("texture" if met_px is not None else f"{r['metallic']:.2f}")
        + (", packed metallic-roughness texture" if r["mr"] else ""))

restore_overrides()

# base color of the metallic parts, added to the (black there) diffuse color
metal_groups = [g for g in groups if results[g[0].name].get("has_metal")]
if metal_groups:
    rewire_all('metal_color')
    for m, members, size in metal_groups:
        t = time.time()
        color = results[m.name]["color"]
        mc = bpy.data.images.new(f"{m.name}_metalcol", size, size, alpha=False, float_buffer=True)
        bake_into(m, members, mc, 'EMIT')
        px = read_pixels(color)
        lin = srgb_to_linear(px[:, :3]) + np.clip(read_pixels(mc)[:, :3], 0.0, None)
        bpy.data.images.remove(mc)
        px[:, :3] = linear_to_srgb(lin)
        color.pixels.foreach_set(px.ravel())
        color.update()
        store(color, 'PNG')
        log(f"metal base color {m.name}: {time.time() - t:.1f}s")
    restore_overrides()


# ---------------------------------------------------------------- transparency
# The decals are cut-outs: the materials mix in Transparent BSDFs (and drive
# Principled Alpha) inside node groups. Cycles has no alpha bake pass, so the
# node trees are rewired to make transparency the only thing that emits:
#   Transparent BSDF          -> white Emission (strength 1)
#   Principled with Alpha < 1 -> Mix(fac = Alpha, white Emission, Principled)
#   all other emission        -> 0
# and an EMIT bake then gives the transparency (1 - alpha) per texel. Runs after
# every colour/emission bake, since the node groups are shared. The original
# materials in the (unsaved) scene are left rewired; nothing exports them.
def make_emitter(nt, near):
    e = nt.nodes.new('ShaderNodeEmission')
    e.name = e.label = "__alpha_emit"
    e.inputs['Color'].default_value = (1, 1, 1, 1)
    e.inputs['Strength'].default_value = 1.0
    e.location = near.location
    return e


def zero_input(nt, sock):
    for l in list(sock.links):
        nt.links.remove(l)
    sock.default_value = 0.0


def rewire_for_alpha(nt, done):
    # keyed by pointer: every material's own tree is named "Shader Nodetree"
    if nt.as_pointer() in done:
        return
    done.add(nt.as_pointer())
    for n in list(nt.nodes):
        if n.name.startswith("__alpha"):
            continue
        if n.type == 'GROUP' and n.node_tree:
            rewire_for_alpha(n.node_tree, done)
        elif n.type == 'EMISSION':
            zero_input(nt, n.inputs['Strength'])
        elif n.type == 'BSDF_TRANSPARENT':
            e = make_emitter(nt, n)
            for l in list(n.outputs['BSDF'].links):
                nt.links.new(e.outputs['Emission'], l.to_socket)
            nt.nodes.remove(n)
        elif n.type == 'BSDF_PRINCIPLED':
            zero_input(nt, n.inputs['Emission Strength'])
            a = n.inputs['Alpha']
            if a.is_linked or a.default_value < 0.999:
                mix = nt.nodes.new('ShaderNodeMixShader')
                mix.name = mix.label = "__alpha_mix"
                outs = [l.to_socket for l in n.outputs['BSDF'].links]
                if a.is_linked:
                    nt.links.new(a.links[0].from_socket, mix.inputs['Fac'])
                else:
                    mix.inputs['Fac'].default_value = a.default_value
                nt.links.new(make_emitter(nt, n).outputs['Emission'], mix.inputs[1])  # fac 0
                nt.links.new(n.outputs['BSDF'], mix.inputs[2])                       # fac 1
                for s in outs:
                    nt.links.new(mix.outputs['Shader'], s)


rewired = set()
for m, _, _ in groups:
    rewire_for_alpha(m.node_tree, rewired)

n_alpha = 0
for m, members, size in groups:
    t = time.time()
    color = results[m.name]["color"]
    probe = bpy.data.images.new(f"{m.name}_aprobe", 128, 128, alpha=False, float_buffer=True)
    bake_into(m, members, probe, 'EMIT')
    tmax = float(read_pixels(probe)[:, :3].max())
    bpy.data.images.remove(probe)
    if tmax < 0.02:  # opaque everywhere
        continue
    tf = bpy.data.images.new(f"{m.name}_transp", size, size, alpha=False, float_buffer=True)
    bake_into(m, members, tf, 'EMIT')
    alpha = 1.0 - np.clip(read_pixels(tf)[:, 0], 0.0, 1.0)
    bpy.data.images.remove(tf)
    px = read_pixels(color)
    # The diffuse-colour bake is weighted by the non-transparent fraction, so
    # partly transparent texels came out darkened: un-premultiply them.
    lin = srgb_to_linear(px[:, :3]) / np.maximum(alpha, 0.05)[:, None]
    px[:, :3] = linear_to_srgb(lin)
    px[:, 3] = alpha
    color.pixels.foreach_set(px.ravel())
    color.update()
    store(color, 'PNG')
    results[m.name]["alpha"] = True
    n_alpha += 1
    log(f"transparency {m.name}: {np.mean(alpha < 0.5) * 100:.1f}% cut out, "
        f"{np.mean((alpha > 0.02) & (alpha < 0.98)) * 100:.1f}% partial, {time.time() - t:.1f}s")
log(f"{n_alpha} of {len(groups)} groups have transparency")

for o in objs:
    o.hide_render = False

# ---------------------------------------------------------------- export materials
for m, members, size in groups:
    r = results[m.name]
    color, emit_img, strength, has_alpha = r["color"], r["emit"], r["strength"], r["alpha"]
    nm = bpy.data.materials.new(f"{m.name}_baked")
    nm.use_nodes = True
    nt = nm.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    bsdf.inputs["Roughness"].default_value = r["roughness"]
    bsdf.inputs["Metallic"].default_value = r["metallic"]
    if m.name in glass_ior:
        # Glass again in the export: KHR_materials_transmission / _ior. The
        # baked color (the glass tint) becomes the transmission color.
        bsdf.inputs["Transmission Weight"].default_value = 1.0
        bsdf.inputs["IOR"].default_value = glass_ior[m.name]
        bsdf.inputs["Roughness"].default_value = 0.0
    uvn = nt.nodes.new('ShaderNodeUVMap')
    uvn.uv_map = "BakeUV"
    tc = nt.nodes.new('ShaderNodeTexImage')
    tc.image = color
    nt.links.new(uvn.outputs['UV'], tc.inputs['Vector'])
    nt.links.new(tc.outputs['Color'], bsdf.inputs['Base Color'])
    if has_alpha:
        # Texture alpha straight into Alpha: the exporter writes this image as
        # PNG (JPEG has no alpha) and the material as alphaMode BLEND.
        color.alpha_mode = 'STRAIGHT'
        nt.links.new(tc.outputs['Alpha'], bsdf.inputs['Alpha'])
        if hasattr(nm, "surface_render_method"):
            nm.surface_render_method = 'DITHERED'
    if r["mr"]:
        # Image -> Separate Color -> G / B: the exporter recognizes this as a
        # glTF metallicRoughnessTexture
        tm = nt.nodes.new('ShaderNodeTexImage')
        tm.image = r["mr"]
        nt.links.new(uvn.outputs['UV'], tm.inputs['Vector'])
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(tm.outputs['Color'], sep.inputs['Color'])
        nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
        nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])
    if r["normal"]:
        tn = nt.nodes.new('ShaderNodeTexImage')
        tn.image = r["normal"]
        nt.links.new(uvn.outputs['UV'], tn.inputs['Vector'])
        nmap = nt.nodes.new('ShaderNodeNormalMap')
        nmap.space = 'TANGENT'
        nmap.uv_map = "BakeUV"
        nt.links.new(tn.outputs['Color'], nmap.inputs['Color'])
        nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])
    if emit_img:
        te = nt.nodes.new('ShaderNodeTexImage')
        te.image = emit_img
        nt.links.new(uvn.outputs['UV'], te.inputs['Vector'])
        nt.links.new(te.outputs['Color'], bsdf.inputs['Emission Color'])
        bsdf.inputs['Emission Strength'].default_value = strength
    for o in members:
        o.material_slots[0].material = nm

# BakeUV becomes the only (so TEXCOORD_0) UV map
for o in objs:
    for uv in [u for u in o.data.uv_layers if u.name != "BakeUV"]:
        o.data.uv_layers.remove(uv)
    o.data.uv_layers["BakeUV"].active_render = True

# Final color atlases: JPEG, except the ones with alpha (they stay PNG)
for r in results.values():
    if not r["alpha"]:
        store(r["color"], 'JPEG')
shutil.rmtree(WORK_DIR, ignore_errors=True)
log("textures written to", TEX_DIR)

# ---------------------------------------------------------------- area lights
# KHR_lights_punctual has no area lights, so the exporter drops them. Write
# them into the glTF scene's extras instead (the path tracer's loader reads
# "pt_area_lights"): 15 floats per light, in glTF (Y-up) coordinates:
#   center(3) edge_x(3) edge_y(3) emit_dir(3) radiance(3)
# Radiance from Cycles' power: a one-sided Lambertian emitter of area A and
# power P has L = P / (pi A). Disks/ellipses become rectangles of equal area.
def to_gltf(v):
    return (v.x, v.z, -v.y)


area_vals = []
for o in scene.objects:
    if o.type != 'LIGHT' or o.data.type != 'AREA' or o.hide_render or not o.visible_get():
        continue
    L = o.data
    sx = L.size
    sy = L.size_y if L.shape in ('RECTANGLE', 'ELLIPSE') else L.size
    if L.shape in ('DISK', 'ELLIPSE'):
        k = math.sqrt(math.pi / 4)
        sx, sy = sx * k, sy * k
    mw = o.matrix_world
    ex = mw.col[0].xyz * sx
    ey = mw.col[1].xyz * sy
    nrm = -mw.col[2].xyz.normalized()  # area lights emit along local -Z
    area = ex.cross(ey).length
    if area <= 0:
        continue
    rad = [L.energy / (math.pi * area) * c for c in L.color]
    area_vals += [*to_gltf(mw.translation), *to_gltf(ex), *to_gltf(ey), *to_gltf(nrm), *rad]
    log(f"area light {o.name}: {sx:.2f} x {sy:.2f} m, {L.energy:.0f} W, radiance {[round(r, 2) for r in rad]}")
scene["pt_area_lights"] = " ".join(f"{v:.6g}" for v in area_vals)
log(f"{len(area_vals) // 15} area lights written to scene extras")

# ---------------------------------------------------------------- export
os.makedirs(os.path.dirname(os.path.abspath(OUT_PATH)), exist_ok=True)
# The textures are already JPEG / PNG files. .gltf: reference them where they
# are (keep originals). .glb: AUTO embeds each file's bytes as they are.
kw = dict(filepath=OUT_PATH, export_format='GLTF_SEPARATE' if SEPARATE else 'GLB',
          export_cameras=True, export_lights=True,
          export_extras=True,
          export_apply=True, use_renderable=True, export_yup=True,
          export_image_format='AUTO', export_keep_originals=SEPARATE,
          export_draco_mesh_compression_enable=False)
try:
    bpy.ops.export_scene.gltf(**kw)
except TypeError as e:  # option renamed in this Blender version
    log("export option problem:", e, "- retrying with defaults")
    for k in ('export_image_format', 'use_renderable', 'export_extras'):
        kw.pop(k, None)
    bpy.ops.export_scene.gltf(**kw)
log("exported", OUT_PATH, f"{os.path.getsize(OUT_PATH) / 1e6:.1f} MB")
tex_bytes = sum(e.stat().st_size for e in os.scandir(TEX_DIR) if e.is_file())
log(f"textures: {tex_bytes / 1e6:.1f} MB in {TEX_DIR}, "
    f"{sum(1 for i in bpy.data.images if i.has_data)} images still in memory")

if OUT_BLEND:
    bpy.ops.wm.save_as_mainfile(filepath=OUT_BLEND, copy=True)
    log("saved baked copy", OUT_BLEND)
log("done")
