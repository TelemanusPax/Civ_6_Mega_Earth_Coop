"""A Figure is one rigged model: the game's skeleton plus parts skinned to its bones. Animations are the game's own (see civrig.action)."""
import os, pickle, sys
import numpy as np
import bpy
from mathutils import Matrix
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "build", "u3d")
sys.path.insert(0, os.path.dirname(HERE))
from . import mat
from .core import Part, join


def rig(name):
    """skeleton and attachment points of a game model (cached)"""
    f = os.path.join(OUT, "rigs", name.replace(":", "_") + ".pkl")
    if not os.path.exists(f):
        import extract
        u = extract.unit(name)
        os.makedirs(os.path.dirname(f), exist_ok=True)
        pickle.dump(dict(skeletons=u["skeletons"], points=u["points"], anims=sorted(set(u["anims"]))), open(f + ".tmp%d" % os.getpid(), "wb"))
        os.replace(f + ".tmp%d" % os.getpid(), f)
    return pickle.load(open(f, "rb"))


def curvature(p):
    """per vertex: how sharp the surface bends outwards (edge) and inwards (cav), 0..1"""
    n = p.normals()
    nx = p.lv.copy()
    last = p.fs[1:] - 1
    nx[:-1] = p.lv[1:]
    nx[last] = p.lv[p.fs[:-1]]
    e = np.unique(np.sort(np.stack([p.lv, nx], 1), 1), axis=0)
    a, b = e[:, 0], e[:, 1]
    d = p.v[b] - p.v[a]
    l2 = np.maximum((d * d).sum(1), 1e-10)
    s, c = np.zeros(len(p.v)), np.zeros(len(p.v))
    np.add.at(s, a, -(d * n[a]).sum(1) / l2)
    np.add.at(s, b, (d * n[b]).sum(1) / l2)
    np.add.at(c, a, 1)
    np.add.at(c, b, 1)
    k = s / np.maximum(c, 1) * .03
    for _ in range(1):                                          # one light blur
        t = np.zeros(len(p.v))
        np.add.at(t, a, k[b])
        np.add.at(t, b, k[a])
        k = .6 * k + .4 * t / np.maximum(c, 1)
    return np.clip(k, 0, 1), np.clip(-k, 0, 1)


def four_bones(W):
    """the game allows four bones per point. The fourth fades out as it comes down to the fifth: a hard cut would change bones from one point to the next, and the surface would crease along that line"""
    W = np.where(W < 1e-3, 0, W)
    if W.shape[1] > 4:
        fifth = -np.partition(-W, 4, axis=1)[:, 4:5]
        W = W * np.clip((W - fifth) / (.5 * fifth + 1e-4), 0, 1)
    return W


def set_weights(ob, w, bones=None, steps=128):
    """vertex groups from weight arrays (in steps of 1/128; fine meshes need finer steps, or their surface shows terraces when it bends)"""
    if not w:
        return
    names = [b for b in w if bones is None or b in bones]
    W = np.stack([w[b] for b in names], 1)
    W = four_bones(W)
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    Q = np.round(W * steps).astype(int)
    for j, b in enumerate(names):
        q = Q[:, j]
        if not q.any():
            continue
        g = ob.vertex_groups.new(name=b)
        o = np.argsort(q, kind="stable")
        s = q[o]
        cut = np.nonzero(np.diff(s))[0] + 1
        for ix in np.split(o, cut):
            if q[ix[0]]:
                g.add(ix.tolist(), q[ix[0]] / float(steps), "REPLACE")


class Figure:
    """f = Figure("Barqandaz", "Musketman_ArmorA"); f.add(part, "coat"); f.hold(gun, "WeaponPrimary", "gun"); f.build()"""

    def __init__(self, name, rig_name="Musketman_ArmorA", place=None, at=None, turn=0.0):
        """place: {bone: (x, y, z)} new rest positions for the bones of a machine (their direction stays, so the game's animations still fit;
        children move along unless they are placed too). at, turn: where the finished figure stands on the stage"""
        self.name, self.rig_name = name, rig_name
        r = rig(rig_name)
        self.sk, self.points, self.anims = r["skeletons"][0], dict(r["points"]), r["anims"]
        self.names = self.sk["names"]
        self.at, self.turn = at, turn
        self.moves = {}                                         # own names for animations: idle, run, attack, death (see moves.py)
        self.riders, self.seats, self.on_spot = [], [], False   # figures that ride on this one or serve it
        self.show = {}                                          # hints for the pictures, e.g. dict(ground="sand", anim="...")
        if place:
            sk = dict(self.sk)
            W, P = sk["world"].copy(), sk["parent"]
            for b in place:
                if b not in self.names:
                    raise KeyError("%s has no bone '%s'; bones: %s" % (rig_name, b, ", ".join(self.names)))
            for i, n in enumerate(self.names):
                if n in place:
                    W[i, :3, 3] = place[n]
                elif P[i] >= 0:
                    W[i, :3, 3] = sk["world"][i, :3, 3] + W[P[i], :3, 3] - sk["world"][P[i], :3, 3]
            sk["world"] = W
            self.sk = sk
        self.parts, self.objects, self.arm = {}, {}, None
        self.hairs = []

    def bone(self, n):
        """rest matrix (4x4) of a bone in the world"""
        return self.sk["world"][self.names.index(n)]

    def pos(self, n):
        return self.bone(n)[:3, 3].copy()

    def point(self, n):
        b, off = self.points[n]
        return self.names[b], self.sk["world"][b] @ off

    def add(self, part, label="body", bone=None):
        """a part placed where it sits in the rest pose. It needs weights (part.w) or a bone"""
        if bone:
            part = part.skin(bone)
        if not part.w:
            raise ValueError("%s: '%s' has no weights; give a bone or use skin()" % (self.name, label))
        self.parts[label] = self.parts[label] + part if label in self.parts else part
        return self

    def hold(self, part, point="WeaponPrimary", label=None):
        """a part modelled in the space of an attachment point (weapons: along +X, up +Z, grip at the origin)"""
        b, m = self.point(point)
        return self.add(part.xf(m), label or point, b)

    def carry(self, other, point, scale=1.0):
        """another Figure sits or stands at one of this figure's attachment points (rider on the horse, crew at the gun) and moves along"""
        self.riders.append(other)
        self.seats.append((point, scale))
        other.on_spot = "RiderAttach" in self.points            # a mounted fighter: horse and man would both move ahead
        return self

    def build(self, collection=None):
        import civrig
        self.arm = civrig.armature(self.name, self.sk)
        self.arm["rig"] = self.rig_name
        for label, p in self.parts.items():
            self.objects[label] = make_object(p, "%s_%s" % (self.name, label), self.arm, self.names)
        for h in self.hairs:
            h(self)
        self.arm.hide_render = True
        if self.at is not None:
            self.arm.location = self.at
        self.arm.rotation_euler = (0, 0, np.radians(self.turn))
        for r, (point, scale) in zip(self.riders, self.seats):
            if r.arm is None:
                r.build()
            b, off = self.points[point]
            civrig.ride(r.arm, self.arm, self.names[b], off, scale)
        return self

    def play(self, anim, start=0, name=None):
        """plays a game animation, or one of the figure's own moves (idle run attack death ...); short ones repeat"""
        import civrig
        anim = self.moves.get(anim, anim).lstrip("!")
        act, n = civrig.action(self.arm, anim, name, start, not (self.on_spot or "RiderAttach" in self.points))
        for fc in [] if "Death" in anim else act.layers[0].strips[0].channelbag(act.slots[0]).fcurves:
            if len(fc.keyframe_points) > 1:
                fc.modifiers.new("CYCLES")
        return act, n


def make_object(p, name, arm=None, bones=None, smooth_angle=None):
    e, c = curvature(p)
    p = p.copy()
    p.at.setdefault("rest", p.v.copy())
    p.at["edge"], p.at["cav"] = np.maximum(e, p.at.get("edge", 0)), np.maximum(c, p.at.get("cav", 0))
    p.at.setdefault("tint", np.zeros((len(p.v), 3)))
    me = p.mesh(name)
    for m in p.mats:
        me.materials.append(mat.make(m))
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if arm is not None and p.w:
        set_weights(ob, p.w, bones)
        md = ob.modifiers.new("Armature", "ARMATURE")
        md.object = arm
        ob.parent = arm
    return ob
