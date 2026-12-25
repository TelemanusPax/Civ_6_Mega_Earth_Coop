"""Takes rigs, meshes and textures of game units out of the packages, for use as reference in Blender.
extract.unit("Musketman_ArmorA") -> dict of numpy arrays; nothing in the game folder is changed."""
import functools, json, os, sys
import numpy as np
from civ6_blp import GAME, Package
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "build", "u3d", "game"))


def __getattr__(n):
    """INDEX, the list of all unit models of the installed game (index_units.py makes it): read when it is first wanted, so that nobody needs the game to build a man"""
    if n != "INDEX":
        raise AttributeError(n)
    f = os.path.join(OUT, "index.json")
    if not os.path.exists(f):
        raise FileNotFoundError("%s is missing: run python index_units.py (needs Civilization VI on this PC, see where.py)" % f)
    globals()["INDEX"] = json.load(open(f))
    return INDEX


@functools.lru_cache(4)
def pack(path):
    p = Package(path)
    r = p.root()
    p.vbs, p.ibs, p.texs = r["m_VBs"], r["m_IBs"], r["m_Textures"]
    p.entries = {x["pEntry"]["m_Name"]: x["pEntry"] for x in r["m_Entries"]}
    return p


def octa(e):
    z = 1 - np.abs(e[:, 0]) - np.abs(e[:, 1])
    t = np.maximum(-z, 0)
    v = np.stack([e[:, 0] + np.where(e[:, 0] >= 0, -t, t), e[:, 1] + np.where(e[:, 1] >= 0, -t, t), z], 1)
    return v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-9)


def quat(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def local(t):
    m = np.eye(4)
    f = t["Flags"]
    if f & 1:
        m[:3, 3] = t["Position"]
    r = quat(t["Orientation"]) if f & 2 else np.eye(3)
    if f & 4:
        r = r @ np.array(t["ScaleShear"]).reshape(3, 3).T
    m[:3, :3] = r
    return m


def skeleton(g):
    sk = g["m_ModelSkeleton"]
    names = [n for n in (sk["m_BoneNames"] and [sk.p.value(o.a, "String::BasicT") for o in sk["m_BoneNames"]])]
    par, loc, inv = [], [], []
    for b in sk["m_Bones"]:
        par.append(b["ParentIndex"])
        loc.append(local(b["LocalTransform"]))
        inv.append(np.array(b["InverseWorld4x4"]).reshape(4, 4).T)
    world = []
    for i, m in enumerate(loc):
        world.append(m if par[i] < 0 else world[par[i]] @ m)
    return dict(names=names, parent=np.array(par), local=np.array(loc), world=np.array(world), inverse=np.array(inv))


def unit(name):
    rec = sys.modules[__name__].INDEX[name]
    p = pack(rec["path"])
    q = p.entries[name.split(":")[-1]]
    base = next(u for u in q["m_kExtensibleCollection"]["m_Data"] if u.ty.endswith("BaseModelData_Entry"))
    bd, md = base["m_BehaviorDesc"], base["m_ModelDesc"]
    sk = [skeleton(g) for g in bd["m_GrannyModels"]]
    ids = [o.p.value(o.a, "int32") for o in bd["m_MeshBindingBoneIDs"]]
    out = dict(name=name, skeletons=sk, meshes=[], materials=rec["mats"], anims=rec["anims"], points=points(q))
    out["bindings"] = [{n: b[n] for n in b.names()} for b in bd["m_MeshBindings"]]
    out["info"] = [{n: b[n] for n in b.names()} for b in bd["m_ModelInfo"]]
    groups, meshes = md["m_PrimGroups"], md["m_Meshes"]
    for mi, m in enumerate(meshes):
        bones = [ids[k] for k in range(len(ids))]
        for g in groups[m["m_nGroupStart"]:m["m_nGroupStart"] + m["m_nGroupCount"]]:
            for u in g["m_UserData"]["m_Data"]:
                if u.ty != "ModelPrimGroupData":
                    continue
                vb, ib = p.vbs[u["m_VertexBuffer"]], p.ibs[u["m_IndexBuffer"]]
                st = vb["m_nSize"] // vb["m_nVertexCount"]
                b = np.frombuffer(p.d, np.uint8, vb["m_nSize"], p.big() + vb["m_nOffset"]).reshape(-1, st)
                f = np.frombuffer(p.d, "<u2", ib["m_nIndexCount"], p.big() + ib["m_nOffset"])
                f = f[u["m_nFirstIndex"]:u["m_nFirstIndex"] + u["m_nIndexCount"]].reshape(-1, 3).astype(int) + u["m_nBaseVertexIndex"]
                used = np.unique(f)
                back = np.zeros(len(b), int)
                back[used] = np.arange(len(used))
                b, f = b[used], back[f]
                e = dict(co=np.frombuffer(b[:, :6].tobytes(), "<f2").reshape(-1, 3).astype(float),
                         no=octa(np.frombuffer(b[:, 6:8].tobytes(), np.int8).reshape(-1, 2) / 127.0),
                         uv=np.frombuffer(b[:, 8:12].tobytes(), "<f2").reshape(-1, 2).astype(float),
                         tri=f, material=g["m_nMaterialID"], mesh=mi, bound=m["m_nBoundBones"], state=g["m_nStateMask"])
                if st == 32:
                    e["bi"], e["bw"] = b[:, 12:16].astype(int), b[:, 16:20] / 255.0
                out["meshes"].append(e)
    out["boneids"] = ids
    return out


def fnv(s):
    h = 0x811c9dc5
    for c in s.encode():
        h = ((h ^ c) * 0x01000193) & 0xffffffff
    return h


def points(q):
    """attachment points: name -> (bone index, 4x4 offset in the bone's space)"""
    names, out = [], {}
    for u in q["m_kExtensibleCollection"]["m_Data"]:
        if u.ty == "AttachmentPointList":
            for n in u.names():
                v = u[n]
                if isinstance(v, list):
                    names += [name_of(a) for a in v if a.ty == "AttachmentPointCookData"]
    base = next(u for u in q["m_kExtensibleCollection"]["m_Data"] if u.ty.endswith("BaseModelData_Entry"))
    bd, p = base["m_BehaviorDesc"], q.p
    ids = [p.value(o.a, "int32") for o in bd["m_SpecialBoneIDs"]]
    off = [np.frombuffer(p.d, "<f4", 16, o.a).reshape(4, 4).T for o in bd["m_SpecialBoneOffsets"]]
    lab = {p.u32(o.a): p.u32(o.a + 4) for o in bd["m_BoneLabels"]}
    for n in names:
        if fnv(n) in lab:
            i = lab[fnv(n)]
            out[n] = (ids[i], off[i].copy())
    return out


def name_of(a):
    ix = a.p.u64(a.a)
    o = a.p.u64(a.p.at(ix)[0])
    b = a.p.at(o)[0]
    return a.p.d[b + 8:b + 8 + a.p.u32(b + 4)].decode("latin1")


if __name__ == "__main__":
    n = sys.argv[1] if len(sys.argv) > 1 else "Musketman_ArmorA"
    u = unit(n)
    s = u["skeletons"][0]
    for i, b in enumerate(s["names"]):
        print(i, b, s["parent"][i], s["world"][i][:3, 3].round(2), "err", float(np.abs(s["world"][i] @ s["inverse"][i] - np.eye(4)).max().round(4)))
    print(u["bindings"], u["info"], u["boneids"])
    for m in u["meshes"]:
        print({k: (v.shape if hasattr(v, "shape") else v) for k, v in m.items()}, m["co"].min(0).round(2), m["co"].max(0).round(2), m.get("bi", np.zeros(1)).max())
    print(u["points"])
    print(u["materials"])
    print(sorted(set(u["anims"])))
