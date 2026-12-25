"""The body data of the MakeHuman project in one file, body.xz: the bare mesh hm08 with its 1258 shape controls, the default rig and its weights. MakeHuman released all of it as CC0
(public domain); it was taken unchanged from the data folder of the Blender add-on MPFB 2.0.18, so the add-on itself is not needed.
  data()                   dict(v, uv, f, t, g: the mesh as in base.obj;  targets: name -> (points, moves);  rig: rig.default.json;  weights: name -> (points, 2);  source)
  python body_pack.py      packs it again from the add-on installed in Blender (only for a newer version of the data)"""
import functools, glob, gzip, json, lzma, os, pickle, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
FILE = os.path.join(HERE, "body.xz")


@functools.lru_cache(None)
def data():
    with lzma.open(FILE) as h:
        d = pickle.load(h)
    n = np.cumsum([0] + d["count"])
    i, m = d.pop("step").astype(np.int64), d.pop("moves").T / 1000        # moves are kept as whole thousandths, exactly as they are written in the original files
    d["targets"] = {}
    for a, b, k in zip(n[:-1], n[1:], d.pop("names")):
        d["targets"][k] = (np.cumsum(i[a:b]).astype(np.int32), m[a:b])
    del d["count"]
    return d


def pack():
    sys.path.insert(0, os.path.join(HERE, ".."))
    import where
    D = where.mpfb()
    if not D:
        raise SystemExit("The add-on MPFB is not installed in Blender")
    v, vt, F, T, G, g = [], [], [], [], {}, None
    for l in open(os.path.join(D, "3dobjs", "base.obj")):
        c = l.split()
        if not c:
            continue
        if c[0] == "v":
            v.append([float(x) for x in c[1:4]])
        elif c[0] == "vt":
            vt.append([float(x) for x in c[1:3]])
        elif c[0] == "g":
            g = c[1]
            G.setdefault(g, [])
        elif c[0] == "f":
            G[g].append(len(F))
            q = [x.split("/") for x in c[1:]]
            F.append([int(x[0]) - 1 for x in q])
            T.append([int(x[1]) - 1 for x in q])
    names, count, step, moves, root = [], [], [], [], os.path.join(D, "targets")
    for f in sorted(glob.glob(os.path.join(root, "**", "*.target.gz"), recursive=True)):
        i, d = [], []
        for l in gzip.open(f, "rt"):
            c = l.split()
            if len(c) == 4 and c[0].isdigit():
                i.append(int(c[0]))
                d.append([float(x) for x in c[1:]])
        d = np.array(d).reshape(-1, 3)
        k = np.round(d * 1000).astype(np.int16)
        assert (k / 1000 == d).all() and (np.diff(i) > 0).all(), f
        names.append(os.path.relpath(f, root).replace("\\", "/")[:-10])
        count.append(len(i))
        step.append(np.diff(i, prepend=0).astype(np.uint16))
        moves.append(k)
    J = lambda f: json.load(open(os.path.join(D, "rigs", "standard", f)))
    out = dict(v=np.array(v), uv=np.array(vt), f=np.array(F, np.int32), t=np.array(T, np.int32), g={k: np.array(x, np.int32) for k, x in G.items()}, names=names, count=count, step=np.concatenate(step),
               moves=np.concatenate(moves).T.copy(), rig=J("rig.default.json"), weights={k: np.array(x, float).reshape(-1, 2) for k, x in J("weights.default.json")["weights"].items()},
               source="MakeHuman, CC0, from MPFB 2.0.18")
    with lzma.open(FILE, "wb", preset=9) as h:
        pickle.dump(out, h, protocol=4)
    print(FILE, "%.1f MB" % (os.path.getsize(FILE) / 1e6), len(names), "controls")


if __name__ == "__main__":
    pack()
