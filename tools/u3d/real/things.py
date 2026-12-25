"""Runs inside Blender: writes down the weapons that the men hold, so that hands and poses can be worked out without Blender.
  python things.py [names]    -> build/u3d/things.pkl: {man: dict(kind, name, P, T (points, triangles of the whole thing), core (points of it without sling and bayonet), dots (close points of the core), marks)}, cm, in the thing's own space:
  Reads what men/<name>.py has built (build/u3d/wardrobe), without names all of them. The others keep their place in the file.
  guns: x along the barrel, z up, the origin at the wrist of the stock; bows: z along the grip"""
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
import numpy as np


def main(names):
    import dress, hold, mh
    from kit import firearm
    CM, file = 1 / 13.46, os.path.join(mh.OUT, "things.pkl")
    out = pickle.load(open(file, "rb")) if os.path.exists(file) else {}

    def mesh(p):
        s = p.fs
        T = [(p.lv[a], p.lv[i], p.lv[i + 1]) for a, b in zip(s[:-1], s[1:]) for i in range(a + 1, b - 1)]
        return p.v / CM, np.array(T, np.int32)
    for who in names or [f[:-4] for f in sorted(os.listdir(os.path.join(mh.OUT, "wardrobe"))) if os.path.exists(os.path.join(HERE, "men", f[:-4] + ".py"))]:
        d = pickle.load(open(os.path.join(mh.OUT, "wardrobe", who + ".pkl"), "rb"))
        L = []
        if d.get("gun"):
            g = {k: v for k, v in d["gun"].items() if k not in ("name", "right", "left")}
            L.append(("gun", d["gun"]["name"], firearm.make(d["gun"]["name"], **g), firearm.make(d["gun"]["name"], **{k: v for k, v in g.items() if k not in ("sling", "bayonet")})))
        for q in d.get("held", []):
            L.append((q["kind"], q["name"], dress._thing(q), None))
        for kind, name, p, core in L:
            c = p if core is None else core
            P, T = mesh(p)
            m = {k: np.asarray(v, float) / CM for k, v in getattr(p, "marks", {}).items()}
            out[who] = dict(kind=kind, name=name, P=P, T=T, core=c.v / CM, dots=hold.dots(c), marks=m)
            print("THING", who, kind, name, "points", len(P), "box", P.min(0).round(1), P.max(0).round(1), "core", (c.v / CM).min(0).round(1), (c.v / CM).max(0).round(1), {k: v.round(1).tolist() for k, v in m.items()}, flush=True)
        S = []                                                  # sheathed swords, quivers and the like: where they hang in the rest pose, arms keep clear of them
        for q in d.get("props", []):
            M, p = np.array(q.get("at", np.eye(4)), float), dress._thing(q)
            S.append((p.v / CM @ M[:3, :3].T + M[:3, 3], dict(q.get("share") or {q.get("bone", "Pelvis"): 1.0})))
            print("  worn:", q["name"], S[-1][0].min(0).round(0), S[-1][0].max(0).round(0), S[-1][1], flush=True)
        out[who]["props"] = S
    pickle.dump(out, open(file, "wb"))


if __name__ == "__main__":
    if "bpy" in sys.modules:
        main(sys.argv[sys.argv.index("--") + 1:])
    else:
        import subprocess, where
        r = subprocess.run([where.blender(), "-b", "--factory-startup", "-P", os.path.abspath(__file__), "--"] + sys.argv[1:], capture_output=True, text=True, errors="replace")
        print("\n".join(l for l in r.stdout.splitlines() if l.startswith(("THING", "  worn", "Traceback", "  File")) or "Error" in l))
