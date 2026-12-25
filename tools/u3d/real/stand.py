"""How our men stand and hold their weapons. Nothing is taken from the game's animations: legs, trunk and head are set here by a few angles, arms and hands are worked out by posing.py.
  python stand.py [usa ...] [--quick]     writes the poses of every man below into poses/<who>.npz: names, parent, rest (cm) and for every pose one matrix per bone, <pose>/fingers, <pose>/thing (weapon -> world)
Every pose follows the man's reference picture. The first one, "stand", is his default pose; the clothes fold in it.
  left, right: (cm forwards, cm sideways from the middle, degrees outwards) of the feet; hips, chest, head: degrees against straight ahead (turn to the left, lean forwards, tilt to his right); sway: how far the hips stand in front of the ankles"""
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
import numpy as np
import fit, mh, persons, worn
from posing import Grip, Scene, U, Wall, dot, mv, rigid, spin

HEAD = dict(usa="afro", russia="euro", ottoman="turk", lakota="lakota", qing="qing")


def turned(a):
    """rotation: a[0] to the left, a[1] forwards, a[2] towards his right side"""
    z, y, x = np.radians(np.asarray(a, float))
    return fit.about((0, 0, 1), z) @ fit.about((0, 1, 0), y) @ fit.about((1, 0, 0), x)


def half(A, B, t=.5):
    """rotation between two"""
    return A @ worn._exp(worn._log(A.T @ B) * t)


def body(left, right, hips=(0, 0, 0), chest=(0, 0, 0), head=(0, 0, 0), flex=.9993, lean=0.0, sway=2.4):
    """trunk, head and legs -> {bone: 4x4 from the rest pose}. A leg turns as one piece from the hip, the knee points over the toes, the foot lies flat. flex: how straight the legs are; lean: cm by which the left knee is looser"""
    at, D = fit.at, {}
    hips = np.array(hips, float)
    A = {s: np.array([at(s + "Foot")[0] + q[0], q[1] * sg, at(s + "Foot")[2]]) for s, q, sg in (("L", left, 1), ("R", right, -1))}
    len_ = {s: (np.linalg.norm(at(s + "Shin") - at(s + "Leg")), np.linalg.norm(at(s + "Foot") - at(s + "Shin"))) for s in "LR"}
    P = np.array([at("Pelvis")[0] + (left[0] + right[0]) / 2 + sway, (A["L"][1] + A["R"][1]) / 2, 0.0])
    for _ in range(12):                                         # the hips tilt until both legs are equally straight
        Rp = turned(hips)
        H0 = {s: Rp @ (at(s + "Leg") - at("Pelvis")) for s in "LR"}
        q = {s: A[s][2] + np.sqrt((flex * sum(len_[s])) ** 2 - ((P + H0[s] - A[s])[:2] ** 2).sum()) - H0[s][2] for s in "LR"}
        hips[2] += np.degrees(np.arctan2(q["L"] - q["R"] - lean, H0["L"][1] - H0["R"][1])) * .7
    P[2] = min(q.values())
    D["Pelvis"] = rigid(Rp, at("Pelvis"), P)
    for s, q, sg in (("L", left, 1), ("R", right, -1)):
        toe = at(s + "Toe1") - at(s + "Foot")
        Y = fit.about((0, 0, 1), np.radians(q[2] * sg) - np.arctan2(toe[1], toe[0]))
        H, (la, lb) = P + H0[s], len_[s]
        v = A[s] - H
        d = np.linalg.norm(v)
        u = v / d
        x = (la * la - lb * lb + d * d) / (2 * d)
        t = np.radians(q[2] * sg)
        fw = np.array([np.cos(t), np.sin(t), 0])
        fw = fw - u * (u @ fw)                                  # the knee looks where the toes look
        K = H + u * x + fw / np.linalg.norm(fw) * np.sqrt(max(la * la - x * x, 0))
        for b, a, c, p, r in (("Leg", "Leg", "Shin", H, K), ("Shin", "Shin", "Foot", K, A[s])):
            old = Y @ (at(s + c) - at(s + a))
            D[s + b] = rigid(fit.turn(old, r - p) @ Y, at(s + a), p)
        D[s + "LegTwist01"] = D[s + "Leg"]
        D[s + "Foot"] = D[s + "Toe1"] = rigid(Y, at(s + "Foot"), A[s])
    go = lambda b, p: D[p][:3, :3] @ at(b) + D[p][:3, 3]
    Rc, Rh = turned(chest), turned(head)
    D["Spine1"] = rigid(half(Rp, Rc), at("Spine1"), go("Spine1", "Pelvis"))
    D["Ribcage"] = rigid(Rc, at("Ribcage"), go("Ribcage", "Spine1"))
    D["Neck"] = rigid(half(Rc, Rh), at("Neck"), go("Neck", "Ribcage"))
    D["Head"] = rigid(Rh, at("Head"), go("Head", "Neck"))
    return D


def gun(yaw, pitch, at, roll=0.0):
    """barrel turned to his left and up, the origin (wrist of the stock) at a place; roll: 0 = sights up, + = sights towards his right"""
    a, b = np.radians((yaw, pitch))
    X = np.array([np.cos(a) * np.cos(b), np.sin(a) * np.cos(b), np.sin(b)])
    Y = np.array([-np.sin(a), np.cos(a), 0])
    G = np.eye(4)
    G[:3, :3] = fit.about(X, np.radians(roll)) @ np.stack([X, Y, np.cross(X, Y)], 1)
    G[:3, 3] = at
    return G


def upright(top, at, lean=(0, 0)):
    """barrel upwards; top: direction in which the sights look; lean: cm per cm that the muzzle leans forwards and to his left"""
    X = U(np.array([lean[0], lean[1], 1.0]))
    Z = np.array([*top, 0.0])
    Z = U(Z - X * (Z @ X))
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = np.stack([X, np.cross(Z, X), Z], 1), at
    return G


def grip(side, thing, G, along, side_, round_=(14, 45), slant=(72, 10, 50, 100), axis=0, **k):
    """side_: on which side of the handle the hand lies, a direction in the world for the thing standing at G"""
    B = G[:3, :3].T @ U(np.array(side_, float))
    a = np.eye(3)[axis]
    B = U(B - a * (B @ a))
    return Grip(side, thing, axis, along, (0, round_[0], -round_[1], round_[1]), slant, B, np.cross(a, B), **k)


# ------------------------------------------------------------------ the men
def usa(t):
    """parade rest as in the photograph of the 4th US Colored Infantry: butt on the ground before the right foot, muzzle in front of the breast, the left hand on the barrel just above the right"""
    G = upright((-.25, 1), (24, -15, 27), (-.02, .11))
    return dict(legs=dict(left=(5, 10.5, 14), right=(-4, 10.5, 24), hips=(-5, 0, 0), chest=(-2, 1, 0), head=(3, 1, 0), lean=.8), G=G, ground=-.7, loose=((3, 3, 3), (4, 4, 12)),
                hands=dict(R=grip("R", t, G, (84.0, 1.5, 78, 88), (.7, -.7, 0)), L=grip("L", t, G, (94.5, 1.5, 90, 100), (.7, .7, 0))), apart=("L", "R", 10.0))


def russia(t):
    """present arms as the sentry of the print holds it: the rifle upright before his left side, the left hand at the breast, the right one low on the wrist of the stock"""
    G = upright((-1, .12), (24, 11.5, 95), (-.01, .035))
    return dict(legs=dict(left=(0, 7.6, 24), right=(0, 7.6, 24), hips=(0, -1, 0), chest=(1, -1, 0), head=(-2, 0, 0)), G=G, loose=((2.5, 1.2, 3), (1.5, 2.5, 14)),
                hands=dict(L=grip("L", t, G, (33, 2, 28, 38), (.5, .86, 0)), R=grip("R", t, G, (1, 1.5, -2, 4), (.8, -.6, 0), slant=(95, 14, 60, 135))))


def ottoman(t):
    """ready to charge, as in the print: the musket across the waist, right hand on the wrist of the stock at the hip, left hand under the fore-end just before the lock"""
    G = gun(52, 20, (15, -15, 96))
    return dict(legs=dict(left=(12, 14, 14), right=(-12, 13, 40), hips=(-10, 4, 0), chest=(-12, 10, 0), head=(16, 0, 0), flex=.992), G=G, loose=((4, 4, 3), (5, 5, 6)),
                hands=dict(R=grip("R", t, G, (0, 1.2, -2.5, 3), (.55, -.5, .5)), L=grip("L", t, G, (28, 3, 22, 38), (.1, .3, -1))))


def lakota(t):
    """the short rifle slanting before the body, muzzle up to his left"""
    G = gun(80, 42, (22, -13, 100))
    return dict(legs=dict(left=(5, 12, 16), right=(-4, 10.5, 26), hips=(-6, 0, 0), chest=(-3, 2, 0), head=(8, 0, 0)), G=G, loose=((3, 3, 3), (6, 6, 8)),
                hands=dict(R=grip("R", t, G, (0, 1.2, -2.5, 3), (.55, -.5, .5)), L=grip("L", t, G, (31, 2, 28, 38), (.5, .4, -.7))))


def qing(t):
    """the bow lowered in his left hand, the right arm at ease. The string passes outside his forearm"""
    X, Z = U(np.array([.88, -.34, -.30])), np.array([.32, .04, .95])
    Z = U(Z - X * (Z @ X))
    G = np.eye(4)
    G[:3, :3], G[:3, 3] = np.stack([X, np.cross(Z, X), Z], 1), (26, 29, 100)
    z = np.arange(-57, 58, 3.0)
    string = np.stack([np.full(len(z), -20.6), 0 * z, z], 1)

    def more(o, wall):
        Q = np.einsum("nij,pj->npi", o["Rg"], string) + o["tg"][:, None]
        c = 0
        for a, b, r in ((o["L"]["S"], o["L"]["E"], 7.4), (o["L"]["E"], o["L"]["W"], 6.6), (o["L"]["W"], o["L"]["W"] + 8 * U(o["L"]["W"] - o["L"]["E"]), 4.0)):
            d = (b - a)[:, None]
            k = np.clip(dot(Q - a[:, None], d) / dot(d, d), 0, 1)[..., None]
            c = c + (np.maximum(r - np.linalg.norm(Q - a[:, None] - d * k, axis=-1).min(1), 0) / .5) ** 2
        return c + (np.maximum(.8 - wall.gap(Q).min(1), 0) / .5) ** 2
    return dict(legs=dict(left=(4, 13, 18), right=(-4, 12, 28), hips=(-5, 0, 0), chest=(0, 1, 0), head=(6, 0, 0)), easy=dict(L=(5.0, -10.0, 0.0)), G=G, loose=((4, 4, 4), (6, 5, 14)), more=more,
                hands=dict(L=grip("L", t, G, (0, .8, -1.5, 1.5), (-.4, 1, 0), axis=2, slant=(75, 10, 50, 100)), R=dict(at=(12, -30, 90), to=(.25, .08, -1), thumb=(.85, .5, .2), loose=(3.0, 10.0))))


def sights(t, V0, feet, hips, chest, height=4.9, pocket=(10.6, -14.5, 140.5), seed=1):
    """standing and firing. The butt sits in the hollow of the right shoulder, the barrel is level, and neck and head bend until the right eye looks along it: found by trying, the bends are shared between the joints.
    -> (matrices of trunk, head and legs, place of the weapon)"""
    import eyes
    from posing import evolve
    eye = eyes.ball(V0, "r")[0] + fit.head_move(V0)
    at, butt = fit.at, np.array(t["marks"]["butt"], float)
    bend = lambda x, y: fit.about((1, 0, 0), np.radians(x)) @ fit.about((0, 1, 0), np.radians(y))
    yaw = lambda a: fit.about((0, 0, 1), np.radians(a))

    def pose(v):
        lean, tilt, nx, ny, hx, hy, hz, by, bz = v
        c = (chest[0], chest[1] + lean, chest[2] + tilt)
        D = body(feet[0], feet[1], hips, c, (0, 0, 0), flex=.996)
        Rc = D["Ribcage"][:3, :3]
        go = lambda b, p: D[p][:3, :3] @ at(b) + D[p][:3, 3]
        rel = yaw(hz) @ yaw(chest[0]).T
        Rn = bend(nx, ny) @ worn._exp(worn._log(rel) * .5) @ Rc
        D["Neck"] = rigid(Rn, at("Neck"), go("Neck", "Ribcage"))
        Rh = bend(hx, hy) @ yaw(hz)
        D["Head"] = rigid(Rh, at("Head"), go("Head", "Neck"))
        G = np.eye(4)
        P = D["Ribcage"][:3, :3] @ np.array(pocket) + D["Ribcage"][:3, 3]
        G[:3, 3] = P - butt + (0, by, bz)
        E = Rh @ eye + D["Head"][:3, 3]
        return D, G, E, Rn, Rh

    def cost(X):
        out = []
        for v in X:
            D, G, E, Rn, Rh = pose(v)
            e = E - G[:3, 3]
            c = (e[1] / .15) ** 2 + ((e[2] - height) / .15) ** 2 + (max(0.0, e[0] + 2) / 1.0) ** 2 + (max(0.0, -9 - e[0]) / 2.0) ** 2
            a = np.degrees(np.linalg.norm(worn._log(D["Ribcage"][:3, :3].T @ Rn)))
            b = np.degrees(np.linalg.norm(worn._log(Rn.T @ Rh)))
            lean, tilt, nx, ny, hx, hy, hz, by, bz = v
            c += (lean / 6) ** 2 + (tilt / 8) ** 2 + (a / 26) ** 2 + (b / 26) ** 2 + ((hx - 12) / 7) ** 2 + ((hy - 5) / 6) ** 2 + ((hz - 2) / 7) ** 2 + (by / 1.2) ** 2 + ((bz - 2.0) / 1.2) ** 2
            out.append(c)
        return np.array(out)
    lo, hi = np.array([-12, -14, -45, -45, -5, -15, -25, -3, -1.0]), np.array([22, 14, 45, 45, 35, 30, 25, 3, 5.0])
    v, c = evolve(cost, np.array([3, 0, 10, 10, 12, 5, 2, 0, 2.0]), np.array([4, 4, 9, 9, 5, 5, 5, 1, 1.0]), lo, hi, 110, 22, seed)
    D, G, E, Rn, Rh = pose(v)
    print("  sights: cost %.2f" % c, dict(zip("lean tilt nx ny hx hy hz by bz".split(), v.round(1))), "eye against the weapon", (E - G[:3, 3]).round(1))
    return D, G


def fire(t, V0, chest=(-58, 4, -2), left=36.0):
    """takes aim: left foot ahead, the body turned half away, the weapon level, elbow under the fore-end"""
    D, G = sights(t, V0, ((19, 5, -18), (-17, 5, 62)), (-46, 0, 0), chest)
    return dict(D=D, G=G, loose=((.12, .12, .12), (.3, .3, .3)), clear=-60.0, lift=85.0, stretch=1.3, elbow=dict(R=62.0, L=-4.0), easy=dict(L=(16.0, 0.0, -45.0), R=(38.0, -18.0, -45.0)),
                hands=dict(R=grip("R", t, G, (-2.5, .8, -4, 0), (0, -1, -.45), round_=(20, 65), slant=(58, 6, 44, 95)), L=grip("L", t, G, (left, 2, left - 6, left + 6), (.1, .35, -1), round_=(20, 60))))


MEN = dict(usa=dict(stand=usa, aim=fire), russia=dict(stand=russia), ottoman=dict(stand=ottoman, aim=fire), lakota=dict(stand=lakota), qing=dict(stand=qing))


# ------------------------------------------------------------------ putting it together
def clothes(who, D):
    """points of all he wears on trunk and legs as they stand in the pose"""
    d = pickle.load(open(os.path.join(mh.OUT, "wardrobe", who + ".pkl"), "rb"))
    arms = [i for i, b in enumerate(d["bones"]) if b[1:].startswith(("Arm", "Forearm", "Hand", "Finger"))]
    out = []
    for p in d["pieces"]:
        if p.get("W") is None:
            continue
        W, P = np.asarray(p["W"], float), np.asarray(p["P"], float)
        k = np.nonzero(W[:, arms].sum(1) < .12)[0][::7]
        X, H = np.zeros((len(k), 3)), np.c_[P[k], np.ones(len(k))]
        for i, b in enumerate(d["bones"]):
            if b in D and W[k, i].max(initial=0) > 1e-3:
                X += W[k, i:i + 1] * (H @ D[b].T)[:, :3]
        s = W[k][:, [i for i, b in enumerate(d["bones"]) if b in D]].sum(1)
        X = X[s > .85] / s[s > .85, None]
        out.append(X)
    return np.concatenate(out)


def things():
    return pickle.load(open(os.path.join(mh.OUT, "things.pkl"), "rb"))


def make(who, pose="stand", say=True, tries=4):
    t = things()[who]
    V0 = mh.shape(**persons.load()[HEAD[who]]["shape"])
    f = MEN[who][pose]
    p = f(t, V0) if f.__code__.co_argcount > 1 and f.__code__.co_varnames[1] == "V0" else f(t)
    D = p.get("D") or body(**p["legs"])
    X = [clothes(who, D)]
    for P, share in t["props"]:
        Q = sum(w * (np.c_[P, np.ones(len(P))] @ D[b].T)[:, :3] for b, w in share.items())
        X.append(Q)
    wall = Wall(np.concatenate(X))
    more = p.get("more")
    if "apart" in p:                                            # two hands on one barrel do not lie on each other
        a, b, d = p["apart"]
        more = lambda o, w, a=a, b=b, d=d: (np.maximum(d - np.abs(dot(o[a]["W"] - o[b]["W"], o["Rg"][:, :, 0])), 0) / .4) ** 2
    s = Scene(V0, D, wall, p["hands"], t, p["G"], p["loose"], p.get("ground"), more=more, **{k: p[k] for k in ("lift", "easy", "elbow", "stretch", "clear") if k in p})
    if say:
        print(who, pose)
    s.solve(say, tries)
    return s


def load(who):
    return dict(np.load(os.path.join(mh.POSES, who + ".npz")))


def moves(z, pose):
    """{bone: 4x4 in cm from the rest pose to a pose} for all bones: the common ones, our finger bones, and "Weapon" """
    if pose == "rest":
        return {}
    M = {str(n): z[pose][i] @ np.linalg.inv(z["rest"][i]) for i, n in enumerate(z["names"])}
    M.update({str(n): z[pose + "/fingers"][i] for i, n in enumerate(z["fingers"])})
    if pose + "/thing" in z:
        M["Weapon"] = z[pose + "/thing"] @ np.linalg.inv(z["thing"])
    return M


def write(who, S):
    """S: {pose: Scene}. Poses that are not made anew keep their place in the file"""
    f = os.path.join(mh.POSES, who + ".npz")
    names = list(fit.civ())
    R = np.stack([fit.civ()[b] for b in names])
    sk = pickle.load(open(os.path.join(mh.OUT, "rigs", fit.RIG + ".pkl"), "rb"))["skeletons"][0]
    par = np.array(sk["parent"])
    out = dict(names=np.array(names), parent=par, rest=R)
    if os.path.exists(f):
        z = np.load(f)
        if "fingers" in z and np.allclose(z["rest"], R):
            out.update({k: z[k] for k in z if k.split("/")[0] in list(MEN[who]) + ["thing", "holder"]})
    for pose, s in S.items():
        D = dict(s.D)
        for i, n in enumerate(names):                           # what has no movement of its own goes with its parent
            if n not in D:
                D[n] = D[names[par[i]]] if par[i] >= 0 and n != fit.civ and names[par[i]] in D else np.eye(4)
        out[pose] = np.stack([D[n] @ R[i] for i, n in enumerate(names)])
        out["fingers"] = np.array(sorted(s.fingers))
        out[pose + "/fingers"] = np.stack([s.fingers[n] for n in sorted(s.fingers)])
        if s.G is not None:
            out[pose + "/thing"] = s.G
            if pose == "stand" or "thing" not in out:           # in the rest pose the weapon lies in the hand as it does in the default pose
                h = ("R" if isinstance(s.hands.get("R"), Grip) else "L") + "Hand"
                out["holder"], out["thing"] = np.array(h), np.linalg.inv(D[h]) @ s.G
    np.savez(f, **out)
    return f


if __name__ == "__main__":
    import time
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    only = next((x[7:].split(",") for x in sys.argv if x.startswith("--only=")), None)
    for w in a or MEN:
        t = time.time()
        write(w, {p: make(w, p, tries=2 if "--quick" in sys.argv else 4) for p in MEN[w] if only is None or p in only})
        print("  %.0f s" % (time.time() - t), flush=True)
