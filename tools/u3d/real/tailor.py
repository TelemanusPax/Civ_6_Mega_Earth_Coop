"""The tailor's workshop. A Man stands in the game's rest pose; a Shell is the pattern of a garment round him: taken from the fitting surface of the body, made smooth, given its room, then dropped by cloth.py.
  m = Man(shape, hands)                       m.field: distance to his skin; m.waist, m.hip ...: heights in cm
  s = m.shell("coat", hem=72, flare=.25)      or "vest", "trousers"
  s.form(gap)                                 smooth form at least `gap` cm off the skin
  s.drop(field, gap, long=.., wide=..)        lets it fall
  p = s.piece()                               fine mesh with weights and the pattern's coordinates: x0 (place before the fall), arm, T (0 shoulder 1 elbow 2 wrist), leg, K (0 hip 1 knee 2 ankle)"""
import numpy as np
import cloth, craft, fit, geo, mh, paint, sew, worn
from geo import unit
from fit import BONES, step

B = {b: k for k, b in enumerate(BONES)}
bump = lambda x, c, w: np.exp(-((np.asarray(x) - c) / w) ** 2)
noise = paint.noise


def walk(net):
    """closed rings of a quad mesh"""
    opp = {}
    for a, v, b in net.T[:int((net.Tw == 1).sum())]:
        opp[(a, v)] = b
        opp[(b, v)] = a
    seen, out = set(), []
    for a, b in net.E:
        if (min(a, b), max(a, b)) in seen:
            continue
        L, ok = [a, b], False
        while len(L) < 400:
            c = opp.get((L[-2], L[-1]))
            if c is None:
                break
            if c == L[0]:
                ok = True
                break
            L.append(c)
        if ok:
            seen.update((min(x, y), max(x, y)) for x, y in zip(L, L[1:] + L[:1]))
            out.append(np.array(L))
    return out


class Man:
    def __init__(s, shape, hands=None, pose=None):
        s.shape = shape
        s.V0 = mh.shape(**shape)
        s.V = fit.pose(s.V0, hands)
        P, f, i = mh.part(s.V, "body")
        S = geo.Surface(f, len(P), 1)
        s.skin = (S.up(P), S.quads)
        s.pose = worn.Pose(*pose) if pose else None             # the pose in which the clothes fold: (who, "animation:frame"), see worn.py
        w = np.maximum(S.up(fit.weights(fingers=False)[i]), 0)
        s.field = craft.Dist(*s.skin, h=.4, band=5.0, pad=9.0, W=w / np.maximum(w.sum(1, keepdims=True), 1e-9))
        s.P, s.F, s.i = mh.part(s.V, "helper-tights")
        s.W = fit.weights(fingers=False)[s.i]
        s.net = cloth.Net(s.F, len(s.P))
        n = len(s.P)
        J = {b: M[:3, 3] for b, M in fit.civ().items()}
        s.J = J
        G = lambda *b: sum(s.W[:, B[x]] for x in b)
        s.at = dict(arm=G(*[a + b for a in "LR" for b in ("Arm", "ArmTwist01", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand")]),
                    leg=G(*[a + b for a in "LR" for b in ("Leg", "LegTwist01", "Shin", "Foot", "Toe1")]))
        ax, T, K = np.tile([0, 0, 1.0], (n, 1)), np.full(n, -1.0), np.full(n, -1.0)
        for a, sg in (("L", 1), ("R", -1)):
            on = s.P[:, 1] * sg > 0
            for w, t, (p, q, r) in ((s.at["arm"], T, ("Arm", "Forearm", "Hand")), (s.at["leg"], K, ("Leg", "Shin", "Foot"))):
                p, q, r = J[a + p], J[a + q], J[a + r]
                u, v = unit(q - p), unit(r - q)
                t1, t2 = (s.P - p) @ u / np.linalg.norm(q - p), (s.P - q) @ v / np.linalg.norm(r - q)
                h = step(t1, .8, 1.2)[:, None]
                d = unit(-u * (1 - h) - v * h)
                m = on & (w > .02)
                t[m] = np.where(t2 > 0, 1 + t2, np.minimum(t1, 1))[m]
                ax[m] = ax[m] * (1 - w[m, None]) + d[m] * w[m, None]
        s.at.update(T=T, K=K, ax=unit(ax))
        R = walk(s.net)
        z = lambda r: s.P[r, 2].mean()
        mid = lambda r: s.P[r, 1].min() < 0 < s.P[r, 1].max()
        s.trunk = sorted([r for r in R if len(r) == 36 and mid(r)], key=z, reverse=True)
        s.neck = sorted([r for r in R if len(r) == 26 and mid(r) and z(r) > 100], key=z, reverse=True)
        s.arms = {a: sorted([r for r in R if len(r) == 12 and s.P[r, 1].mean() * g > 0], key=z, reverse=True) for a, g in (("L", 1), ("R", -1))}
        s.legs = {a: sorted([r for r in R if len(r) == 18 and s.P[r, 1].mean() * g > 0], key=z, reverse=True) for a, g in (("L", 1), ("R", -1))}
        g = [np.ptp(s.P[r, 1]) for r in s.trunk]
        k = 4 + int(np.argmin(g[4:]))
        s.waist, s.crotch = z(s.trunk[k]), z(s.legs["L"][0]) + 1
        s.hip = z(s.trunk[-3])

    def ring(s, height):
        """number of the trunk ring next to a height"""
        return int(np.argmin([abs(s.P[r, 2].mean() - height) for r in s.trunk]))

    def flood(s, seed, walls):
        """faces that can be reached from a face without crossing the rings"""
        n = len(s.P)
        k = lambda a, b: np.minimum(a, b).astype(np.int64) * n + np.maximum(a, b)
        shut = np.concatenate([k(r, np.roll(r, -1)) for r in walls]) if walls else np.zeros(0, np.int64)
        e = k(s.F, np.roll(s.F, -1, 1))
        o = np.argsort(e.ravel(), kind="stable")
        v, f = e.ravel()[o], (o // 4)
        same = np.nonzero(v[1:] == v[:-1])[0]
        same = same[~np.isin(v[same], shut)]
        a, b = f[same], f[same + 1]
        on = np.zeros(len(s.F), bool)
        on[seed] = True
        while True:
            m = on.copy()
            m[b[on[a]]] = True
            m[a[on[b]]] = True
            if (m == on).all():
                return on
            on = m

    def face_at(s, p):
        return int(np.argmin(((s.P[s.F].mean(1) - np.asarray(p)) ** 2).sum(1)))

    def shell(s, kind, top=None, low=None, hem=None, flare=.2, slit=None, wrist=0, leg=0, level=3, rows=4.2, sewn=None):
        """coat, vest: from the neck ring `top` (number, 0 = highest) down to the trunk ring at height `low`, continued as a skirt to `hem`. trousers: from the trunk ring at height `top` down; wrist, leg: how many rings are left out at the end. sewn: height down to which the slits are closed"""
        R = s.trunk
        if kind in ("coat", "vest"):
            walls = [s.neck[2 if top is None else top], R[s.ring(low or s.hip)]]
            if kind == "vest":
                walls += [s.arms[a][0] for a in "LR"]
            elif wrist:
                walls += [s.arms[a][-wrist] for a in "LR"]
            on = s.flood(s.face_at((14, 0, s.waist + 8)), walls)
        elif kind == "skirt":                                   # only from the waist down: trunk rings at the heights top and low, then hangs to `hem`
            t, l = s.ring(top), s.ring(low or s.hip)
            on = s.flood(s.face_at((14, 0, (s.P[R[t], 2].mean() + s.P[R[l], 2].mean()) / 2)), [R[t], R[l]])
        elif kind == "boot":                                    # both lower legs with the feet; top: number of the leg ring
            walls = [s.legs[a][max(0, top - 1)] for a in "LR"]
            on = s.flood(s.face_at(s.J["LFoot"] + [2, 0, 4]), walls) | s.flood(s.face_at(s.J["RFoot"] + [2, 0, 4]), walls)
        else:
            walls = [R[s.ring(top or s.waist - 6)]] + ([s.legs[a][-leg] for a in "LR"] if leg else [])
            on = s.flood(s.face_at((s.J["LShin"] + s.J["LLegTwist01"]) / 2 + [8, 0, 0]), walls) | s.flood(s.face_at((s.J["RShin"] + s.J["RLegTwist01"]) / 2 + [8, 0, 0]), walls)
        F = s.F[on]
        P, W = [s.P], [s.W]
        at = {k: [v] for k, v in s.at.items()}
        at["skirt"] = [np.zeros(len(s.P))]
        if hem is not None and kind in ("coat", "vest", "skirt"):
            r = R[s.ring(low or s.hip)]
            p = s.P[r]
            if (p[0, 0] * p[1, 1] - p[0, 1] * p[1, 0]) < 0:     # counter-clockwise seen from above
                r = r[::-1]
            r = np.roll(r, -int(np.argmax(s.P[r, 0] - abs(s.P[r, 1]) * 5)))                   # begins at the front
            p = s.P[r]
            m = max(1, int(round((p[:, 2].mean() - hem) / rows)))
            c = p[:, :2].mean(0)
            d = p[:, :2] - c
            base = len(s.P)
            q_ = len(r) // 4
            cuts = [dict(front=0, left=q_, back=2 * q_, right=3 * q_)[x] for x in ([slit] if isinstance(slit, str) else slit or [])]
            last, twins = r, {}
            for k in range(1, m + 1):
                q = k / m
                X = np.concatenate([c + d * (1 + flare * q), (p[:, 2] * (1 - q) + hem * q)[:, None]], 1)
                now = base + np.arange(len(r))
                base += len(r)
                P.append(X)
                h = np.clip((p[:, 2].mean() - X[:, 2]) / 30, 0, 1)
                g = np.zeros((len(r), len(BONES)))
                y = step(X[:, 1], -9, 9)
                a = .62 * step(h, 0, .9)
                g[:, B["Pelvis"]], g[:, B["LLeg"]], g[:, B["RLeg"]] = 1 - a, a * y, a * (1 - y)
                e = (1 - q) ** 2
                W.append(s.W[r] * e + g * (1 - e))
                for n, v in (("arm", 0), ("leg", 0), ("T", -1), ("K", -1), ("skirt", 1)):
                    at[n].append(np.full(len(r), float(v)))
                at["ax"].append(np.tile([0, 0, 1.0], (len(r), 1)))
                nx = np.roll(now, -1)
                lx = np.roll(last, -1)
                Wn, an = W[-1], {n: at[n][-1] for n in at}
                for cut in cuts:                                # the closing column gets points of its own: the skirt is open there
                    if sewn is not None and X[cut, 2] > sewn:
                        continue
                    P.append(X[cut:cut + 1]), W.append(Wn[cut:cut + 1])
                    for n in at:
                        at[n].append(an[n][cut:cut + 1])
                    j = (cut - 1) % len(r)
                    nx[j] = base
                    if cut in twins:
                        lx[j] = twins[cut]
                    twins[cut] = base
                    base += 1
                F = np.concatenate([F, np.stack([last, now, nx, lx], 1)])
                last = now
        if hem is not None and kind == "trousers":              # straight legs that hang over the shoe: hem = height at the heel, 4 cm more in front
            base = len(s.P)
            for a in "LR":
                r = s.legs[a][-leg]
                p = s.P[r]
                if ((p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)).sum()) < 0:
                    r = r[::-1]
                p = s.P[r]
                c = p[:, :2].mean(0)
                d = p[:, :2] - c
                m = max(1, int(round((p[:, 2].mean() - hem) / 2.6)))
                ft, kn = s.J[a + "Foot"], s.J[a + "Shin"]
                lean = (ft - kn)[:2] / (kn[2] - ft[2])          # the leg's axis, cm sideways per cm down
                last = r
                for k in range(1, m + 1):
                    q = k / m
                    low = hem + 3.5 * step(d[:, 0], -3, 5)
                    X = np.concatenate([c + lean * q * (p[:, 2].mean() - hem) + d * (1 + flare * q), (p[:, 2] * (1 - q) + low * q)[:, None]], 1)
                    now = base + np.arange(len(r))
                    base += len(r)
                    P.append(X)
                    g = np.zeros((len(r), len(BONES)))
                    g[:, B[a + "Shin"]] = 1
                    W.append(s.W[r] * (1 - q) + g * q)
                    for n, v in (("arm", 0), ("leg", 1), ("T", -1), ("K", 2), ("skirt", 0)):
                        at[n].append(np.full(len(r), float(v)))
                    at["ax"].append(at["ax"][0][r])
                    F = np.concatenate([F, np.stack([last, now, np.roll(now, -1), np.roll(last, -1)], 1)])
                    last = now
        P, W = np.concatenate(P), np.concatenate(W)
        at = {k: np.concatenate(v) for k, v in at.items()}
        u, inv = np.unique(F, return_inverse=True)
        return Shell(s, P[u], inv.reshape(F.shape), W[u], {k: v[u] for k, v in at.items()}, level)


class Shell:
    def __init__(s, man, P, F, W, at, level=3):
        s.man, s.P, s.F, s.W, s.at, s.level = man, P, F, W, at, level
        n = geo.normals(P, F)
        c = P[F].mean(1)
        # faces look outwards
        d, g = man.field.both(P)
        if (n * g).sum() < 0:
            s.F = F[:, ::-1]
        s.S = geo.Surface(s.F, len(P), level)
        s.fine = {k: s.S.up(v) for k, v in at.items()}
        s.fine["ax"] = unit(s.fine["ax"])
        s.X = s.S.up(P)
        s.Q = s.S.quads
        s.net = None

    def form(s, gap=.6, rounds=30, field=None, soft=.5, still=None, hug=None):
        """smooth like a stiff fabric that bridges hollows; gap: number or fn(shell.fine, places)"""
        field = field or s.man.field
        net = cloth.Net(s.F, len(s.P))
        E = net.E
        n = len(s.P)
        deg = np.bincount(E.ravel(), minlength=n)[:, None]
        P = s.P.copy()
        g = gap(s.at, P) if callable(gap) else np.full(n, float(gap))
        rim = net.edge if still is None else net.edge | still
        soft = np.broadcast_to(soft(s.at, P) if callable(soft) else soft, (n,))[:, None]
        for k in range(rounds):
            m = np.stack([np.bincount(E.ravel(), P[E[:, ::-1]].reshape(-1, 3)[:, i], n) for i in range(3)], 1) / deg
            Q = P + soft * (m - P)
            Q[rim] = P[rim]
            d, a = field.both(Q)
            P = Q + a * np.maximum(0, g - d)[:, None]
            if hug is not None:                                 # pressed to the body there
                P = P - a * (np.maximum(0, d - g) * hug(P) * ~rim)[:, None]
        s.P = P
        s.X = s.S.up(P)
        d, a = field.both(s.X)
        g = gap(s.fine, s.X) if callable(gap) else gap
        s.X = s.X + a * np.maximum(0, g - d)[:, None]
        if hug is not None:
            d, a = field.both(s.X)
            s.X = s.X - a * (np.maximum(0, d - g) * hug(s.X))[:, None]
        s.x0 = s.X.copy()
        return s

    def drop(s, field=None, gap=.5, long=0.0, wide=0.0, bend=250.0, weight=420, g=.12, mu=.7, fixed=None, most=1e3, pull=0.0, goal=None, hold=0.0, steps=1300, ramp=700, shrink=None, say=True, seed=1, start=None, self_=None, **k):
        """long, wide: surplus of cloth along and across, per point (0.1 = ten percent)"""
        if s.net is None:
            s.net = cloth.Net(s.Q, len(s.X))
        c = cloth.Cloth(s.X, s.Q, s.net).wool(weight=weight, bend=bend)
        c.full(s.fine["ax"], 1 + np.asarray(long), 1 + np.asarray(wide))
        if shrink is not None:
            c.scale(shrink)
        field = field or s.man.field
        a = dict(gap=gap, most=most, pull=pull, goal=goal, hold=hold, fixed=fixed, steps=steps, ramp=ramp, mu=mu, grav=(0, 0, -981 * g) if np.isscalar(g) else np.asarray(g, float) * 981 if np.ndim(g) == 2 else np.outer(np.asarray(g, float) * -981, (0, 0, 1.0)), seed=seed, start=start, self_=self_, **k)
        import hashlib
        h = hashlib.md5()
        for x in [s.X, s.Q, c.fe, c.fd, field.D, field.org, field.h, weight, bend, c.stretch, c.shear] + [a[i] for i in sorted(a)]:
            h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
        h.update(open(craft.SRC, "rb").read())
        s.Y = mh.keep("fall_" + h.hexdigest()[:16], lambda: c.fall(field, say=say, **a).astype(np.float32)).astype(float)
        s.Y = uncrushed(s.X, s.Y, s.Q, fixed)
        s.sim = c, a
        return s

    def wear(s, field, weights, on=True, **o):
        """the man moves into his usual pose and the cloth folds; weights: fn(piece) that gives a piece its final weights; on=False: it stays as it fell (tight stockings, stiff aprons)"""
        s.fine["fz"] = s.Y[:, 2].copy()                          # how high every point hangs after the fall: follow() goes by this, so that layers that lie on each other get the same weights
        if s.man.pose is None:
            return s
        p = s.piece(up=0)
        if weights is not None:
            weights(p)
        s.Wn = p.W
        if on:
            worn.wear(s, p.W, s.man.pose, field, **o)
        return s

    def straighten(s, m, field, extra=.003, gap=None, near=None, steps=800, rounds=2600, sharp=.45, seed=3):
        """after wear(): draws the coat down under its belt as a soldier does. Arms that come down leave slack in the cloth, and because the belt holds it fast the slack would roll up above the belt.
        m: 0..1 per point, where it is drawn straight (from the belt to the chest); every thread that runs down there is laid straight between its ends, stays outside the body, is cut to that length (plus `extra`), and then the cloth settles once more. near: 0..1 per point, how much the place may change at all (sleeves and skirt keep the folds they have)"""
        import copy, hashlib
        pose, (c, a) = s.man.pose, s.sim
        if pose is None:
            return s
        F, n, E = pose.field(field, 1.0), len(s.Z), s.net.E
        gap = np.broadcast_to(np.asarray(a["gap"] if gap is None else gap, float), (n,))
        d, ax = unit(s.X[E[:, 1]] - s.X[E[:, 0]]), s.fine["ax"]
        w = np.abs((d * unit(ax[E[:, 0]] + ax[E[:, 1]])).sum(1)) ** 8 + .01      # edges along the threads
        zone = m > .001
        D = np.concatenate([E, E[:, ::-1]])
        ww = np.concatenate([w, w])
        k = zone[D[:, 0]]
        D, ww = D[k], ww[k]
        at = np.full(n, -1)
        i = np.nonzero(zone)[0]
        at[i] = np.arange(len(i))
        r, q = at[D[:, 0]], (.95 * m[i])[:, None]
        sw = np.bincount(r, ww, len(i))[:, None]
        T = s.Z.copy()
        for j in range(rounds):
            v = T[D[:, 1]]
            T[i] += (np.stack([np.bincount(r, ww * v[:, b], len(i)) for b in range(3)], 1) / sw - T[i]) * q
            if j % 40 == 39:
                e, g = F.both(T[i])
                T[i] += g * np.maximum(gap[i] - e, 0)[:, None]
        l = np.linalg.norm(T[E[:, 1]] - T[E[:, 0]], axis=1) * (1 + extra) / (c.L * c.fe)
        num, den = np.bincount(E.ravel(), np.repeat(l * w, 2), n), np.bincount(E.ravel(), np.repeat(w, 2), n)
        ra = 1 + m * (np.clip(num / den, .6, 1.02) - 1)          # how much shorter the threads have to be
        c = copy.copy(c)
        c.fe, c.fd, c.bend = c.fe.copy(), c.fd.copy(), np.asarray(c.bend, float) * .3
        c.full(ax, ra, 1.0)
        o = {k: v for k, v in a.items() if k not in ("gap", "steps", "ramp", "seed", "say", "goal", "hold", "start", "noise", "damp", "grav", "dt")}
        o.update(grav=(0, 0, -981.0 * .3), dt=1 / 1300, damp=.005)
        h = hashlib.md5()
        for x in [T, c.fe, c.fd, c.weight, c.bend, gap, pose.key, steps, F.D, F.org] + [o[b] for b in sorted(o)]:
            h.update(np.ascontiguousarray(x).tobytes() if isinstance(x, np.ndarray) else repr(x).encode())
        Z = mh.keep("taut_" + h.hexdigest()[:16], lambda: c.fall(F, start=T, gap=worn.room(F, T, np.array(gap)), steps=steps, ramp=1, noise=.003, seed=seed, say=True, **o).astype(np.float32)).astype(float)
        if sharp:
            Z = worn.crisp(Z, s.Q, sharp, hold=a.get("fixed"))
        s.Z = Z if near is None else s.Z + (Z - s.Z) * np.asarray(near, float)[:, None]
        s.Y = pose.back(s.Z, s.Wn)
        print("  drawn down: threads shortened to %.3f (middle), %.3f (tenth part)" % tuple(np.percentile(ra[m > .9], [50, 10])))
        return s

    def apart(s, *tubes, **o):
        """after wear(): where the folds of a bent elbow or knee have slipped through each other they are ironed until they lie side by side (see tangle.py). tubes: points of one sleeve or one leg each"""
        import hashlib, tangle
        if s.man.pose is None:
            return s
        for z in tubes:
            h = hashlib.md5(s.Z.astype(np.float32).tobytes() + z.tobytes() + s.Q.tobytes() + repr(sorted(o.items())).encode() + open(tangle.__file__, "rb").read())
            s.Z = mh.keep("apart_" + h.hexdigest()[:16], lambda: tangle.freed(s.Z, s.Q, z, **o).astype(np.float32)).astype(float)
        s.Y = s.man.pose.back(s.Z, s.Wn)
        return s

    def ended(s, field, wrist=1.72, rest=.22, long=.34, elbow=1.0):
        """after wear(): the two places where a sleeve looks like cardboard. The end of the sleeve hangs: it lies on the wrist above and stands off below (the pattern holds it round the wrist like a funnel).
        And the end of a bent elbow is as round as cloth over a joint: its corners are evened over 2-3 cm and the lost fullness is given back. rest: distance to the wrist on top; long: how far up the sleeve the hanging reaches (1 = a forearm); elbow: 0..1 how much is rounded"""
        pose = s.man.pose
        if pose is None or "T" not in s.fine:
            return s
        F, T, M = pose.field(field, 1.0), s.fine["T"], pose.T(1.0)
        at = lambda b: (M[BONES.index(b)] @ np.r_[s.man.J[b], 1.0])[:3]
        E = np.concatenate([s.Q[:, [i, (i + 1) % 4]] for i in range(4)])
        E = np.unique(np.sort(E, 1), axis=0)
        for sd, sg in (("L", 1), ("R", -1)):
            on = (s.fine["arm"] > .5) & (s.X[:, 1] * sg > 0)
            sh, el, ha = at(sd + "Arm"), at(sd + "Forearm"), at(sd + "Hand")
            u, v = unit(el - sh), unit(ha - el)
            bent = np.degrees(np.arccos(np.clip(u @ v, -1, 1)))
            if elbow and bent > 30:
                o, r = unit(u - v), s.Z - el
                l = np.linalg.norm(r, axis=1)
                w = elbow * step(bent, 30, 60) * on * step(l, 10.5, 5.5) * step(r @ o / np.maximum(l, 1e-6), -.05, .5)
                i = np.nonzero(w > .003)[0]
                ix = np.full(len(s.Z), -1)
                near = np.unique(E[(w[E] > .003).any(1)])
                ix[near] = np.arange(len(near))
                e = E[(w[E] > .003).any(1)]
                e = ix[np.concatenate([e, e[:, ::-1]])]
                Z, q = s.Z[near].copy(), .5 * w[near][:, None]
                deg = np.maximum(np.bincount(e[:, 0], minlength=len(near)), 1)[:, None]
                for _ in range(90):
                    Z += (np.stack([np.bincount(e[:, 0], Z[e[:, 1], k], len(near)) for k in range(3)], 1) / deg - Z) * q
                N = geo.normals(s.Z, s.Q)[near]
                lost = ((s.Z[near] - Z) * N).sum(1)
                lost = float((lost * w[near]).sum() / max(w[near].sum(), 1e-9))
                Z += N * (max(lost, 0) * w[near])[:, None]
                d, g = F.both(Z)
                s.Z[near] = Z + g * (np.maximum(.30 - d, 0) * (w[near] > .003))[:, None]
            # the sleeve's end
            down = np.array([0, 0, -1.0]) - v * -v[2]
            c = s.Z[on & (T > wrist - .1)].mean(0)
            k = np.nonzero(on & (T > wrist - .1))[0]
            top = k[(s.Z[k] - c) @ down < -.55 * np.linalg.norm((s.Z[k] - c) @ np.stack([down, np.cross(v, down)], 1), axis=1) * np.linalg.norm(down)]
            if len(top) > 5 and np.linalg.norm(down) > .3:
                f = float(np.percentile(F.both(s.Z[top])[0], 25)) - rest
                if f > 0:
                    w = on * step(T, wrist - long, wrist)
                    Z = s.Z + down * (f * w)[:, None]
                    k = np.nonzero(w > 0)[0]
                    d, g = F.both(Z[k])
                    Z[k] += g * np.maximum(np.minimum(rest, F.both(s.Z[k])[0]) - d, 0)[:, None]
                    s.Z = Z
            s.Z = s.ironed(s.Z, on * step(T, wrist - .32, wrist - .20), 40)               # stiff cloth has no small dents (the net of the distances leaves them)
        s.Y = pose.back(s.Z, s.Wn)
        return s

    def ironed(s, Z, w, rounds=40):
        """evens out dents that are smaller than a finger where w (0..1 per point) says so; an open edge is evened along itself and keeps its length"""
        u, c = np.unique(np.sort(np.concatenate([s.Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0, return_counts=True)
        rim = np.zeros(len(Z), bool)
        rim[np.unique(u[c == 1])] = True
        e = u[(w[u] > .003).any(1)]
        e = e[(rim[e[:, 0]] == rim[e[:, 1]]) | (c[(w[u] > .003).any(1)] > 1)]
        near = np.unique(e)
        ix = np.full(len(Z), -1)
        ix[near] = np.arange(len(near))
        d = np.concatenate([e, e[:, ::-1]])
        d = ix[d[~rim[d[:, 0]] | rim[d[:, 1]]]]                 # an edge point listens to edge points only
        n = np.maximum(np.bincount(d[:, 0], minlength=len(near)), 1)[:, None]
        X, q = Z[near].copy(), .5 * w[near][:, None]
        mean = lambda V: np.stack([np.bincount(d[:, 0], V[d[:, 1], k], len(near)) for k in range(3)], 1) / n
        for _ in range(rounds):                                 # there and back again (Taubin), so that the sleeve does not become narrower
            X += (mean(X) - X) * q
            X -= (mean(X) - X) * q * 1.04
        Z = Z.copy()
        Z[near] = X
        return Z

    def hems(s, field=None, back=2.6, front=7.8, waves=3, reach=12.0, low=40.0, gap=.42):
        """after wear(): the hems of trouser legs. A hem is turned up and sewn: it runs round the leg in one soft line, `front` cm over the ground on the instep and `back` cm at the heel, and what lies right above it follows. The simulation leaves it in points and notches.
        field: what the legs stand in (the shoes); waves: how many times the hem may go in and out round the leg; reach: cm over which the folds of the leg come back"""
        pose = s.man.pose
        if pose is None:
            return s
        x, Q = s.X, s.Q
        F = pose.field(field, 1.0) if field is not None else None
        u, c = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0, return_counts=True)
        rim = np.unique(u[c == 1])
        basis = lambda t, q: (np.stack([np.ones(len(t))] + [f(k * t) for k in range(1, waves + 1) for f in (np.cos, np.sin)], 1)[:, :, None] * np.stack([1 + 0 * q, q, q * q, q ** 3], 1)[:, None]).reshape(len(t), -1)
        n, m = 96, 14
        A, H = np.meshgrid(np.linspace(-np.pi, np.pi, n, endpoint=False), np.linspace(0, 1, m), indexing="ij")
        for sg in (1, -1):
            r = rim[(x[rim, 2] < low) & (x[rim, 1] * sg > 0)]
            o = x[r, :2].mean(0)
            t = np.arctan2(x[r, 1] - o[1], x[r, 0] - o[0])
            r, t = r[np.argsort(t)], np.sort(t)
            k = np.nonzero((x[:, 2] < low) & (x[:, 1] * sg > 0))[0]
            a = np.arctan2(x[k, 1] - o[1], x[k, 0] - o[0])
            q = (x[k, 2] - np.interp(a, t, x[r, 2], period=2 * np.pi)) / reach
            k, a, q = k[q < 1], a[q < 1], q[q < 1].clip(0)
            C = np.linalg.lstsq(basis(a, q), s.Z[k], rcond=None)[0]
            S = (basis(A.ravel(), H.ravel()) @ C).reshape(n, m, 3)                        # the same cloth with its large folds only, on a regular net
            S[..., 2] += (back + (front - back) * step(np.cos(A), -.75, .85) - S[:, :1, 2]) * step(H, 1, 0)
            mid = S[..., :2].mean(0, keepdims=True)
            v = S[..., :2] - mid
            R = np.linalg.norm(v, axis=2)
            v /= R[..., None]
            R = np.minimum(R, R[:, -1:] + .3 - 1.2 * step(-np.cos(A), .1, .9) * (1 - H))        # no wider than the leg above it, behind a little narrower, except where the shoe holds it off
            for i in range(14 if F is not None else 0):
                S[..., :2] = mid + v * R[..., None]
                R = R + np.maximum(gap - F.d(S.reshape(-1, 3)).reshape(n, m), 0)
                for _ in range(3 if i < 11 else 1):
                    R = .5 * R + .25 * (np.roll(R, 1, 0) + np.roll(R, -1, 0))
                    R[:, 1:-1] = .5 * R[:, 1:-1] + .25 * (R[:, 2:] + R[:, :-2])
            S[..., :2] = mid + v * R[..., None]
            i, j = (a + np.pi) / (2 * np.pi) * n, q * (m - 1.0001)
            i0, j0 = np.floor(i).astype(int), np.floor(j).astype(int)
            fi, fj = (i - i0)[:, None], (j - j0)[:, None]
            G = (S[i0 % n, j0] * (1 - fi) + S[(i0 + 1) % n, j0] * fi) * (1 - fj) + (S[i0 % n, j0 + 1] * (1 - fi) + S[(i0 + 1) % n, j0 + 1] * fi) * fj
            w = step(q, .30, 1.0)[:, None]
            s.Z[k] = G * (1 - w) + s.Z[k] * w
        s.Y = pose.back(s.Z, s.Wn)
        return s

    def twins(s):
        """the points that face each other across the slits in front and behind: (his left edge, his right edge)"""
        x, Q = s.x0, s.Q
        u, c = np.unique(np.sort(np.concatenate([Q[:, [i, (i + 1) % 4]] for i in range(4)]), 1), axis=0, return_counts=True)
        e = np.unique(u[c == 1])
        e = e[np.abs(x[e, 1]) < .06]
        k = np.bincount(Q.ravel(), np.repeat(x[Q][..., 1].mean(1), 4), len(x))
        l, r = e[k[e] > 0], e[k[e] < 0]
        if not len(l) or not len(r):
            return None
        d = np.linalg.norm(x[l][:, None] - x[r][None], axis=2)
        j = d.argmin(1)
        ok = d.min(1) < .15
        return l[ok], r[j[ok]]

    def calm(s, held, wide=5.0, rounds=900):
        """Cloth that is held fast (marked points) and cloth that could fall meet in a step. Round the held place, `wide` cm far, the way every point has gone since form() is made to change evenly: the smooth form stays smooth"""
        n, Q = len(s.Y), s.Q
        E = np.concatenate([Q[:, [0, 1]], Q[:, [1, 2]], Q[:, [2, 3]], Q[:, [3, 0]]])
        u, c = np.unique(np.sort(E, 1), axis=0, return_counts=True)
        E = np.concatenate([u, u[:, ::-1]])
        l = float(np.median(np.linalg.norm(s.X[u[:, 0]] - s.X[u[:, 1]], axis=1)))
        near = np.asarray(held, bool).copy()
        for _ in range(int(wide / l)):
            k = near[E[:, 1]]
            near[E[k, 0]] = True
        near[np.unique(u[c == 1])] = False                       # the open edge stays where it is
        i = np.nonzero(near)[0]
        E = E[near[E[:, 0]]]
        at = np.full(n, -1)
        at[i] = np.arange(len(i))
        r = at[E[:, 0]]
        m = np.bincount(r, minlength=len(i))[:, None]
        D = s.Y - s.X
        mean = lambda: np.stack([np.bincount(r, D[E[:, 1], j], len(i)) for j in range(3)], 1) / m
        for _ in range(rounds):
            D[i] += 1.0 * (mean() - D[i]) * .95
        s.Y = s.X + D
        return s

    def piece(s, mat=None, up=1, name=""):
        X, Q, at, W = s.Y, s.Q, dict(s.fine, x0=s.x0), s.S.up(s.W)
        if up:
            S = geo.Surface(Q, len(X), up)
            X, W, at, Q = S.up(X), S.up(W), {k: S.up(v) for k, v in at.items()}, S.quads
        W = np.maximum(W, 0)
        return sew.Piece(X, Q, None, geo.normals(X, Q), at, W / np.maximum(W.sum(1, keepdims=True), 1e-9), mat, name=name)


def uncrushed(X, Y, Q, fixed=None, low=.30, high=.60, wide=10, rounds=500):
    """In the armpits and between the legs the cloth is squeezed to a fraction of its length and lies crumpled; it would come out in shreds as soon as the arm is raised.
    Such places (edges shorter than low .. high of their length X before the fall) and `wide` meshes around them are ironed to an even patch"""
    n = len(Y)
    bad = np.zeros(n)
    fam = [np.concatenate([Q[:, [i, i + 1]], Q[:, [(i + 3) % 4, i + 2]]]) for i in (0, 1)]          # the edges along and across
    for E in fam:
        l0, l1 = (np.linalg.norm(Z[E[:, 0]] - Z[E[:, 1]], axis=1) for Z in (X, Y))
        c = [np.bincount(E.ravel(), np.repeat(l, 2), n) for l in (l0, l1)]
        some = np.bincount(E.ravel(), minlength=n).astype(float)                                       # an open edge has half as many, a corner a quarter: they are not crumpled
        some = np.minimum(some / max(np.median(some), 1), 1)
        bad = np.maximum(bad, 1 - step(c[1] / np.maximum(c[0], .8 * np.median(c[0]) * some), low, high))       # where sleeve and trunk meet the pattern itself is crumpled
    E = np.concatenate(fam)
    deg = np.maximum(np.bincount(E.ravel(), minlength=n), 1)
    core = bad
    for i in range(wide):
        m = np.zeros(n)
        np.maximum.at(m, E.ravel(), core[E[:, ::-1]].ravel())
        core = np.maximum(core, m)
        bad = np.maximum(bad, core * (1 - (i + 1) / (wide + 1)))
    if fixed is not None:
        bad = bad * ~np.asarray(fixed, bool)
    if not (bad > .02).any():
        return Y
    e = E[(bad[E] > .02).any(1)]                                # only the edges that matter
    k = np.nonzero(bad > .02)[0]
    ix = np.full(n, -1)
    v = np.unique(e)
    ix[v] = np.arange(len(v))
    e, Z = ix[e], Y[v].copy()
    q, dg = (.9 * bad[v])[:, None], np.maximum(np.bincount(e.ravel(), minlength=len(v)), 1)
    for _ in range(rounds):
        Z += (np.stack([np.bincount(e.ravel(), Z[e[:, ::-1], i].ravel(), len(v)) for i in range(3)], 1) / dg[:, None] - Z) * q
    Y = Y.copy()
    Y[k] = Z[ix[k]]
    return Y


def polygon(p, V, closed=True):
    """signed distance of points p (n,2) to a polygon (negative inside); open lines: distance only"""
    p, V = np.asarray(p, float), np.asarray(V, float)
    a, b = V, np.roll(V, -1, 0)
    if not closed:
        a, b = V[:-1], V[1:]
    best, inside = np.full(len(p), 1e18), np.zeros(len(p), bool)
    for u, v in zip(a, b):
        d = v - u
        t = np.clip(((p - u) @ d) / max(d @ d, 1e-12), 0, 1)
        best = np.minimum(best, ((p - u - t[:, None] * d) ** 2).sum(1))
        if closed and u[1] != v[1]:
            c = (p[:, 1] < v[1]) != (p[:, 1] < u[1])
            inside ^= c & (p[:, 0] < (u[0] - v[0]) * (p[:, 1] - v[1]) / (u[1] - v[1]) + v[0])
    r = np.sqrt(best)
    return np.where(inside, -r, r) if closed else r


def curve(V, n=12, closed=False):
    """smooth line through points (Catmull-Rom)"""
    V = np.asarray(V, float)
    A = np.concatenate([V[-1:], V, V[:2]]) if closed else np.concatenate([2 * V[:1] - V[1:2], V, 2 * V[-1:] - V[-2:-1]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3) for a, b, c, d in zip(A[:-3], A[1:-2], A[2:-1], A[3:])]
    out = np.concatenate(out)
    return out if closed else np.concatenate([out, V[-1:]])


# ------------------------------------------------------------------ parts that many uniforms share
def front(x0, arm=None, lim=.5):
    """points of the front half (for outlines drawn on the front view)"""
    return np.ones(len(x0), bool) if arm is None else arm < lim


def padded(man, shell, inner=.5, part=None, fade=None, gone=None):
    """a second dummy: the smooth form itself, so that the cloth cannot sink into the hollows of the chest and the back (lining and padding of a coat). fade: heights between which it thins out to nothing, so that its lower edge is no step; gone: 0..1 per point does the same down the sleeve, or its edge shows as a ragged ledge across the shoulder when the arm goes forward"""
    N = geo.normals(shell.X, shell.Q)
    w = np.maximum(shell.S.up(shell.W), 0)
    p = sew.Piece(shell.X - N * inner, shell.Q, None, N, None if gone is None else dict(gone=gone), w / np.maximum(w.sum(1, keepdims=True), 1e-9))
    if part is not None:
        p = p.keep(part[shell.Q].all(1))
    return man.field.join(p.P, p.F4, fade=fade if gone is None else (*fade, p.A["gone"]), W=p.W)


def follow(p, man, top=101.0, full=82.0, half=8.0, knee=0.0, most=1.0, open_=None):
    """skirts of coats and robes go with the thighs: from the hip (top) down to `full` the pelvis hands over to the legs, between them they share over 2 x half cm. knee: how much the shins take over below the knee.
    open_: height where the slits in front and behind begin; below it each half goes with its own leg alone, so that the slit opens in a stride and the thigh does not come through beside it"""
    x = p.A["x0"]
    z, y = np.asarray(p.A.get("fz", x[:, 2])).reshape(-1), x[:, 1]
    on = p.A["arm"] < .3
    # above the hip only the pelvis and the trunk count, not the thighs
    legs = [B[s + n] for s in "LR" for n in ("Leg", "LegTwist01", "Shin")]
    w = p.W[:, legs].sum(1) * on
    p.W[np.ix_(on, legs)] = 0
    p.W[:, B["Pelvis"]] += w
    keep = np.where(on, step(z, top - 1, top + 9), 1.0)         # where the legs begin, the ribs have already handed over to the spine (the game allows four bones per point)
    p.W[:, B["Spine1"]] += p.W[:, B["Ribcage"]] * (1 - keep)
    p.W[:, B["Ribcage"]] *= keep
    a = most * step(z, top, full) * on
    if open_ is not None:                                       # the points on the edges of a slit all have y = 0: the faces beside them tell the side
        y = np.where(np.abs(y) < .05, 0, y)
        for _ in range(12):                                     # a rolled edge has several rows of them
            q = y == 0
            if not q.any():
                break
            c, k = np.zeros(len(x)), np.zeros(len(x))
            for F in (p.F4, p.F3):
                F = F[q[F].any(1)] if len(F) else F
                if len(F):
                    c += np.bincount(F.ravel(), np.repeat(y[F].mean(1), F.shape[1]), len(x))
                    k += np.bincount(F.ravel(), minlength=len(x))
            y = np.where(q, .1 * np.sign(np.round(c / np.maximum(k, 1), 7)), y)
    l = step(y / half, -1, 1)
    if open_ is not None:
        t = step(z, open_, open_ - 14)
        l = l * (1 - t) + (y > 0) * t
    b = knee * step(z, man.J["LShin"][2] + 9, man.J["LShin"][2] - 11)
    G = np.zeros_like(p.W)
    for s, k in (("L", l), ("R", 1 - l)):
        G[:, B[s + "Leg"]], G[:, B[s + "Shin"]] = k * (1 - b), k * b
    p.W = p.W * (1 - a)[:, None] + G * a[:, None]
    p.W /= np.maximum(p.W.sum(1, keepdims=True), 1e-9)
    return p


def yoke(p, keep=.25, rounds=60, low=136.0, wide=17.0):
    """round the neck a coat goes with the shoulders' yoke, not with the neck; its weights change slowly there, so that nothing tears when an arm goes up"""
    x = p.A["x0"]
    k = step(x[:, 2], low, low + 7) * step(np.abs(x[:, 1]), wide, wide - 5) * (p.A["arm"] < .6)
    n = p.W[:, [B["Neck"], B["Head"]]].sum(1) * k * (1 - keep)
    for b in ("Neck", "Head"):
        p.W[:, B[b]] *= 1 - k * (1 - keep)
    p.W[:, B["Ribcage"]] += n
    E = np.concatenate([np.stack([F, np.roll(F, -1, 1)], -1).reshape(-1, 2) for F in (p.F4, p.F3) if len(F)])
    m = k > 0
    ix = np.cumsum(m) - 1
    e = E[m[E].all(1)]
    e, c = ix[e], int(m.sum())
    deg = np.maximum(np.bincount(e.ravel(), minlength=c), 1)[:, None]
    W, q = p.W[m].astype(float), k[m][:, None]
    use = np.nonzero(W.max(0) > 0)[0]
    U = W[:, use]
    for _ in range(rounds):
        S = np.stack([np.bincount(e.ravel(), U[e[:, ::-1]].reshape(-1, len(use))[:, i], c) for i in range(len(use))], 1) / deg
        U = U + (S - U) * q * .9
    W[:, use] = U
    p.W[m] = W / np.maximum(W.sum(1, keepdims=True), 1e-9)
    return p


def dump(name, man, pieces, look, extra=None):
    """writes a figure for dress.py"""
    import os, pickle
    f = os.path.join(mh.OUT, "wardrobe", name + ".pkl")
    os.makedirs(os.path.dirname(f), exist_ok=True)
    L = []
    for p in pieces:
        if p is None or not len(p.P):
            continue
        L.append(dict(name=p.name, P=p.P.astype(np.float32), F4=p.F4.astype(np.int32), F3=p.F3.astype(np.int32), N=p.N.astype(np.float32), A={k: np.asarray(v, np.float32) for k, v in p.A.items() if k in KEEP or k.startswith(("d_", "st"))},
                      W=None if p.W is None else p.W.astype(np.float32), mat=p.mat, slot=p.slot if hasattr(p, "slot") else None))
    with open(f, "wb") as h:
        pickle.dump(dict(pieces=L, person=dict(shape=man.shape, look=look), shift=[float(x) for x in fit.head_move(man.V0)], bones=BONES, **(extra or {})), h, protocol=4)
    return f


KEEP = ("x0", "uvw", "sl", "arm", "bead", "along", "over", "lp", "rim", "z1", "z2", "z3", "z4", "rest")
