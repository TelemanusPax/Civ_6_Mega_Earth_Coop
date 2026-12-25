"""Reads the Granny (.gr2 version 7) animation files that Civilization VI wraps in "CIVBIG" blobs."""
import struct
import numpy as np
SIZE = {1: None, 2: 8, 3: 12, 4: 12, 5: 16, 7: 20, 8: 8, 9: 68, 10: 4, 11: 1, 12: 1, 13: 1, 14: 1, 15: 2, 16: 2, 17: 2, 18: 2,
        19: 4, 20: 4, 21: 2, 22: 8}
PRIM = {10: "f", 11: "b", 12: "B", 13: "b", 14: "B", 15: "h", 16: "H", 17: "h", 18: "H", 19: "i", 20: "I", 21: "e"}


class GR2:
    def __init__(self, data):
        if data[:6] == b"CIVBIG":
            data = data[struct.unpack_from("<H", data, 12)[0]:]
        self.f = data
        assert data[:4] == b"\xe5\x9b\x49\x5e", data[:16].hex()
        ver, size, crc, secoff, nsec, ts, to, rs, ro = struct.unpack_from("<9I", data, 32)
        self.base, self.reloc = [], {}
        heads = [struct.unpack_from("<11I", data, 32 + secoff + 44 * i) for i in range(nsec)]
        for h in heads:
            assert h[0] == 0, "compressed section"
            self.base.append(h[1])
        for h in heads:
            for i in range(h[8]):
                o, s, t = struct.unpack_from("<III", data, h[7] + 12 * i)
                self.reloc[h[1] + o] = self.base[s] + t
        self.types = {}
        self.root = self.struct(self.base[ts] + to, self.base[rs] + ro)

    def ptr(self, a):
        return self.reloc.get(a)

    def string(self, a):
        p = self.ptr(a)
        if p is None:
            return None
        return self.f[p:self.f.index(b"\0", p)].decode("latin1")

    def members(self, t):
        if t not in self.types:
            out, a = [], t
            while True:
                k, = struct.unpack_from("<I", self.f, a)
                if k == 0 or k > 22:
                    break
                n, = struct.unpack_from("<I", self.f, a + 20)
                name = self.string(a + 4)
                out.append((k, name[3:] if name.startswith("Fxs") else name, self.ptr(a + 12), n))
                a += 44
            self.types[t] = out
        return self.types[t]

    def size(self, t):
        return sum((SIZE[k] if k != 1 else self.size(d)) * (n or 1) for k, name, d, n in self.members(t))

    def struct(self, t, a):
        out = {}
        for k, name, d, n in self.members(t):
            s = SIZE[k] if k != 1 else self.size(d)
            if n:
                if k in PRIM:
                    out[name] = np.frombuffer(self.f, "<" + PRIM[k], n, a)
                else:
                    out[name] = [self.one(k, d, a + i * s) for i in range(n)]
                a += s * n
            else:
                out[name] = self.one(k, d, a)
                a += s
        return out

    def one(self, k, d, a):
        f = self.f
        if k in PRIM:
            return struct.unpack_from("<" + PRIM[k], f, a)[0]
        if k == 1:
            return self.struct(d, a)
        if k == 2:
            p = self.ptr(a)
            return None if p is None else self.struct(d, p)
        if k in (3, 4):
            n, = struct.unpack_from("<I", f, a)
            p = self.ptr(a + 4)
            if not n or p is None:
                return []
            m = self.members(d)
            if k == 4:
                return [self.struct(d, self.ptr(p + 8 * i)) for i in range(n)]
            if len(m) == 1 and m[0][0] in PRIM and not m[0][3]:
                return np.frombuffer(f, "<" + PRIM[m[0][0]], n, p)
            s = self.size(d)
            return [self.struct(d, p + i * s) for i in range(n)]
        if k == 5:
            t, p = self.ptr(a), self.ptr(a + 8)
            return None if t is None or p is None else self.struct(t, p)
        if k == 7:
            t = self.ptr(a)
            n, = struct.unpack_from("<I", f, a + 8)
            p = self.ptr(a + 12)
            if not n or t is None or p is None:
                return []
            s = self.size(t)
            return [self.struct(t, p + i * s) for i in range(n)]
        if k == 8:
            return self.string(a)
        if k == 9:
            v = struct.unpack_from("<I16f", f, a)
            return {"flags": v[0], "pos": v[1:4], "rot": v[4:8], "scale": v[8:17]}
        return None


def scale_offsets(entries):
    table = (1.4142135, 0.70710677, 0.35355338, 0.35355338, 0.35355338, 0.17677669, 0.17677669, 0.17677669,
             -1.4142135, -0.70710677, -0.35355338, -0.35355338, -0.35355338, -0.17677669, -0.17677669, -0.17677669)
    offs = (-0.70710677, -0.35355338, -0.53033006, -0.17677669, 0.17677669, -0.17677669, -0.088388346, 0.0,
            0.70710677, 0.35355338, 0.53033006, 0.17677669, -0.17677669, 0.17677669, 0.088388346, -0.0)
    return [(table[(entries >> (4 * i)) & 15], offs[(entries >> (4 * i)) & 15]) for i in range(4)]


def trunc_scale(u16):
    """OneOverKnotScaleTrunc keeps the top 16 bits of a float."""
    return struct.unpack("<f", struct.pack("<I", u16 << 16))[0]


def curve(c, dim):
    """-> (degree, knots, controls[n][dim]) ; knots None = constant, controls None = identity"""
    cd = c["CurveData"] if "CurveData" in c else c
    if cd is None:
        return 0, None, None
    head = next(v for k, v in cd.items() if k.startswith("CurveDataHeader"))
    fmt, deg = head["Format"], head["Degree"]
    if fmt == 2:
        return deg, None, None
    if fmt in (3, 4, 5):
        return deg, None, np.asarray(cd["Controls"], float).reshape(1, -1)
    if fmt == 0:
        ctl = np.asarray(cd["Controls"], float).reshape(-1, cd["Dimension"])
        return deg, np.arange(len(ctl), dtype=float), ctl
    if fmt == 1:
        k = np.asarray(cd["Knots"], float)
        return deg, k, np.asarray(cd["Controls"], float).reshape(len(k), -1)
    kc = np.asarray(cd["KnotsControls"])
    if fmt in (6, 7):
        so = np.asarray(cd["ControlScaleOffsets"], float)
        n = len(so) // 2
        k = len(kc) // (n + 1)
        return deg, kc[:k] / trunc_scale(cd["OneOverKnotScaleTrunc"]), kc[k:].reshape(k, n) * so[:n] + so[n:]
    if fmt in (8, 9):
        so = scale_offsets(cd["ScaleOffsetTableEntries"])
        k = len(kc) // 4
        knots = kc[:k] / cd["OneOverKnotScale"]
        out = np.zeros((k, 4))
        bits = 15 if fmt == 8 else 7
        mask, top = (1 << bits) - 1, 1 << bits
        div = float(mask)
        for i in range(k):
            a, b, c3 = (int(x) for x in kc[k + 3 * i:k + 3 * i + 3])
            sw1 = ((b >> bits) << 1) | (c3 >> bits)
            q = [(x & mask) / div for x in (a, b, c3)]
            ids = [(sw1 + 1) & 3, (sw1 + 2) & 3, (sw1 + 3) & 3]
            v = [q[j] * so[ids[j]][0] + so[ids[j]][1] for j in range(3)]
            w = max(0.0, 1 - sum(x * x for x in v)) ** 0.5
            if a >> bits:
                w = -w
            for j in range(3):
                out[i][ids[j]] = v[j]
            out[i][sw1] = w
        return deg, knots, out
    if fmt in (10, 11):
        k = len(kc) // 4
        return deg, kc[:k] / trunc_scale(cd["OneOverKnotScaleTrunc"]), kc[k:].reshape(k, 3) * np.asarray(cd["ControlScales"], float) + np.asarray(cd["ControlOffsets"], float)
    if fmt in (16, 17, 18):
        k = len(kc) // 2
        kn = kc[:k].astype(float) if fmt == 16 else kc[:k] / trunc_scale(cd["OneOverKnotScaleTrunc"])
        return deg, kn, kc[k:].reshape(k, 1) * np.asarray(cd["ControlScales"], float) + np.asarray(cd["ControlOffsets"], float)
    if fmt in (12, 14):
        k = len(kc) // 2
        v = kc[k:] * cd["ControlScale"] + cd["ControlOffset"]
        m = np.zeros((k, 9))
        m[:, 0] = m[:, 4] = m[:, 8] = v
        return deg, kc[:k] / trunc_scale(cd["OneOverKnotScaleTrunc"]), m
    if fmt in (13, 15):
        k = len(kc) // 4
        v = kc[k:].reshape(k, 3) * np.asarray(cd["ControlScales"], float) + np.asarray(cd["ControlOffsets"], float)
        m = np.zeros((k, 9))
        m[:, 0], m[:, 4], m[:, 8] = v[:, 0], v[:, 1], v[:, 2]
        return deg, kc[:k] / trunc_scale(cd["OneOverKnotScaleTrunc"]), m
    raise ValueError("curve format %d" % fmt)


def sample(c, times, dim, default, quat=False):
    deg, k, v = curve(c, dim)
    if v is None:
        return np.tile(np.asarray(default, float), (len(times), 1))
    if k is None or len(k) == 1:
        return np.repeat(v[:1], len(times), 0)
    v = v.copy()
    if quat:                                      # keep neighbours in the same half
        for i in range(1, len(v)):
            if np.dot(v[i], v[i - 1]) < 0:
                v[i] = -v[i]
    n, out = len(k), np.zeros((len(times), v.shape[1]))

    def K(i):
        return k[min(max(i, 0), n - 1)] + (0 if 0 <= i < n else (i if i < 0 else i - n + 1) * 1e-3)

    def C(i):
        return v[min(max(i, 0), n - 1)]
    for j, t in enumerate(times):
        i = int(np.searchsorted(k, t, side="right"))
        if i <= 0:
            out[j] = v[0]
            continue
        if i >= n:
            out[j] = v[-1]
            continue
        if deg == 0:
            out[j] = v[i - 1]
        elif deg == 1:
            u = (t - k[i - 1]) / max(k[i] - k[i - 1], 1e-9)
            out[j] = v[i - 1] * (1 - u) + v[i] * u
        else:                                     # quadratic B-spline
            a = (t - K(i - 2)) / max(K(i) - K(i - 2), 1e-9)
            b = (t - K(i - 1)) / max(K(i + 1) - K(i - 1), 1e-9)
            p, q = C(i - 2) * (1 - a) + C(i - 1) * a, C(i - 1) * (1 - b) + C(i) * b
            u = (t - K(i - 1)) / max(K(i) - K(i - 1), 1e-9)
            out[j] = p * (1 - u) + q * u
    if quat:
        out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
    return out


if __name__ == "__main__":
    import collections, sys
    g = GR2(open(sys.argv[1], "rb").read())
    r = g.root
    print({k: (len(v) if isinstance(v, (list, np.ndarray)) else v) for k, v in r.items() if k not in ("ArtToolInfo", "ExporterInfo")})
    print("tool", r.get("ArtToolInfo"))
    for a in r["Animations"]:
        print(a["Name"], a["Duration"], a["TimeStep"], [t["Name"] for t in a["TrackGroups"]])
        for tg in a["TrackGroups"]:
            fm = collections.Counter()
            for t in tg["TransformTracks"]:
                for n in ("PositionCurve", "OrientationCurve", "ScaleShearCurve"):
                    cd = t[n]["CurveData"]
                    h = next(v for k, v in cd.items() if k.startswith("CurveDataHeader"))
                    fm[n, h["Format"], h["Degree"]] += 1
            print(len(tg["TransformTracks"]), fm)
            print([t["Name"] for t in tg["TransformTracks"]])
            print({k: v for k, v in tg.items() if k not in ("TransformTracks", "TransformLODErrors")})
