"""Reads Civilization VI's cooked art packages (.blp): skeletons, meshes, materials, animation lists.
Read only: nothing in the game folder is ever changed. The packages describe their own types, so the reader follows those."""
import collections, os, struct
import where
GAME = where.game()
PTRS = ("ptr64<", "PackagePtr64<", "BLP::BLPPtr<")


class Package:
    def __init__(self, path):
        self.path = path
        self.d = d = open(path, "rb").read()
        assert d[:6] == b"CIVBLP", path
        # preamble of the type stripe: 88 bytes, then its name; it gives the exact sizes
        n = d.index(b"TypeInfoStripe\0", 0x400)
        pre = n - 88
        s0, off1, rest = struct.unpack_from("<III", d, pre + 28)
        s1, = struct.unpack_from("<I", d, pre + 56)
        self.t0 = n + 15
        self.t1 = self.t0 + s0
        t = self.t1 + s1
        self.talloc = [None] + [self._rec(t + i * 40) for i in range((rest - s1) // 40)]
        self.main0 = self.t1 + rest
        self._types()
        self._main()

    def _rec(self, a):
        st, kind = struct.unpack_from("<BB", self.d, a)
        off, size, count, _, user, ty = struct.unpack_from("<IIIIQQ", self.d, a + 8)
        return st, off, size, count, ty

    # -- the type descriptions ------------------------------------------------
    def _types(self):
        d = self.d

        def s(ix):
            if not ix:
                return None
            st, off, size, cnt, ty = self.talloc[ix]
            b = (self.t0, self.t1)[st] + off
            return d[b:b + size].split(b"\0")[0].decode("latin1")
        self.types = {}
        tb = self.talloc[struct.unpack_from("<Q", d, self.t1)[0]]
        for k in range(tb[3]):
            name, und, fp, fn, fc, ver, size, flags = struct.unpack_from("<QQQQQIII", d, self.t0 + tb[1] + k * 56)
            fl = []
            if fp:
                ft = self.talloc[fp]
                for j in range(ft[3]):
                    nn, tt, v, adr = struct.unpack_from("<QQII", d, self.t0 + ft[1] + j * 24)
                    fl.append((s(nn), s(tt), adr))
            self.types[s(name)] = (size, fl)

    # -- the main tables ------------------------------------------------------
    def _main(self):
        d = self.d
        end = struct.unpack_from("<I", d, 0x10)[0]
        e = end
        while d[e - 1] == 0:
            e -= 1
        best = (0, 0)
        for shift in range(0, 9):      # the last record ends with a u64 type index
            a, n = e + shift, 0
            while self._good(a - 40):
                a -= 40
                n += 1
            if n > best[1]:
                best = (a, n)
        a, n = best
        # stripe 0 starts right after the type stripe; stripe 1 (root and names) lies between it and the table
        recs = [self._rec(a + i * 40) for i in range(n)]
        size = {0: 0, 1: 0}
        for r in recs:
            size[r[0]] = max(size[r[0]], r[1] + r[2])
        while recs and (recs[0][1] != 0 or self.main0 + size[0] + size[1] > a + 15):
            recs.pop(0)                 # false records before the first real one
            a += 40
        self.alloc = [None] + recs
        self.base = {0: self.main0, 1: a - size[1]}
        self.table = a
        self.slack = a - self.main0 - size[0] - size[1]

    def _good(self, a):
        st, kind = struct.unpack_from("<BB", self.d, a)
        off, size, count, pad, user, ty = struct.unpack_from("<IIIIQQ", self.d, a + 8)
        return st in (0, 1) and pad == 0 and off + size < len(self.d) and 0 < ty < 5000000

    def at(self, ix):
        st, off, size, cnt, ty = self.alloc[ix]
        return self.base[st] + off, size, cnt, self.str(ty)

    def str(self, ix):
        if not ix:
            return None
        st, off, size, cnt, ty = self.alloc[ix]
        b = self.base[st] + off
        return self.d[b:b + size].split(b"\0")[0].decode("latin1")

    def u32(self, a):
        return struct.unpack_from("<I", self.d, a)[0]

    def u64(self, a):
        return struct.unpack_from("<Q", self.d, a)[0]


    # -- typed access ----------------------------------------------------------
    def obj(self, ty, a):
        return Obj(self, ty, a)

    def vec(self, a, ty=None):
        """Types::Vector / BLPVector: pointer, capacity, count."""
        ix, n = self.u64(a), self.u32(a + 16)
        if not ix or not n:
            return []
        b, size, cnt, t = self.at(ix)
        ty = ty or t
        step = size // cnt if cnt else 0
        return [Obj(self, ty, b + i * step) for i in range(n)]

    def ptrvec(self, a):
        """a vector of pointers -> the objects they point to (typed by their allocation)"""
        ix, n = self.u64(a), self.u32(a + 16)
        if not ix or not n:
            return []
        b = self.at(ix)[0]
        return [self.deref(b + 8 * i) for i in range(n)]

    def deref(self, a):
        ix = self.u64(a)
        if not ix:
            return None
        b, size, cnt, t = self.at(ix)
        o = Obj(self, t, b)
        o.count, o.bytes = cnt, size
        return o

    def root(self):
        return Obj(self, "ModelPackage" if "ModelPackage" in self.types else "BLP::Package", self.base[1])

    def big(self):
        """where the big data (vertices, indices, small textures) starts in the file"""
        return struct.unpack_from("<I", self.d, 0x10)[0]


class Obj:
    """one struct in the package; fields are read when asked for"""
    def __init__(self, p, ty, a):
        self.p, self.ty, self.a = p, ty, a

    def off(self, name):
        for n, t, o in self.p.types[self.ty][1]:
            if n == name:
                return self.a + o, t
        raise KeyError(self.ty + "." + name)

    def names(self):
        return [n for n, t, o in self.p.types[self.ty][1]]

    def __getitem__(self, name):
        a, t = self.off(name)
        return self.p.value(a, t)

    def __repr__(self):
        return "<%s @%x>" % (self.ty, self.a)


def value(self, a, t):
    d = self.d
    if t in ("uint32",):
        return struct.unpack_from("<I", d, a)[0]
    if t == "int32":
        return struct.unpack_from("<i", d, a)[0]
    if t == "uint16":
        return struct.unpack_from("<H", d, a)[0]
    if t in ("uint8", "bool"):
        return d[a]
    if t == "uint64":
        return struct.unpack_from("<Q", d, a)[0]
    if t == "float":
        return struct.unpack_from("<f", d, a)[0]
    if t.startswith("float["):
        n = 1
        for x in t[5:].strip("[]").split("]["):
            n *= int(x)
        return struct.unpack_from("<%df" % n, d, a)
    if t in ("FGXVector2", "FGXVector3", "FGXVector4", "FGXBoundBox", "FGXMatrixRow"):
        return struct.unpack_from("<%df" % (self.types[t][0] // 4), d, a)
    if t.startswith("String::BasicT"):          # capacity, length, characters
        ix = self.u64(a)
        if not ix:
            return ""
        b = self.at(ix)[0]
        return d[b + 8:b + 8 + self.u32(b + 4)].decode("latin1")
    if t in ("const char*", "char*", "String::Global"):
        return self.str(self.u64(a))
    if "Vector<" in t.split("<")[0] + "<":
        inner = t[t.index("<") + 1:]
        if inner.startswith(PTRS):
            return self.ptrvec(a)
        return self.vec(a)
    if t.endswith("*") or t.startswith(PTRS):
        return self.deref(a)
    if t in self.types:
        return Obj(self, t, a)
    raise ValueError(t)


Package.value = value
if __name__ == "__main__":
    import sys
    p = Package(sys.argv[1] if len(sys.argv) > 1 else GAME + r"\Base\Platforms\Windows\BLPs\units\units.blp")
    print(len(p.types), "types,", len(p.alloc) - 1, "allocations", {k: hex(v) for k, v in p.base.items()}, hex(p.table), "slack", p.slack)
    r = p.root()
    for n in r.names():
        try:
            v = r[n]
            print(n, len(v) if isinstance(v, list) else v)
        except Exception as e:
            print(n, "?", e)
    e = r["m_Entries"][:3]
    for x in e:
        q = x["pEntry"]
        print(q, q["m_Name"], [u for u in q["m_kExtensibleCollection"]["m_Data"]])
