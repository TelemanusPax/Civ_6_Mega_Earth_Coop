"""Turns the game's cooked textures into PNG files (read only)."""
import glob, io, os, struct, sys
import numpy as np
from PIL import Image
from civ6_blp import GAME
from extract import INDEX, OUT, pack


def dds(w, h, mips, fmt, data):
    hdr = struct.pack("<4s7I44x", b"DDS ", 124, 0x1 | 0x2 | 0x4 | 0x1000 | 0x20000, h, w, len(data), 1, mips)
    hdr += struct.pack("<2I4s5I", 32, 4, b"DX10", 0, 0, 0, 0, 0) + struct.pack("<5I", 0x1000 | 0x8 | 0x400000, 0, 0, 0, 0)
    return hdr + struct.pack("<5I", fmt, 3, 0, 1, 0) + data


def find(name, path):
    """the shared-data file next to the package, or in any other package folder"""
    d = os.path.join(os.path.dirname(os.path.dirname(path)), "SHARED_DATA", name)
    if os.path.exists(d):
        return d
    for f in [GAME + r"\Base\Platforms\Windows\BLPs\SHARED_DATA"] + glob.glob(GAME + r"\DLC\*\Platforms\Windows\BLPs\SHARED_DATA"):
        if os.path.exists(os.path.join(f, name)):
            return os.path.join(f, name)


def image(name, path):
    p = pack(path)
    t = next(x for x in p.texs if x["m_Name"] == name)
    w, h, fmt = t["m_nWidth"], t["m_nHeight"], t["m_eFormat"]
    f = find(name, path)
    if f:
        raw = open(f, "rb").read()
        raw = raw[struct.unpack_from("<H", raw, 12)[0]:]
    else:
        raw = p.d[p.big() + t["m_nOffset"]:p.big() + t["m_nOffset"] + t["m_nSize"]]
    if fmt in (28, 29):
        return Image.frombytes("RGBA", (w, h), raw[:w * h * 4])
    if fmt in (87, 91):
        im = Image.frombytes("RGBA", (w, h), raw[:w * h * 4])
        b, g, r, a = im.split()
        return Image.merge("RGBA", (r, g, b, a))
    if fmt == 61:
        return Image.frombytes("L", (w, h), raw[:w * h])
    return Image.open(io.BytesIO(dds(w, h, 1, {78: 77, 72: 71, 75: 74, 99: 98}.get(fmt, fmt), raw)))


def save(name, path):
    out = os.path.join(OUT, "tex", name.replace("TEXTURE_", "") + ".png")
    if not os.path.exists(out):
        os.makedirs(os.path.dirname(out), exist_ok=True)
        image(name, path).save(out)
    return out


if __name__ == "__main__":
    for n in sys.argv[1:]:
        for m in INDEX[n]["mats"]:
            for k, v in m.items():
                if v:
                    try:
                        save(v, INDEX[n]["path"])
                    except Exception as e:
                        print(n, k, v, repr(e))
        print(n, "ok")
