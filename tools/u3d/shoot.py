"""Pictures of finished units (army/<CIV>_<SLOT>.py). Run with the system Python:
  python shoot.py sheet BRITAIN_MM BRITAIN_LI ...      review sheet: historical picture, front, back, face, run, attack (4 units per picture) -> build/u3d/look/sheet_<name>.png
  python shoot.py final BRITAIN_MM ... | all           the gallery's still, film and .blend file -> build/u3d/shots/, build/u3d/blend/  (skips what is newer than the unit file)
Options: --name TEXT (of the sheet), --places 3 (units at the same time), --only still,film,blend, --again"""
import argparse, glob, json, os, shutil, sys, time
from concurrent.futures import ThreadPoolExecutor
from PIL import Image, ImageDraw, ImageFont
import look
ARMY = os.path.join(look.HERE, "army")
SHOTS, BLEND, TMP = (os.path.join(look.OUT, x) for x in ("shots", "blend", "tmp"))
sys.path.append(os.path.join(look.HERE, "..", "units"))
from read_units import REF, facts
UNITS = facts()
WIDE = {"CA", "FR", "PR", "IR", "BB", "SU", "BI", "DD", "CR", "FI", "BM", "HE"}
SQUARE = {"CV", "CU", "BO", "FC", "AR", "TK", "MG", "AT", "PS"}


def shape(key):
    s = key.rsplit("_", 1)[1]
    if s in SQUARE and UNITS.get(key, {}).get("special"):       # special units hang in frames of 5:4 or 4:5
        return 5, 4
    return (5, 4) if s in WIDE else (1, 1) if s in SQUARE else (4, 5)


def job(key, what, **kw):
    return dict(key=key, file=os.path.join(ARMY, key + ".py"), what=what, tmp=os.path.join(TMP, key + "_%d" % os.getpid()), out=os.path.join(SHOTS, key), blend=os.path.join(BLEND, key + ".blend"), **kw)


def sheet_row(key, h=340):
    j = job(key, ["sheet"], size=[int(h * .86), h])
    if not os.path.exists(j["file"]):
        return key, None, ["no file " + j["file"]]
    code, lines = look.blender("inside_shoot.py", j, places=7)
    t = [l[5:].strip() for l in lines if l.startswith("TILE ")]
    im = [Image.open(x).convert("RGB").copy() for x in t]
    shutil.rmtree(j["tmp"], ignore_errors=True)
    return key, im, [l for l in lines if not l.startswith(("TILE ", "RENDER "))]


def sheet(keys, name, places):
    U = UNITS
    font = ImageFont.truetype("arial.ttf", 15)
    with ThreadPoolExecutor(places) as ex:
        rows = list(ex.map(sheet_row, keys))
    h, w = 340, int(340 * .86)
    for i in range(0, len(rows), 4):
        part = rows[i:i + 4]
        s = Image.new("RGB", (w * 6, (h + 22) * len(part)), "#14110e")
        d = ImageDraw.Draw(s)
        for r, (key, im, lines) in enumerate(part):
            y = r * (h + 22)
            u = U.get(key, {})
            d.text((6, y + 2), "%s  %s%s" % (key, u.get("name", ""), "   (picture shows something similar)" if u.get("stand_in") else ""), fill="#d9c9a4", font=font)
            ref = os.path.join(REF, key + ".jpg")
            if os.path.exists(ref):
                a = Image.open(ref).convert("RGB")
                a.thumbnail((w - 4, h))
                s.paste(a, ((w - a.size[0]) // 2, y + 22 + (h - a.size[1]) // 2))
            for c, a in enumerate(im or []):
                s.paste(a, ((c + 1) * w, y + 22))
        p = os.path.join(look.OUT, "look", "sheet_%s%s.png" % (name, "" if len(rows) <= 4 else "_%d" % (i // 4 + 1)))
        s.save(p)
        print("SHEET " + p)
    for key, im, lines in rows:
        if not im or any(l.startswith("MISSING") for l in lines):
            print(key, "\n  ".join(lines[-12:]))


def final(key, only=("still", "film", "blend"), again=False):
    f, j = os.path.join(ARMY, key + ".py"), None
    done = os.path.join(SHOTS, key + ".json")
    if not again and os.path.exists(done) and os.path.getmtime(done) > os.path.getmtime(f):
        return key, "ready", 0
    a, b = shape(key)
    k = 1040 / (a * b) ** .5
    j = job(key, list(only), size=[int(a * k) // 8 * 8, int(b * k) // 8 * 8], samples=96, film=[int(a * k * .5) // 16 * 16, int(b * k * .5) // 16 * 16])
    t = time.time()
    code, lines = look.blender("inside_shoot.py", j, timeout=1500, places=7)
    shutil.rmtree(j["tmp"], ignore_errors=True)
    info = next((json.loads(l[5:]) for l in lines if l.startswith("INFO ")), None)
    if code or not info:
        return key, "FAILED\n  " + "\n  ".join(l for l in lines if not l.startswith("RENDER "))[-1500:], time.time() - t
    png = j["out"] + ".png"
    if os.path.exists(png):
        Image.open(png).convert("RGB").save(j["out"] + ".webp", quality=88, method=6)
        os.remove(png)
    old = json.load(open(done)) if os.path.exists(done) else {}
    json.dump({**old, **info}, open(done, "w"))
    return key, "ok", time.time() - t


def main():
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=["sheet", "final"])
    a.add_argument("keys", nargs="+")
    a.add_argument("--name", default="")
    a.add_argument("--places", type=int, default=3)
    a.add_argument("--only", default="still,film,blend")
    a.add_argument("--again", action="store_true")
    a = a.parse_args()
    keys = sorted(os.path.splitext(os.path.basename(f))[0] for f in glob.glob(os.path.join(ARMY, "*_??.py"))) if a.keys == ["all"] else a.keys
    note = os.path.join(look.OUT, "lead.txt")
    if os.path.exists(note):
        print("NOTE FROM THE LEAD: " + open(note, encoding="utf8").read().strip())
    if a.mode == "sheet":
        return sheet(keys, a.name or keys[0], a.places)
    t = time.time()
    with ThreadPoolExecutor(a.places) as ex:
        for key, r, s in ex.map(lambda k: final(k, a.only.split(","), a.again), keys):
            print("%s %s %.0f s" % (key, r, s), flush=True)
    print("ALL DONE in %.0f s" % (time.time() - t))


if __name__ == "__main__":
    main()
