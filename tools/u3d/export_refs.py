"""Puts the pictures that tools/build_unit_showcase.py has fetched where everybody finds them: tools/units/ref/CIV_SLOT.jpg, one per unit, with authors and licences in CREDITS.md.
Run it after a new choice in picks.json: build_unit_showcase.py credits, build_unit_showcase.py fetch, then this.
Pictures whose licence asks for more than a name and a link (GFDL alone) stay out of the repository; they are written to build/units/ref only."""
import json, os, re, sys, zlib
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
sys.path.append(os.path.join(ROOT, "tools", "units"))
from read_units import REF, facts
Image.MAX_IMAGE_PIXELS = None
CC = re.compile(r"^CC BY(-SA)? ([\d.]+)(?: (\w\w))?$")
LINK = {"CC0": "https://creativecommons.org/publicdomain/zero/1.0/", "FAL": "https://artlibre.org/licence/lal/en/"}


def link(lic):
    m = CC.match(lic)
    return "https://creativecommons.org/licenses/by%s/%s/%s" % ((m[1] or "").lower(), m[2], m[3] + "/" if m[3] else "") if m else LINK.get(lic, "")


def main():
    os.makedirs(REF, exist_ok=True)
    picks, cred = (json.load(open(os.path.join(ROOT, "tools", "units", f), encoding="utf-8")) for f in ("picks.json", "credits.json"))
    out, new, missing, closed = {}, 0, [], []
    for k in facts():
        if k not in picks:
            continue
        t = picks[k]["title"]
        c, to = cred.get(t) or {}, os.path.join(REF, k + ".jpg")
        if c.get("lic", "").startswith("GFDL"):
            closed.append((k, c["page"]))
            continue
        f = next((f for f in (os.path.join(ROOT, "build", "units", "ref", "%08x_%d.img" % (zlib.crc32(t.encode("utf-8")), s)) for s in (960, 500)) if os.path.exists(f)), None)
        if f and (not os.path.exists(to) or os.path.getmtime(f) > os.path.getmtime(to)):
            Image.open(f).convert("RGB").save(to, quality=90)
            new += 1
        if os.path.exists(to):
            out.setdefault(t, (c, []))[1].append(k)
        else:
            missing.append(k)
    esc = lambda s: s.replace("|", "\\|").replace("\n", " ")
    with open(os.path.join(REF, "CREDITS.md"), "w", encoding="utf-8", newline="\n") as h:
        h.write("# Reference pictures\n\nEvery picture comes from Wikimedia Commons, is free to use, and was only scaled down and saved as JPEG. A picture under a Share Alike licence stays under that licence here.\n"
                "They show what a unit looked like and are not part of the mod.\n\n| Units | Picture | Author | Licence |\n|---|---|---|---|\n")
        for t, (c, ks) in sorted(out.items(), key=lambda x: x[1][1]):
            l = link(c["lic"])
            h.write("| %s | [%s](%s) | %s | %s |\n" % (", ".join(ks), esc(t.rsplit(".", 1)[0]), c["page"].replace("(", "%28").replace(")", "%29"), esc(c["by"] or "unknown"), "[%s](%s)" % (c["lic"], l) if l else c["lic"]))
        if closed:
            h.write("\nNot stored here because of their licence (GFDL), but free to look at: " + ", ".join("[%s](%s)" % x for x in closed) + "\n")
    print(sum(len(k) for _c, k in out.values()), "units with a picture,", new, "new; not stored:", [k for k, _p in closed], "missing:", missing)


if __name__ == "__main__":
    main()
