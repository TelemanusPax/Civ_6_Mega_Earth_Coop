"""Pictures of a model while you build it. Run with the system Python:
  python look.py FILE.py [--views hero,left,back] [--anim Name] [--frames 10 or 0,20,40] [--size 640x800] [--samples 24]
                 [--target Head|x,y,z] [--zoom 3] [--ground sand] [--arg key=value ...] [--out picture.png] [--blend file.blend] [--quick]
FILE.py defines build() -> Figure or list of Figures (or Parts, just to look at a piece). Views: hero front left right back quarter rear rear2 top high low, or azimuth:elevation such as -20:15.
All views (and frames) land in one picture: build/u3d/look/<file name>.png. Errors are printed."""
import argparse, json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "build", "u3d"))
sys.path.insert(0, HERE)
import where


def lock(kind, n):
    """one of n places for running Blender"""
    import msvcrt
    d = os.path.join(OUT, "locks")
    os.makedirs(d, exist_ok=True)
    while True:
        for i in range(n):
            f = open(os.path.join(d, "%s%d" % (kind, i)), "a+b")
            try:
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                return f
            except OSError:
                f.close()
        time.sleep(.3)


def blender(script, job, timeout=900, places=7, queue=None):
    """runs a kit script inside Blender at low priority; returns its printed lines"""
    if not where.blender():
        raise SystemExit("Blender was not found. Install Blender %s LTS or set BLENDER, see where.py" % where.WANT)
    q = queue or os.environ.get("QUEUE", "blender")                      # the lead has a place of its own
    f = lock(q, places if q == "blender" else 1)
    try:
        r = subprocess.run([where.blender(), "-b", "--factory-startup", "--python-exit-code", "3", "-P", os.path.join(HERE, script), "--", json.dumps(job)],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout, creationflags=subprocess.BELOW_NORMAL_PRIORITY_CLASS)
    finally:
        f.close()
    t = r.stdout.decode("utf8", "replace").splitlines()
    skip = ("Blender ", "Fra:", "Saved:", "HIPEW", "HIP ", "Read prefs", "quit", "Warning: region", "| Saved", "DeprecationWarning", "use_nodes")
    return r.returncode, [l for l in t if l.strip() and not any(s in l for s in skip)]


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file")
    for k, d in dict(views="hero", anim="", frames="", size="640x800", samples="24", target="", zoom="1", ground="", out="", blend="", light="1").items():
        a.add_argument("--" + k, default=d)
    a.add_argument("--arg", action="append", default=[])
    a.add_argument("--quick", action="store_true")
    a = a.parse_args(["--views=" + v if False else v for v in fixed(sys.argv[1:])])
    name = os.path.splitext(os.path.basename(a.file))[0]
    out = os.path.abspath(a.out or os.path.join(OUT, "look", name + ".png"))
    os.makedirs(os.path.dirname(out), exist_ok=True)
    t = time.time()
    tiles = os.path.splitext(out)[0] + "_tile%d_%d.png"
    job = dict(file=os.path.abspath(a.file), views=a.views.split(","), anim=a.anim, frames=[int(x) for x in a.frames.split(",") if x], size=[int(x) for x in a.size.split("x")], samples=int(a.samples) if not a.quick else 10,
               target=a.target, zoom=float(a.zoom), ground=a.ground, args=dict(x.split("=", 1) for x in a.arg), blend=os.path.abspath(a.blend) if a.blend else "", light=float(a.light), tiles=tiles, pid=os.getpid())
    code, lines = blender("inside.py", job)
    done = [l[5:].strip() for l in lines if l.startswith("TILE ")]
    print("\n".join(l for l in lines if not l.startswith("TILE ")))
    if code or not done:
        print("FAILED (exit code %s)" % code)
        sys.exit(1)
    from PIL import Image
    im = [Image.open(x).convert("RGB") for x in done]
    w, h = im[0].size
    c = len(im) if len(im) < 5 else (len(im) + 1) // 2
    s = Image.new("RGB", (w * c, h * ((len(im) + c - 1) // c)))
    for i, x in enumerate(im):
        s.paste(x, (i % c * w, i // c * h))
        x.close()
    s.save(out)
    for x in done:
        os.remove(x)
    print("PICTURE %s  %dx%d  (%.0f s)" % (out, s.size[0], s.size[1], time.time() - t))
    note = os.path.join(OUT, "lead.txt")                        # a word from the lead to everybody at work, e.g. to finish soon
    if os.path.exists(note):
        print("NOTE FROM THE LEAD: " + open(note, encoding="utf8").read().strip())


def fixed(v):
    """lets views start with a minus sign"""
    out, i = [], 0
    while i < len(v):
        if v[i].startswith("--") and "=" not in v[i] and v[i] != "--quick" and i + 1 < len(v):
            out.append(v[i] + "=" + v[i + 1])
            i += 2
        else:
            out.append(v[i])
            i += 1
    return out


if __name__ == "__main__":
    main()
