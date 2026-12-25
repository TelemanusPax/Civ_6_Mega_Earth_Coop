"""python show.py men/russia.py [views] [--clay] [--size 700x1000] [--samples 48] [--out name] [--only a,b] : makes the figure and shows it"""
import argparse, os, runpy, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from sheet import run_q, OUT

V = dict(front="-14:4:192:2,0,91", side="-88:4:192:2,0,91", back="166:4:192:2,0,91", left="60:4:192:2,0,91", bust="-16:4:66:4,0,146", chest="-14:4:52:4,0,132", waist="-14:4:50:4,0,108", legs="-20:4:80:2,0,45", feet="-28:12:58:6,0,17", hand="-60:4:40:4,-52,98", hands="40:4:40:4,52,98", top="-20:40:60:4,0,146")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("file")
    a.add_argument("views", nargs="?", default="front,side,back")
    for k, d in dict(size="620x900", samples="40", out="", only="", cols="0", exposure="0", scale="1", blend="", queue="lead", light="", many="", power=".64", level="3", shots="").items():
        a.add_argument("--" + k, default=d)
    a.add_argument("--clay", action="store_true")
    a.add_argument("--raw", action="store_true", help="no noise filter: keeps the pores")
    a.add_argument("--fine", type=float, default=1, help="renders so much larger and shrinks the picture")
    a.add_argument("--old", action="store_true", help="do not make the figure again")
    a.add_argument("--nohead", action="store_true")
    a.add_argument("--alpha", action="store_true", help="the man alone with his shadow on a transparent ground")
    a.add_argument("--check", action="store_true", help="counts points without weights, with more than four bones and so on")
    a = a.parse_args([" " + x if x[:1] == "-" and x[1:2].isdigit() else x for x in sys.argv[1:]])
    n = os.path.splitext(os.path.basename(a.file))[0]
    if not a.old:
        r = subprocess.run([sys.executable, os.path.join(HERE, a.file)], capture_output=True, text=True)
        print(r.stdout[-3000:], r.stderr[-3000:])
        if r.returncode:
            sys.exit(1)
    v = [V.get(x, x) for x in a.views.split(",")] if ":" not in a.views else [V.get(x.strip(), x.strip()) for x in a.views.split("/")]
    job = dict(files=[os.path.join(OUT, "wardrobe", n + ".pkl")], views=v, size=[int(x) for x in a.size.split("x")], samples=int(a.samples), clay=a.clay, only=[x for x in a.only.split(",") if x], nohead=a.nohead, exposure=float(a.exposure), power=float(a.power), level=int(a.level), denoise=not a.raw)
    if a.fine > 1:
        job["size"] = [int(x * a.fine) for x in job["size"]]
        a.scale = float(a.scale) / a.fine
    if a.alpha:
        job["alpha"] = True
    if a.shots:
        job["shots"] = a.shots.split(",")
    if a.light:
        job["light"] = {k: float(x) for k, x in (q.split("=") for q in a.light.split(","))}
    if a.many:                                                  # name=views;name=views : several sheets out of one Blender
        from sheet import split
        S, job["views"] = [], []
        for q in a.many.split(";"):
            n2, w = q.split("=")
            w = [V.get(x.strip(), x.strip()) for x in w.split("/" if ":" in w else ",")]
            S.append((n2, len(w) * max(1, len(job.get("shots", [])))))
            job["views"] += w
        if a.fine > 1:                                          # a view may bring its own size: az:el:height:centre:900x900
            job["views"] = [":".join(x.split(":")[:4] + ["x".join(str(int(int(y) * a.fine)) for y in x.split(":")[4].split("x"))]) if x.count(":") > 3 else x for x in job["views"]]
        if a.blend:
            job["blend"] = os.path.abspath(a.blend)
        return split("dress.py", job, S, float(a.scale), a.queue)
    if a.check:
        job["check"] = True
    if a.blend:
        job["blend"] = os.path.abspath(a.blend)
    run_q("dress.py", job, a.out or n, int(a.cols) or len(v) * max(1, len(job.get("shots", []))), float(a.scale), a.queue)


if __name__ == "__main__":
    main()
