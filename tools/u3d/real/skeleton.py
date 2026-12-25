"""Pictures of a finished man with his skeleton laid over him: python skeleton.py usa "-10:3:232:3,0,97/80:3:232:3,0,97" [--size 500x700] [--clay] [--out name] -> build/u3d/look/<name>.png
orange: bones of the game's skeleton, blue: our own finger and eye bones"""
import argparse, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..")]
from look import blender, OUT
from PIL import Image, ImageEnhance


def main():
    a = argparse.ArgumentParser()
    a.add_argument("who")
    a.add_argument("views")
    a.add_argument("--size", default="500x700")
    a.add_argument("--shot", default="stand:0")
    a.add_argument("--out", default="")
    a.add_argument("--clay", action="store_true")
    a.add_argument("--queue", default="lead")
    a.add_argument("--dim", type=float, default=.62)
    a = a.parse_args([" " + x if x[:1] == "-" and x[1:2].isdigit() else x for x in sys.argv[1:]])
    w, h = (int(x) for x in a.size.split("x"))
    n = a.out or "skeleton_" + a.who
    k = 1.5
    job = dict(files=[os.path.join(OUT, "wardrobe", a.who + ".pkl")], views=[x.strip() for x in a.views.split("/")], size=[int(w * k), int(h * k)], samples=30, clay=a.clay, shots=[a.shot], bones=True, out=os.path.join(OUT, "look", n + "_%02d.png"))
    code, lines = blender(os.path.join("real", "dress.py"), job, queue=a.queue)
    P = [l.split()[1] for l in lines if l.startswith("RENDER ")]
    if code or not P:
        print("\n".join(lines[-30:]), "FAILED", code)
        return
    out = []
    for i in range(0, len(P), 2):
        man, bones = Image.open(P[i]).convert("RGB"), Image.open(P[i + 1]).convert("RGBA")
        man = ImageEnhance.Color(ImageEnhance.Brightness(man).enhance(a.dim)).enhance(.55)
        man.paste(bones, (0, 0), bones)
        out.append(man.resize((w, h), Image.LANCZOS))
    s = Image.new("RGB", (w * len(out), h))
    for i, x in enumerate(out):
        s.paste(x, (i * w, 0))
    f = os.path.join(OUT, "look", n + ".png")
    s.save(f)
    for p in P:
        os.remove(p)
    print("SHEET", f, s.size)


if __name__ == "__main__":
    main()
