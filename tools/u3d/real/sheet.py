"""System Python: run a Blender script with a job and put its pictures on one sheet."""
import json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
from look import blender, OUT
from PIL import Image


def run(script, job, out, cols, scale=1.0, queue="lead"):
    os.environ.setdefault("QUEUE", queue)
    return run_q(script, job, out, cols, scale, os.environ["QUEUE"])


def run_q(script, job, out, cols, scale=1.0, queue="lead"):
    t = time.time()
    job = dict(job, out=os.path.join(OUT, "look", os.path.basename(out) + "_%02d.png"))
    code, lines = blender(os.path.join("real", script), job, queue=queue)
    P = [l.split()[1] for l in lines if l.startswith("RENDER ")]
    print("\n".join(l for l in lines if not l.startswith("RENDER ")))
    if code or not P:
        print("FAILED", code)
        return
    mode = "RGBA" if job.get("alpha") else "RGB"
    im = [Image.open(p).convert(mode) for p in P]
    w, h = im[0].size
    s = Image.new(mode, (w * cols, h * ((len(im) + cols - 1) // cols)))
    for i, x in enumerate(im):
        s.paste(x, (i % cols * w, i // cols * h))
    if scale != 1:
        s = s.resize((int(s.size[0] * scale), int(s.size[1] * scale)), Image.LANCZOS)
    f = os.path.join(OUT, "look", os.path.basename(out) + ".png")
    s.save(f)
    for p in P:
        os.remove(p)
    print("SHEET", f, s.size, "%.0f s" % (time.time() - t))


def split(script, job, sheets, scale=1.0, queue="lead"):
    """several sheets out of one Blender, so that the figure is dressed only once. sheets: [(name, number of its pictures)] in the order of the views"""
    t = time.time()
    job = dict(job, out=os.path.join(OUT, "look", sheets[0][0] + "_%02d.png"))
    code, lines = blender(os.path.join("real", script), job, queue=queue)
    P = [l.split()[1] for l in lines if l.startswith("RENDER ")]
    print("\n".join(l for l in lines if not l.startswith("RENDER ")))
    if code or len(P) != sum(n for _, n in sheets):
        print("FAILED", code, len(P), "pictures")
        return
    for name, n in sheets:
        im = [Image.open(p).convert("RGBA" if job.get("alpha") else "RGB") for p in P[:n]]
        P, old = P[n:], P[:n]
        s = Image.new(im[0].mode, (sum(i.width for i in im), max(i.height for i in im)))
        x = 0
        for i in im:
            s.paste(i, (x, 0))
            x += i.width
        if scale != 1:
            s = s.resize((round(s.width * scale), round(s.height * scale)), Image.LANCZOS)
        for p in old:
            os.remove(p)
        s.save(os.path.join(OUT, "look", name + ".png"))
        print("SHEET", name, s.size)
    print("SHEETS done in %.0f s" % (time.time() - t))


def many(jobs):
    """several sheets at the same time (each with a Blender of its own, at most three)"""
    from concurrent.futures import ThreadPoolExecutor
    import look
    def go(i, a):
        k = dict(a)
        k["queue"] = ["lead", "lead2", "lead3"][i % 3]
        return run_q(**k)
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(lambda x: go(*x), enumerate(jobs)))
