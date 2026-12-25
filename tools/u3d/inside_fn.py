"""Helpers shared by the scripts that take pictures (no side effects on import)."""
import importlib.util, os, sys
from kit.core import Part
from kit.figure import make_object


def load(path):
    sys.path.insert(0, os.path.dirname(path))
    s = importlib.util.spec_from_file_location(os.path.splitext(os.path.basename(path))[0], path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def figures(x):
    """whatever build() gave -> list of built figures and list of loose objects"""
    figs, loose = [], []
    for i, f in enumerate(x if isinstance(x, (list, tuple)) else [x]):
        if isinstance(f, Part):
            loose.append(make_object(f, "part%d" % i))
        else:
            if f.arm is None:
                f.build()
            figs += family(f)
    return figs, loose


def family(f):
    """a figure and everybody who rides on it or serves it"""
    return [f] + [k for r in getattr(f, "riders", []) for k in family(r)]


def meshes(figs, loose):
    return [o for f in figs for o in f.objects.values()] + loose


def animate(figs, anim):
    """plays an animation on every figure. anim: a name, one of a figure's own moves (idle run attack death), or a dict of figure name -> animation. Returns its length"""
    n = 0
    if isinstance(anim, str):                                   # an animation of one figure stands for the same move of the others (horse and rider)
        kind = next((k for g in figs for k, v in getattr(g, "moves", {}).items() if anim and v.lstrip("!") == anim.lstrip("!")), None)
    for f in figs:
        a = anim.get(f.name) if isinstance(anim, dict) else anim
        own = getattr(f, "moves", {})
        a, d = own.get(a, a), f.show.get("anim")
        d = own.get(d, d)
        fits = lambda x: x and (x in f.anims or x.startswith("!") or x in own.values())
        if isinstance(anim, str) and not fits(a):
            a = own.get(kind, a)
        if a and not fits(a) and (len(figs) == 1 or not fits(d)):
            print("%s has no animation '%s'. It has: %s" % (f.name, a, ", ".join(f.anims)))
        a = a if fits(a) else d
        if fits(a):
            _, k = f.play(a.lstrip("!"))
            n = max(n, k)
    return n
