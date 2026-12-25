"""What clothes and gear are made of, as shader nodes. Every piece carries x0 (its place before the cloth fell, cm): patterns sit in the cloth and move with it.
  make(("wool", dict(color="#22303a"))) -> material. Colours: #rrggbb as seen in daylight."""
import bpy
import numpy as np
from stuff import Net, lin
import stuff

CACHE = {}


def make(spec):
    if isinstance(spec, str):
        spec = (spec, {})
    k = repr((spec[0], sorted(spec[1].items(), key=lambda x: x[0])))
    if k not in CACHE:
        CACHE[k] = globals()[spec[0]](**spec[1])
    return CACHE[k]


def _point(n):
    """1 on edges that stick out, 0 in hollows, .5 on flat parts"""
    return n.node("NewGeometry").outputs["Pointiness"]


def _dust(n, c, P, dust, height=45.0, tone="#8d7b62", even=0.0):
    """dry dust that climbs from the ground"""
    if not dust:
        return c
    z = n.split(n.node("NewGeometry").outputs["Position"])[2]
    h = n.ramp(z, height * stuff.UNIT, 0.0)
    f = n.mul(n.mul(h, dust), n.add(even, n.mul(n.ramp(n.noise(P, 3.0, 5, .65), .30, .75), 1 - even)))
    return n.mix(f, c, lin(tone))


def _crumple(n, P, amount):
    """the small creases worn cloth keeps: soft ridges that wander, at two sizes. They break up the light so that cloth does not look like rubber"""
    if not amount:
        return 0.0
    r = lambda s, k: n.mul(n.math("POWER", n.math("ABSOLUTE", n.mul(n.sub(n.noise(P, s, 2, .45), .5), 2.0)), .75), k * amount)
    big = n.noise(P, 11.0, 2, .5)                               # some places are more creased than others
    return n.mul(n.add(r(4.2, .16), r(1.5, .045)), n.ramp(big, .30, .70))


def wool(color="#22303a", coarse=.4, fuzz=.35, fade=.25, dust=.0, trim=None, twill=.0, dark=.55, name="wool", seams=None, crumple=.45):
    """felted uniform cloth. coarse 0 fine broadcloth .. 1 homespun; trim: [(attribute, colour)] cloth of another colour where the attribute is below 0 (a distance in cm);
    seams: names of attributes that hold the distance to a seam: a fine dark groove, the cloth beside it slightly puckered"""
    n = Net(name)
    P = n.attr("x0")
    c = lin(color)
    for a, t in trim or []:
        d = n.node("Attribute", attribute_name=a).outputs["Factor"]
        c = n.mix(n.ramp(n.add(d, n.mul(n.sub(n.noise(P, .12, 2), .5), .05)), .015, -.015), c, lin(t))
    s = .035 + .05 * coarse
    fib = n.noise(P, s, 4, .7)
    nap = n.noise(P, .17 + .08 * coarse, 3, .65)                                        # felted locks of wool, just large enough to be seen from arm's length
    mot = n.noise(P, .7, 4, .6)
    big = n.noise(P, 14.0, 3, .55)
    k = n.sum(1.0, n.mul(n.sub(fib, .5), .5 + .7 * coarse), n.mul(n.sub(nap, .5), .55 + .5 * coarse), n.mul(n.sub(mot, .5), .30 + .35 * coarse), n.mul(n.sub(big, .5), .5 * fade))
    c = n.mix(1.0, c, n.join(k, k, k), "MULTIPLY") if False else n.node("VectorMath", {0: c, 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    pt = _point(n)
    c = n.mix(n.mul(n.ramp(pt, .50, .42), dark), c, (0, 0, 0))                          # deep folds
    c = n.mix(n.mul(n.ramp(pt, .53, .64), .10 + .25 * fade), c, (.32, .29, .25))            # rubbed edges
    c = n.mix(n.mul(n.ramp(n.noise(P, .10, 2), .68, .80), .10 + .08 * coarse), c, (.42, .40, .37))     # lint and pale fibres
    c = _dust(n, c, P, dust)
    h = n.sum(n.mul(fib, .010 + .016 * coarse), n.mul(nap, .020 + .022 * coarse), _crumple(n, P, crumple))
    for a in seams or []:
        d = n.math("ABSOLUTE", n.node("Attribute", attribute_name=a).outputs["Factor"])
        l = n.ramp(d, .075, .02)
        c = n.mix(n.mul(l, .6), c, tuple(x * .25 for x in lin(color)))
        h = n.sum(h, n.mul(l, -.045), n.mul(n.mul(n.ramp(d, .9, .1), n.sub(n.noise(P, .45, 2), .5)), .10))
    if twill:
        w = n.node("TexWave", {"Vector": P, "Scale": .314 / twill, "Distortion": .6, "Detail": 2.0}, bands_direction="DIAGONAL").outputs[1]
        h = n.add(h, n.mul(w, .012))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .88, "Specular IOR Level": .18, "Sheen Weight": min(1.0, 1.9 * fuzz), "Sheen Roughness": .50, "Sheen Tint": tuple(min(1, x * 2.0 + .16) for x in lin(color)), "Normal": n.bump(h, 1.0)})
    return n.done(p)


def linen(color="#d9d2c0", weave=.075, rough=.8, dirt=.25, dust=0.0, thin=.0, stripe=None, name="linen", slub=.5, dark=.35):
    """plain weave: linen, cotton, canvas. stripe: (colour, repeat cm, width cm, axis 0 1 2)"""
    n = Net(name)
    P = n.attr("x0")
    U = n.attr("uvw")
    x, y, z = n.split(U)
    c = lin(color)
    if stripe:
        for t, rep, wid, ax in (stripe if isinstance(stripe, list) else [stripe]):
            q = n.math("ABSOLUTE", n.sub(n.math("FRACT", n.mul((x, y, z)[ax], 1.0 / rep)), .5))
            c = n.mix(n.ramp(q, wid / rep / 2 + .01, wid / rep / 2 - .01), c, lin(t))
    wx = n.math("SINE", n.mul(n.add(x, n.mul(n.noise(P, 1.5, 2), .05)), 6.2832 / weave))
    wy = n.math("SINE", n.mul(n.add(y, n.mul(n.noise(P, 1.7, 2), .05)), 6.2832 / weave))
    wv = n.math("MAXIMUM", wx, wy)
    sl = n.noise(n.scale(U, (1.0, .06, 1.0)), .12, 2)
    k = n.sum(1.0, n.mul(wv, .10), n.mul(n.sub(sl, .5), .35 * slub), n.mul(n.sub(n.noise(P, 6, 4, .6), .5), .35 * dirt))
    c = n.node("VectorMath", {0: c, 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    pt = _point(n)
    c = n.mix(n.mul(n.ramp(pt, .50, .42), dark), c, (.05, .04, .03))
    c = _dust(n, c, P, dust)
    h = n.sum(n.mul(wv, .008), n.mul(sl, .010 * slub), n.mul(n.noise(P, .3, 3), .008))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": rough, "Specular IOR Level": .3, "Sheen Weight": .15, "Sheen Roughness": .5, "Normal": n.bump(h, .8)})
    return n.done(p)


def silk(color="#1d231f", figure="#2d382f", tile="damask", size=22.0, shine=.6, dust=0.0, dark=.6, turn=0.0, thread=.045, name="silk", radius=17.0, gold=0.0, crumple=.8, stamps=None, fade=.0, dome=0.0, matte=0.0, patch=0.0):
    """silk with a woven figure (a picture of pattern.py, file name or tile name). The figure lies round the body as it was cut: trunk by angle and height, sleeves by the attribute "sl" (cos, sin, cm along the arm).
    gold: 1 = the figure is of metal thread; matte: 1 = worn cloth without gloss; patch: 1 = the figure shows only here and there, where the light catches it, and never on the shoulders, where the cloth turns away from the pattern; stamps: [(attribute of patterns.stamps, picture, radius)] single figures that lie flat on the cloth"""
    n = Net(name)
    P = n.attr("x0")
    x, y, z = n.split(P)
    a, b, along = n.split(n.attr("sl"))
    arm = n.math("GREATER_THAN", n.node("Attribute", attribute_name="arm").outputs["Factor"], .5)
    lay = lambda t, s: n.add(n.mul(t, n.sub(1.0, arm)), n.mul(s, arm))
    u = lay(n.mul(n.math("ARCTAN2", y, n.sub(x, 3.0)), radius), n.mul(n.math("ARCTAN2", b, a), 6.6))
    if dome:                                                    # over the shoulders the height hardly changes: the way to the neck counts there
        q = n.sub(x, 3.0)
        z = n.sub(z, n.mul(n.math("SQRT", n.add(n.mul(q, q), n.mul(y, y))), dome))
    v = lay(z, along)
    z0 = n.split(P)[2]
    if tile:
        import os
        im = bpy.data.images.load(os.path.abspath(tile), check_existing=True)
        im.colorspace_settings.name = "Non-Color"
        c_, s_ = float(np.cos(np.radians(turn))) / size, float(np.sin(np.radians(turn))) / size
        t = n.node("TexImage", {"Vector": n.join(n.sub(n.mul(u, c_), n.mul(v, s_)), n.add(n.mul(u, s_), n.mul(v, c_)), 0.0)}, image=im, interpolation="Cubic", extension="REPEAT")
        f = n.split(t.outputs["Color"])[0]
    else:
        f = 0.0
    for at, pic, R in stamps or []:
        import os
        im = bpy.data.images.load(os.path.abspath(pic), check_existing=True)
        im.colorspace_settings.name = "Non-Color"
        a, b, r_ = n.split(n.attr(at))
        t = n.node("TexImage", {"Vector": n.join(n.add(n.mul(a, .5 / R), .5), n.add(n.mul(b, .5 / R), .5), 0.0)}, image=im, interpolation="Cubic", extension="CLIP")
        f = n.math("MAXIMUM", f, n.mul(n.split(t.outputs["Color"])[0], n.math("LESS_THAN", r_, R)))
    if patch:
        whole = n.node("Attribute", attribute_name="arm").outputs["Factor"]
        k = n.mul(n.ramp(n.noise(P, 8.0, 2, .5), .50, .60), lay(n.ramp(z0, 141.0, 136.0), n.ramp(whole, .92, .995)))
        f = n.mul(f, n.sum(1.0 - patch, n.mul(k, patch)))
    if fade:                                                    # worn figures: the threads are not equally bright everywhere
        f = n.mul(f, n.sub(1.0, n.mul(n.ramp(n.noise(P, 7.0, 3, .6), .40, .62), fade)))
    tile = tile or stamps
    c = n.mix(f, lin(color), lin(figure)) if tile else lin(color)
    k = n.sum(1.0, n.mul(n.sub(n.noise(n.join(n.mul(u, .15), v, 0.0), .35, 3, .6), .5), .16), n.mul(n.sub(n.noise(P, 9.0, 3), .5), .22))        # uneven threads, wear
    c = n.node("VectorMath", {0: c, 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    pt = _point(n)
    c = n.mix(n.mul(n.ramp(pt, .50, .42), dark), c, (0, 0, 0))
    c = n.mix(n.mul(n.ramp(pt, .53, .64), .18), c, (.40, .38, .34))
    c = _dust(n, c, P, dust)
    w = n.mul(n.math("SINE", n.mul(v, 6.2832 / thread)), n.math("SINE", n.mul(u, 6.2832 / thread)))
    h = n.sum(n.mul(w, .0025), n.mul(f, .010), n.mul(n.noise(P, .8, 3), .012), _crumple(n, P, crumple))
    rough = (.62 - .22 * shine) * (1 - matte) + .86 * matte
    r = n.sub(rough, n.mul(f, .12)) if tile else rough
    sheen = [min(1.0, 1.9 * q + .10) for q in lin(color)[:3]] + [1.0]           # nap of the thread: the cloth's own colour, only lighter
    tint = [a * (1 - matte) + b * matte for a, b in zip((.8, .82, .86, 1), sheen)]
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": r, "Metallic": n.mul(f, .85 * gold), "Specular IOR Level": .45 - .30 * matte, "Sheen Weight": .35 * shine * (1 - matte) + .55 * matte, "Sheen Roughness": .30 + .20 * matte, "Sheen Tint": tuple(tint), "Normal": n.bump(h, .8)})
    return n.done(p)


def leather(color="#1a1512", polish=.5, grain=.5, wear=.4, dust=0.0, edge="#6b4a30", name="leather", creases=.3):
    n = Net(name)
    P = n.attr("x0")
    c = lin(color)
    m = n.noise(P, 1.6, 5, .62)
    k = n.add(.84, n.mul(m, .32))
    c = n.node("VectorMath", {0: c, 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    pt = _point(n)
    scr = n.ramp(n.noise(n.scale(P, (1, 1, .12)), .10, 3, .7), .62, .78)
    e = n.mul(n.add(n.ramp(pt, .53, .66), n.mul(scr, .35)), wear)
    c = n.mix(e, c, lin(edge))
    c = _dust(n, c, P, dust, 16.0, even=.55)                      # shoes are dusty near the ground, evenly, thicker in the creases
    peb = n.cells(n.add2(P, n.noise(P, .2, 2), .06) if hasattr(n, "add2") else P, .11, "F1", 1.0)
    fine = n.noise(P, .05, 3)
    cr = n.ramp(n.cells(n.scale(P, (1, 1, 2.2)), 1.3, "DISTANCE_TO_EDGE"), .06, .0)
    h = n.sum(n.mul(peb, -.010 * grain), n.mul(fine, .006 * grain), n.mul(cr, -.012 * creases))
    r = n.sum(.62 - .34 * polish, n.mul(n.sub(m, .5), .30), n.mul(e, .25), n.mul(scr, .12))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": r, "Specular IOR Level": .45, "Coat Weight": .55 * polish, "Coat Roughness": .16 + .2 * (1 - polish), "Coat IOR": 1.45, "Normal": n.bump(h, 1.0)})
    return n.done(p)


METAL = dict(brass=((.78, .54, .20), .26), gold=((.90, .63, .24), .22), steel=((.50, .50, .50), .30), iron=((.19, .18, .175), .42), silver=((.80, .78, .74), .20), copper=((.72, .36, .22), .30), blued=((.035, .040, .055), .28), bronze=((.42, .27, .13), .38))


def hide(color="#b08a5a", smoke=.5, dirt=.45, dust=.1, nap=.6, crumple=.55, name="hide"):
    """brain-tanned, smoked skin: soft nap instead of grain, cloudy colour, darker and greasy where hands and body rub it"""
    n = Net(name)
    P = n.attr("x0")
    big, mid, fine = n.noise(P, 13.0, 3, .55), n.noise(P, 3.2, 4, .6), n.noise(P, .09, 3, .7)
    k = n.sum(1.0, n.mul(n.sub(big, .5), .75 * smoke), n.mul(n.sub(mid, .5), .40 * smoke), n.mul(n.sub(fine, .5), .36 * nap))
    c = n.node("VectorMath", {0: lin(color), 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    dark = tuple(x * f for x, f in zip(lin(color), (.34, .27, .20)))
    c = n.mix(n.mul(n.ramp(n.noise(P, 7.0, 5, .62), .55, .74), dirt), c, dark)                 # stains
    pt = _point(n)
    c = n.mix(n.mul(n.ramp(pt, .50, .42), .55), c, dark)
    c = n.mix(n.mul(n.ramp(pt, .53, .66), .30), c, tuple(min(1, x * 1.5 + .05) for x in lin(color)))
    c = _dust(n, c, P, dust)
    h = n.sum(n.mul(fine, .010 * nap), n.mul(n.noise(P, .45, 3), .016), _crumple(n, P, crumple))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .93, "Specular IOR Level": .18, "Sheen Weight": .30, "Sheen Roughness": .5, "Sheen Tint": tuple(min(1, x * 1.8 + .10) for x in lin(color)), "Normal": n.bump(h, 1.0)})
    return n.done(p)


def beads(pic, w=42, h=168, size=.165, lane=9, gloss=.7, name="beads"):
    """small glass beads sewn in lanes. The attribute "bead" holds cm across and cm along a strip; pic: picture of pattern.beadwork, one pixel for every bead, repeats along the strip"""
    import os
    n = Net(name)
    u, v, _ = n.split(n.attr("bead"))
    im = bpy.data.images.load(os.path.abspath(pic), check_existing=True)
    t = n.node("TexImage", {"Vector": n.join(n.add(n.mul(u, 1 / (w * size)), .5), n.mul(v, 1 / (h * size)), 0.0)}, image=im, interpolation="Closest", extension="REPEAT")
    a, b = n.mul(u, 1 / size), n.mul(v, 1 / size)
    fx, fy = n.sub(n.mul(n.math("FRACT", a), 2.0), 1.0), n.sub(n.mul(n.math("FRACT", b), 2.0), 1.0)
    r = lambda f, k: n.math("SQRT", n.math("MAXIMUM", n.sub(1.0, n.math("POWER", n.math("ABSOLUTE", f), k)), 0.0))
    bead = n.mul(r(fx, 2.4), r(fy, 3.4))
    ln = n.math("POWER", n.math("ABSOLUTE", n.math("SINE", n.mul(v, 3.14159 / (lane * size)))), .35)
    wn = n.node("TexWhiteNoise", {"Vector": n.join(n.math("FLOOR", a), n.math("FLOOR", b), 0.0)}, noise_dimensions="3D").outputs[0]
    k = n.mul(n.add(.78, n.mul(wn, .40)), n.add(.35, n.mul(n.ramp(bead, .15, .55), .65)))
    c = n.node("VectorMath", {0: t.outputs["Color"], 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    c = n.mix(n.mul(n.ramp(ln, .55, .25), .55), c, (.03, .022, .015))
    y = n.sum(n.mul(bead, .055), n.mul(ln, .05), n.mul(wn, .010))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .42 - .25 * gloss, "Specular IOR Level": .55, "Coat Weight": .25 * gloss, "Coat Roughness": .12, "Normal": n.bump(y, 1.0)})
    return n.done(p)


def bone(color="#e6dcc4", polish=.55, age=.4, name="bone"):
    """bone, horn core, shell and porcelain: slightly see-through, with fine dark pores"""
    n = Net(name)
    P = n.attr("x0")
    k = n.sum(1.0, n.mul(n.sub(n.noise(P, 1.2, 4, .6), .5), .45 * age), n.mul(n.sub(n.noise(P, .12, 2), .5), .25 * age))
    c = n.node("VectorMath", {0: lin(color), 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    c = n.mix(n.mul(n.ramp(_point(n), .49, .42), .75), c, (.10, .055, .02))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .60 - .35 * polish, "Subsurface Weight": .15, "Subsurface Radius": (.02, .012, .006), "Specular IOR Level": .5, "Normal": n.bump(n.mul(n.noise(P, .10, 3), .006), .6)})
    return n.done(p)


def metal(kind="brass", rough=None, tarnish=.35, scratch=.4, dirt=.35, name="metal", hammer=0.0):
    n = Net(kind)
    P = n.attr("x0")
    (r0, g0, b0), ro = METAL[kind]
    ro = ro if rough is None else rough
    m = n.noise(P, .5, 5, .65)
    pt = _point(n)
    c = n.mix(n.mul(n.ramp(m, .35, .75), tarnish), (r0, g0, b0), (r0 * .42, g0 * .34, b0 * .26))
    hol = n.mul(n.ramp(pt, .495, .40), dirt)
    c = n.mix(hol, c, (.02, .016, .012))
    sc = n.ramp(n.noise(n.scale(P, (1, .10, 1)), .035, 2, .6), .60, .74)
    r = n.sum(ro, n.mul(n.sub(m, .45), .35), n.mul(sc, .14 * scratch), n.mul(hol, .35))
    h = n.sum(n.mul(sc, -.002 * scratch), n.mul(n.noise(P, .12, 2), .0025))
    if hammer:
        h = n.add(h, n.mul(n.cells(P, .8, "SMOOTH_F1", 1.0, .6), .05 * hammer))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Metallic": n.sub(1.0, n.mul(hol, .7)), "Roughness": r, "Normal": n.bump(h, 1.0)})
    return n.done(p)


def lace(kind="gold", size=.12, name="lace"):
    """woven metal thread: braid, epaulettes, bullion"""
    n = Net("lace " + kind)
    U = n.attr("uvw")
    P = n.attr("x0")
    (r0, g0, b0), _ = METAL[kind]
    x, y, z = n.split(U)
    a = n.math("SINE", n.mul(n.add(x, y), 6.2832 / size / 1.41))
    b = n.math("SINE", n.mul(n.sub(x, y), 6.2832 / size / 1.41))
    w = n.math("MAXIMUM", a, b)
    k = n.add(.62, n.mul(w, .38))
    c = n.node("VectorMath", {0: (r0, g0, b0), 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    c = n.mix(n.mul(n.ramp(n.noise(P, .8, 4), .4, .8), .4), c, (r0 * .35, g0 * .28, b0 * .2))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Metallic": .85, "Roughness": .42, "Normal": n.bump(n.mul(w, .018), 1.0)})
    return n.done(p)


def tress(color="#0f0d0c", shine=.55, name="tress", vary=.35):
    """locks of hair made as mesh (plaits)"""
    n = Net(name)
    P = n.attr("x0")
    k = n.add(1 - vary / 2, n.mul(n.noise(P, .10, 3, .6), vary))
    c = n.node("VectorMath", {0: lin(color), 1: n.join(k, k, k)}, operation="MULTIPLY").outputs[0]
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": .52 - .25 * shine, "Specular IOR Level": .55, "Coat Weight": .15, "Coat Roughness": .3, "Normal": n.bump(n.mul(n.noise(P, .05, 3), .004), .7)})
    return n.done(p)


def wood(color="#5a3420", dark="#24130a", polish=.45, grain=1.0, axis=(8.0, 1.0, 8.0), name="wood"):
    n = Net(name)
    P = n.attr("x0")
    Q = n.scale(P, tuple(1.0 / a if False else x for a, x in zip(axis, (.06, 1.0, 1.0))))
    v = n.noise(Q, 1.1, 6, .62, 1.2)
    fine = n.noise(n.scale(P, (.02, 1, 1)), .07, 3, .6)
    c = n.mix(n.ramp(v, .30, .72), lin(dark), lin(color))
    c = n.mix(n.mul(n.ramp(fine, .55, .75), .45 * grain), c, lin(dark))
    pt = _point(n)
    c = n.mix(n.mul(n.ramp(pt, .53, .65), .35), c, tuple(min(1, x * 1.9) for x in lin(color)))
    c = n.mix(n.mul(n.ramp(pt, .49, .40), .6), c, (.01, .007, .005))
    r = n.add(.52 - .25 * polish, n.mul(n.sub(fine, .5), .25))
    p = n.node("BsdfPrincipled", {"Base Color": c, "Roughness": r, "Coat Weight": .4 * polish, "Coat Roughness": .22, "Normal": n.bump(n.mul(fine, -.006 * grain), 1.0)})
    return n.done(p)


def skin(tone="#c08f72", **k):
    """bare hands, arms, feet: the same skin as the face"""
    return stuff.skin(tone, **k)


def clay(color="#b5aea4", name="clay"):
    n = Net(name)
    p = n.node("BsdfPrincipled", {"Base Color": lin(color), "Roughness": .65, "Specular IOR Level": .3})
    return n.done(p)
