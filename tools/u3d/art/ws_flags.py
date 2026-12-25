"""Naval ensigns for the warships (kit/warship.py: ship.ensign("ws_us48.png", ...)). Run: python ws_flags.py"""
import math, os
from PIL import Image, ImageDraw
HERE = os.path.dirname(os.path.abspath(__file__))
S = 3                                                           # drawn three times larger, then reduced
R, W, B, N, K, Y, G = "#b3202a", "#e9e6da", "#1f3a7a", "#1d2a55", "#1a1a1c", "#e0b030", "#1f6b43"


def flag(name, w, h, paint):
    im = Image.new("RGB", (w * S, h * S), W)
    paint(ImageDraw.Draw(im), w * S, h * S, im)
    im.resize((w, h), Image.LANCZOS).save(os.path.join(HERE, "ws_%s.png" % name))


def bars(cols, vertical=False, shares=None):
    def f(d, w, h, im):
        t, s = 0, shares or [1] * len(cols)
        for c, k in zip(cols, s):
            a, b = t / sum(s), (t + k) / sum(s)
            d.rectangle([a * w, 0, b * w, h] if vertical else [0, a * h, w, b * h], fill=c)
            t += k
    return f


def star(d, x, y, r, c, a0=-90, n=5, inner=.382):
    d.polygon([(x + math.cos(math.radians(a0 + 180 / n * i)) * r * (1 if i % 2 == 0 else inner), y + math.sin(math.radians(a0 + 180 / n * i)) * r * (1 if i % 2 == 0 else inner)) for i in range(2 * n)], fill=c)


def union(d, x, y, w, h):
    """British union flag in a box"""
    im = Image.new("RGB", (int(w), int(h)), B)
    e = ImageDraw.Draw(im)
    for a, b, k in (((0, 0), (w, h), 1), ((0, h), (w, 0), -1)):
        e.line([a, b], fill=W, width=int(h * .20))
    for a, b, o in (((0, 0), (w / 2, h / 2), (0, 1)), ((w, h), (w / 2, h / 2), (0, -1)), ((0, h), (w / 2, h / 2), (1, 0)), ((w, 0), (w / 2, h / 2), (-1, 0))):
        o = (o[0] * h * .035, o[1] * h * .035)
        e.line([(a[0] + o[0], a[1] + o[1]), (b[0] + o[0], b[1] + o[1])], fill=R, width=int(h * .068))
    e.rectangle([w / 2 - h / 6, 0, w / 2 + h / 6, h], fill=W), e.rectangle([0, h / 3, w, h * 2 / 3], fill=W)
    e.rectangle([w / 2 - h / 10, 0, w / 2 + h / 10, h], fill=R), e.rectangle([0, h * .4, w, h * .6], fill=R)
    d._image.paste(im, (int(x), int(y)))


def british(field, cross=False):
    def f(d, w, h, im):
        d._image = im
        d.rectangle([0, 0, w, h], fill=field)
        if cross:
            d.rectangle([w / 2 - h * .067, 0, w / 2 + h * .067, h], fill=R), d.rectangle([0, h * .433, w, h * .567], fill=R)
        union(d, 0, 0, w / 2 - (h * .067 if cross else 0), h / 2 - (h * .067 if cross else 0))
    return f


def usa(rows):
    """rows: number of stars in every row"""
    def f(d, w, h, im):
        for i in range(13):
            d.rectangle([0, i * h / 13, w, (i + 1) * h / 13], fill=R if i % 2 == 0 else W)
        cw, ch = w * .4, h * 7 / 13
        d.rectangle([0, 0, cw, ch], fill="#26305c")
        m = max(rows)
        for i, n in enumerate(rows):
            for j in range(n):
                star(d, cw * ((j + 1) / (n + 1) if len(set(rows)) == 1 else (j + .5 + (m - n) * .5) / m), ch * (i + .5) / len(rows) * .96 + ch * .02, h * .024 * (1.25 if sum(rows) < 40 else 1), W)
    return f


def cross(field, c, off=.5, t=.14, edge=None, te=.24):
    def f(d, w, h, im):
        d.rectangle([0, 0, w, h], fill=field)
        for k, q in ((edge, te), (c, t)):
            if k:
                d.rectangle([w * off - h * q / 2, 0, w * off + h * q / 2, h], fill=k), d.rectangle([0, h / 2 - h * q / 2, w, h / 2 + h * q / 2], fill=k)
    return f


def andrew(d, w, h, im):
    d.line([(0, 0), (w, h)], fill="#2a4f9a", width=int(h * .13)), d.line([(0, h), (w, 0)], fill="#2a4f9a", width=int(h * .13))


def soviet(d, w, h, im):
    d.rectangle([0, h * .82, w, h], fill="#3f7fb8")
    star(d, w * .27, h * .41, h * .26, R)
    d.arc([w * .60, h * .20, w * .84, h * .62], -60, 150, fill=R, width=int(h * .05)), d.line([(w * .62, h * .62), (w * .80, h * .30)], fill=R, width=int(h * .05)), d.line([(w * .74, h * .22), (w * .86, h * .36)], fill=R, width=int(h * .07))


def japan(d, w, h, im):
    c = (w * .43, h * .5)
    for i in range(16):
        a, b = [math.radians(i * 22.5 + q) for q in (-5.6, 5.6)]
        d.polygon([c, (c[0] + math.cos(a) * w * 2, c[1] + math.sin(a) * w * 2), (c[0] + math.cos(b) * w * 2, c[1] + math.sin(b) * w * 2)], fill=R)
    r = h * .25
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=R)


def ottoman(d, w, h, im):
    d.rectangle([0, 0, w, h], fill=R)
    r, x, y = h * .25, w * .40, h * .5
    d.ellipse([x - r, y - r, x + r, y + r], fill=W), d.ellipse([x - r * .72 + r * .30, y - r * .8, x + r * .88 + r * .30, y + r * .8], fill=R)
    star(d, x + r * 1.18, y, r * .42, W, 180)


def german(d, w, h, im):
    x, y, t = w * .43, h * .5, h * .035
    for a, b in ((K, h * .055), (W, h * .040), (K, h * .024)):
        d.rectangle([x - b, 0, x + b, h], fill=a), d.rectangle([0, y - b, w, y + b], fill=a)
    r = h * .19
    d.ellipse([x - r, y - r, x + r, y + r], fill=W, outline=K, width=int(h * .014))
    d.polygon([(x - r * .1, y - r * .72), (x + r * .1, y - r * .72), (x + r * .22, y - r * .3), (x + r * .72, y - r * .5), (x + r * .55, y + r * .15), (x + r * .25, y + r * .1), (x + r * .16, y + r * .5), (x, y + r * .8), (x - r * .16, y + r * .5), (x - r * .25, y + r * .1), (x - r * .55, y + r * .15), (x - r * .72, y - r * .5), (x - r * .22, y - r * .3)], fill=K)
    for i, c in enumerate((K, W, R)):
        d.rectangle([0, i * h * .14, x - h * .055, (i + 1) * h * .14], fill=c)
    q = h * .10
    d.line([(q * 1.9, h * .21 - q), (q * 1.9, h * .21 + q)], fill=K, width=int(q * .7)), d.line([(q * .9, h * .21), (q * 2.9, h * .21)], fill=K, width=int(q * .7))


def austria(d, w, h, im):
    for i, c in enumerate((R, W, R)):
        d.rectangle([0, i * h / 3, w, (i + 1) * h / 3], fill=c)
    x, y, r = w * .33, h * .5, h * .17
    d.polygon([(x - r, y - r), (x + r, y - r), (x + r, y + r * .3), (x, y + r * 1.25), (x - r, y + r * .3)], fill=R, outline=Y, width=int(h * .012))
    d.rectangle([x - r, y - r * .3, x + r, y + r * .3], fill=W), d.polygon([(x - r * .8, y - r * 1.05), (x - r * .9, y - r * 1.7), (x, y - r * 1.9), (x + r * .9, y - r * 1.7), (x + r * .8, y - r * 1.05)], fill=Y)


def badge(base, x, y, r, field=None, c=Y, arms=True):
    """a simple coat of arms on another flag"""
    def f(d, w, h, im):
        base(d, w, h, im)
        X, Y_, q = w * x, h * y, h * r
        d.polygon([(X - q, Y_ - q), (X + q, Y_ - q), (X + q, Y_ + q * .4), (X, Y_ + q * 1.3), (X - q, Y_ + q * .4)], fill=field or R, outline=c, width=int(h * .015))
        if arms:
            d.rectangle([X - q * .15, Y_ - q, X + q * .15, Y_ + q], fill=W), d.rectangle([X - q, Y_ - q * .2, X + q, Y_ + q * .1], fill=W)
        d.polygon([(X - q * .7, Y_ - q * 1.1), (X - q * .8, Y_ - q * 1.7), (X, Y_ - q * 1.9), (X + q * .8, Y_ - q * 1.7), (X + q * .7, Y_ - q * 1.1)], fill=c)
    return f


def brazil(d, w, h, im):
    d.rectangle([0, 0, w, h], fill="#1f7a3d")
    d.polygon([(w * .08, h * .5), (w * .5, h * .1), (w * .92, h * .5), (w * .5, h * .9)], fill="#e6c12e")
    d.ellipse([w * .5 - h * .24, h * .26, w * .5 + h * .24, h * .74], fill="#22397a")
    d.arc([w * .5 - h * .40, h * .42, w * .5 + h * .34, h * 1.16], 235, 312, fill=W, width=int(h * .04))


def chile(d, w, h, im):
    d.rectangle([0, h / 2, w, h], fill=R), d.rectangle([0, 0, h / 2, h / 2], fill="#23418f"), star(d, h / 4, h / 4, h * .14, W)


def qing(d, w, h, im):
    d.rectangle([0, 0, w, h], fill="#e2b23a")
    p = [(w * (.12 + .72 * t), h * (.52 + .22 * math.sin(t * 9.5))) for t in [i / 40 for i in range(41)]]
    d.line(p, fill="#2f6a5a", width=int(h * .10), joint="curve")
    for i in range(3, 40, 6):
        x, y = p[i]
        d.line([(x, y), (x - h * .04, y + h * .15)], fill="#2f6a5a", width=int(h * .03)), d.line([(x, y), (x + h * .07, y - h * .11)], fill=R, width=int(h * .02))
    x, y = p[0]
    d.ellipse([x - h * .09, y - h * .13, x + h * .13, y + h * .08], fill="#2f6a5a"), d.ellipse([w * .05, h * .16, w * .05 + h * .14, h * .30], fill=R)


FLAGS = dict(white_ensign=(600, 300, british(W, True)), red_ensign=(600, 300, british(R)), blue_ensign=(600, 300, british("#1d2f66")), us34=(570, 300, usa([7, 7, 6, 7, 7])), us48=(570, 300, usa([8] * 6)), us50=(570, 300, usa([6, 5, 6, 5, 6, 5, 6, 5, 6])),
             france=(450, 300, bars([B, W, R], True, (30, 33, 37))), italy=(450, 300, badge(bars([G, W, R], True), .5, .5, .13)), netherlands=(450, 300, bars([R, W, "#23418f"])), spain=(450, 300, badge(bars([R, Y, R], shares=(1, 2, 1)), .36, .5, .11)),
             russia=(450, 300, andrew), soviet=(450, 300, soviet), japan=(450, 300, japan), ottoman=(450, 300, ottoman), german=(500, 300, german), germany=(500, 300, bars([K, R, Y])), austria=(450, 300, austria), sweden=(480, 300, cross("#2a5f9e", Y, .37, .2)), denmark=(400, 300, cross(R, W, .4, .15)),
             brazil=(430, 300, brazil), chile=(450, 300, chile), peru=(450, 300, bars([R, W, R], True)), argentina=(480, 300, bars(["#79acd6", W, "#79acd6"])), greece=(450, 300, cross("#2a5f9e", W, .5, .2)), qing=(450, 300, qing), mexico=(520, 300, bars([G, W, R], True)), portugal=(450, 300, bars(["#23418f", W], True)))
if __name__ == "__main__":
    for k, v in FLAGS.items():
        flag(k, *v)
    print(len(FLAGS), "flags")
