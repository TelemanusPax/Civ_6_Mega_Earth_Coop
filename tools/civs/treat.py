"""One look for all portraits: crop, warm varnish, vignette, canvas, and a frame: carved and gilt
in the showcase, plain walnut in the game.

The pictures come from three centuries: oil paintings, lithographs, photographs, court scrolls. They get the same
light, the same warmth and the same frame, so they look like one gallery. Faces are not changed.
"""
import functools
import os

import numpy as np
from PIL import Image, ImageChops, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
FRAME = os.path.join(HERE, "..", "..", "build", "art", "frame.png")
W, H = 800, 1000                    # the opening of the frame
AT = (220, 220)                     # where it is in the frame's picture
# The diplomacy screen has two slim, plain frames (frame_plain_blender.py). The size of the
# opening, which is also the size of the pictures made for it (it must be divisible by 4)
SHAPES = {"tall": (868, 1084), "wide": (1560, 1084)}


@functools.lru_cache(None)
def canvas(w, h):
    """The weave of the cloth and a vignette, both as factors around 1."""
    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:h, 0:w]
    weave = np.sin(x * np.pi / 2.0) * 0.5 + np.sin(y * np.pi / 2.0) * 0.5
    noise = np.asarray(Image.fromarray((rng.random((h // 2, w // 2)) * 255).astype("uint8")).resize((w, h), Image.BICUBIC), float) / 255 - 0.5
    r = np.hypot((x / w - 0.5) / 0.72, (y / h - 0.46) / 0.78)
    vignette = 1 - 0.42 * np.clip(r - 0.35, 0, 1) ** 1.5
    return (1 + 0.012 * weave + 0.03 * noise) * vignette


def is_grey(a):
    """Photographs, engravings: hardly any color, or one color all over."""
    ycc = np.asarray(Image.fromarray(a.astype("uint8")).convert("YCbCr"), float)
    return max(ycc[..., 1].std(), ycc[..., 2].std()) < 5.5


def shape(size):
    """Which frame suits a painting of this size: the one that hides less of it."""
    return "wide" if size[0] > size[1] * 1.08 else "tall"


def crop_box(size, crop, W=W, H=H):
    """crop: middle x, middle y, height, as parts of the picture. The box stays in the picture if it can."""
    w, h = size
    cx, cy, part = crop
    bh = min(part * h, h, w * H / W)
    bw = bh * W / H
    x = min(max(cx * w - bw / 2, 0), w - bw)
    y = min(max(cy * h - bh / 2, 0), h - bh)
    return x, y, x + bw, y + bh


def treat(picture, crop=(0.5, 0.5, 1.0), strength=1.0, grey=None, size=(W, H)):
    """grey: True or False decides whether it gets the one brown tone of prints and photographs; None finds out.
    size: of the result; another shape shows more of the painting around the same middle."""
    W, H = size
    im = picture.convert("RGB")
    im = im.resize((W, H), Image.LANCZOS, box=crop_box(im.size, crop, W, H))
    a = np.asarray(im, float)
    if grey is None:
        grey = is_grey(a)
    light = a @ (0.299, 0.587, 0.114)
    lo, hi = np.percentile(light, (1.0, 99.0))
    # the same range of light for all, but never pulled apart by more than 1.6
    gain = min(1.6, 232 / max(hi - lo, 1))
    a = (a - lo) * gain + 12
    light = np.clip(a @ (0.299, 0.587, 0.114), 0, 255) / 255
    # the middle, where the face is, must stay readable: only light is added there, and what is too bright around it
    # is brought down from the top, so that dark faces on white paper do not sink into black
    middle = np.median(light[int(H * .10):int(H * .62), int(W * .25):int(W * .75)])
    gamma = np.clip(np.log(0.40) / np.log(np.clip(min(light.mean(), middle), 0.02, 0.9)), 0.72, 1.12)
    new = light ** gamma
    new = new * (1 - np.clip((new.mean() - 0.42) * 1.2, 0, 0.24) * new ** 1.5)
    if grey:
        # a painted-looking tone: dark umber, warm ochre, cream
        stops = np.array([[20, 13, 10], [92, 60, 38], [186, 143, 98], [246, 226, 190]], float)
        at = np.array([0, 0.33, 0.68, 1.0])
        a = np.stack([np.interp(new, at, stops[:, i]) for i in range(3)], -1)
    else:
        a = np.clip(a, 0, 255) * (new / np.maximum(light, 0.02))[..., None]
        varnish = np.array([1.03, 0.985, 0.86])
        a = a * (1 + (varnish - 1) * strength)
        g = a @ (0.299, 0.587, 0.114)
        a = g[..., None] + (a - g[..., None]) * 0.94
    a = a * canvas(W, H)[..., None]
    out = Image.fromarray(np.clip(a, 0, 255).astype("uint8"))
    return out.filter(ImageFilter.UnsharpMask(1.6, 60, 2))


@functools.lru_cache(None)
def frame(shape=None):
    """The heavy frame of the showcase, or one of the slim ones."""
    return Image.open(FRAME.replace(".png", "_%s.png" % shape) if shape else FRAME).convert("RGBA")


def wall(color, w, h):
    """A dark painted wall in the civilization's color, lit from above."""
    y, x = np.mgrid[0:h, 0:w]
    light = 1.0 - 0.62 * np.clip(np.hypot((x / w - 0.5) * 1.1, (y / h - 0.30)) / 0.85, 0, 1) ** 1.2
    c = np.array(color, float)
    c = c * min(1.0, 105 / max(c @ (0.299, 0.587, 0.114), 1)) + 8
    rng = np.random.default_rng(3)
    grain = np.asarray(Image.fromarray((rng.random((h // 3, w // 3)) * 255).astype("uint8")).resize((w, h), Image.BICUBIC), float) / 255 - 0.5
    return Image.fromarray(np.clip(c * light[..., None] * (1 + 0.05 * grain[..., None]), 0, 255).astype("uint8"))


def framed(portrait):
    """The portrait in its frame, on nothing. 1240 x 1440."""
    f = frame()
    out = Image.new("RGBA", f.size, (0, 0, 0, 0))
    out.paste(portrait.resize((W + 4, H + 4), Image.LANCZOS), (AT[0] - 2, AT[1] - 2))
    out.alpha_composite(f)
    return out


def hanging(shape):
    """A slim frame with its shadow, on nothing, for the diplomacy screen. Its size, that of the frame alone and that of
    the opening are what the game's script needs to hang it (the frame is in the middle of the picture)."""
    f = frame(shape)
    w, h = (f.width + 3) // 4 * 4 + 32, (f.height + 3) // 4 * 4 + 32
    at = ((w - f.width) // 2, (h - f.height) // 2)
    whole = f.getchannel("A").copy()
    ow, oh = SHAPES[shape]
    whole.paste(255, ((f.width - ow) // 2, (f.height - oh) // 2, (f.width + ow) // 2, (f.height + oh) // 2))
    shadow = Image.new("L", (w, h), 0)
    shadow.paste(whole.point(lambda a: a * 3 // 4), (at[0] + 8, at[1] + 14))
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    out.putalpha(shadow.filter(ImageFilter.GaussianBlur(12)))
    # no shadow in the opening: it would lie on the painting
    clear = Image.new("L", (w, h), 255)
    clear.paste(0, ((w - ow) // 2, (h - oh) // 2, (w + ow) // 2, (h + oh) // 2))
    out.putalpha(ImageChops.multiply(out.getchannel("A"), clear))
    out.alpha_composite(f, at)
    left, top, right, bottom = f.getbbox()
    return out, {"Width": w, "Height": h, "FrameWidth": right - left, "FrameHeight": bottom - top, "PaintingWidth": ow, "PaintingHeight": oh}


def slim(picture, shape):
    """A painting made in one of the SHAPES, in its slim frame, on nothing."""
    f = frame(shape)
    out = Image.new("RGBA", f.size, (0, 0, 0, 0))
    out.paste(picture.resize((picture.width + 4, picture.height + 4), Image.LANCZOS), ((f.width - picture.width - 4) // 2, (f.height - picture.height - 4) // 2))
    out.alpha_composite(f)
    return out
