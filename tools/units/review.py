"""All chosen pictures with the unit they stand for, to check them by eye: review.py [CIV...] -> build/units/boards/r_<n>.jpg"""
import json, os, sys, textwrap
from PIL import Image, ImageDraw, ImageFont
from find import THUMBS
from board import BOARDS
from read_units import units
p = json.load(open('picks.json', encoding='utf-8'))
l = [u for u in units() if u.civ + '_' + u.slot in p and (len(sys.argv) < 2 or u.civ in sys.argv[1:])]
f = ImageFont.truetype("arialbd.ttf", 12); C, R, W, H = 12, 8, 124, 112
miss = 0
for n in range(0, len(l), C * R):
    part = l[n:n + C * R]; im = Image.new("RGB", (C * W, -(-len(part) // C) * (H + 30)), "#1c1c1c"); d = ImageDraw.Draw(im)
    for i, u in enumerate(part):
        x, y = i % C * W, i // C * (H + 30); k = p[u.civ + '_' + u.slot]
        try:
            t = Image.open(os.path.join(THUMBS, k["file"])).convert("RGB"); t.thumbnail((W - 4, H)); im.paste(t, (x + 2, y + 29))
        except Exception: miss += 1; print("no thumb", u.civ, u.slot)
        d.text((x + 2, y), "%s %s%s" % (u.civ[:9], u.slot, "*" if u.special else "~" if "stand" in k else ""), "#ffd76a", f); d.text((x + 2, y + 14), u.name[:19], "#fff", f)
    im.save(os.path.join(BOARDS, "r_%d.jpg" % (n // (C * R))), quality=82)
print(len(l), miss)
