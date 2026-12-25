"""the final pictures of a man on one sheet, to look at them at once: python contact.py usa [names] -> build/u3d/look/sheet_usa.png"""
import os, sys
from PIL import Image
LOOK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "build", "u3d", "look")
L = os.path.join(LOOK, "fi_%s_%s.png")
for n in sys.argv[1:]:
    A = [Image.open(L % (n, k)).convert("RGB") for k in ("front", "side", "back")]
    B = [Image.open(L % (n, k)).convert("RGB") for k in ("face", "hands", "feet", "heels", "waist")]
    h = 1000
    A = [i.resize((int(i.width * h / i.height), h), Image.LANCZOS) for i in A]
    w = sum(i.width for i in A)
    s = w // 5
    c = Image.new("RGB", (w, h + s))
    x = 0
    for i in A:
        c.paste(i, (x, 0)); x += i.width
    for j, i in enumerate(B):
        c.paste(i.resize((s, s), Image.LANCZOS), (j * s, h))
    c.save(os.path.join(LOOK, "sheet_%s.png" % n))
    print(n, c.size)
