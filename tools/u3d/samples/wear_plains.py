"""outfits of kit/wear_plains.py: --arg what=lakota|comanche|tlingit|frontier or names divided by | ; --arg seed=1 other persons and colours; --arg arms=0 without hat and weapon"""
import traceback
import kit.wear_plains as W


def build(what="lakota", seed="0", arms="1", gap="7", ragged="0"):
    who = dict(frontier=("american", "french")).get(what, (what,))
    L = [n for n in W.names() if W.SETS[n]["who"] in who] or what.split("|")
    out, g = [], float(gap)
    for i, n in enumerate(L):
        try:
            s = W.man(n, seed=int(seed), ragged=float(ragged), arms=arms == "1", at=(0, (len(L) - 1) * g / 2 - i * g, 0))
            out.append(s.done("none"))
            print("OK", n, len(s.parts), "parts,", sum(len(p.lv) - 2 * len(p.fs) for p in s.parts.values()) // 1000, "k triangles")
        except Exception:
            print("ERROR in", n, "\n" + "\n".join(traceback.format_exc().splitlines()[-5:]))
    return out


SHOW = dict(ground="none")
