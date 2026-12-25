"""Field dress 1940-1975 and special forces: whole men from kit/wear_field.py.
python look.py samples/wear_field.py --arg who="french para,green beret,spetsnaz" --views 20:4 --size 1600x700"""
from kit.soldier import *
from kit import wear_field as W

SHOW = dict(ground="grass")


def build(who="french para,green beret,spetsnaz,dac cong", anim="idle", gap="8", ground="grass", gear="1"):
    out = []
    for i, n in enumerate(who.split(",")):
        s = W.soldier(n, man=dict(variant=i), at=(0, -float(gap) * i, 0), **({} if int(gear) else dict(gear=False, weapon=False)))
        out.append(s.done(ground, anim=anim))
        print("%-18s %d triangles" % (n, sum(len(p.lv) - 2 * (len(p.fs) - 1) for p in s.parts.values())))
    return out
