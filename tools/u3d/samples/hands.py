"""Contact sheet of hands. Rows from the top: poses and people, gloves, hands holding weapons in the game's animations.
python look.py samples/hands.py --views=0:0 --size 1600x1250   (--arg rows=hold shows one row, --arg cells=2,3 some of it)"""
import numpy as np
from kit.core import *
from kit import limbs, blade, firearm
from kit.figure import Figure
from kit.skin import Body

# pose, options of limbs.hands(), angles to look from
FREE = [("open", dict(age=.2), (0, 150)), ("relaxed", dict(age=1.0, skin="skin #8a5a3c"), (0, 120)), ("fist", dict(age=.5, skin="skin #a87550"), (-20, 110)), ("point", dict(skin="skin #5a3826", muscle=.9), (20, 200)),
        ("relaxed", dict(female=1.0, skin="skin #d9a988", nail_len=.3, ring="gold"), (0, 150)), ("flat", dict(skin="skin #c79468", paint=dict(on="tips", color="#6a2413"), ring=dict(finger="index", stone="jade", material="silver")), (0, 170))]
WORN = [("open", dict(gloves="leather #4a3020"), (0, 150)), ("relaxed", dict(gloves="cotton #ece8de", style="dress"), (0, 140)), ("rod", dict(gloves="leather #cdb98c wear=.5", style="gauntlet"), (0, 110)), ("relaxed", dict(gloves="mail", style="mail"), (0, 140)),
        ("rod", dict(gloves="wool #5a5648", style="mitten"), (0, 120)), ("hook", dict(gloves="leather #2a221c", fingerless=True), (0, 150))]
# rig, animation, frame, hand, thing, how or point, turn of the man, options
DRAGOON = dict(age=.8)
HOLD = [("Musketman_ArmorA", "Musketman_IdleA", 0, "R", "brown bess", None, -20, {}), ("Musketman_ArmorA", "Musketman_Shoot", 0, "R", "brown bess", None, 60, {}), ("Musketman_ArmorA", "Musketman_Shoot", 0, "L", "brown bess", None, -35, {}),
        ("Redcoat_ArmorA", "Redcoat_AttackA", 0, "R", "charleville", "WeaponSecondary", 60, dict(gloves="cotton #ece8de", style="dress")), ("Infantry_ArmorA", "Infantry_ShootAndReload", 0, "R", "springfield 1903", None, 60, dict(gloves="leather #6a4a2c", style="work")),
        ("Samurai_ArmorA", "Samurai_AttackA", 20, "R", "katana", "sword", 30, dict(skin="skin #c09068", anims=[("Samurai_AttackA", 20)])), ("Cossack_ArmorA", "Cavalry_AttackA", 0, "R", "light dragoon carbine", None, 60, DRAGOON),
        ("Archer_Armor_02", "Archer_StandingIdleA", 0, "L", "longbow", "bow", 150, dict(skin="skin #6b442c"))]


class Still(Figure):
    """a figure whose animation starts at a chosen frame"""
    frame = 0

    def play(self, anim, start=0, name=None):
        return super().play(anim, start - self.frame, name)


def free(items, z, dy, out):
    y = 0
    for pose, opt, angles in items:
        h = limbs.Hand()
        p = limbs.hands(side="L", grip=None if pose == "open" else limbs.Pose(pose), **opt)
        p = p.bend(lambda v: (v - h.H[:3, 3]) @ h.H[:3, :3]).xf(np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float))
        for a in angles:
            out.append(p.rot("z", a).move(0, y, z))
            y += dy


def arms(rig):
    """only the forearms of a man"""
    p = Body(J=None if rig == limbs.RIG else {b: m[:3, 3] for b, m in limbs.bones(rig).items()}, feet=False).part
    w = sum(p.w[s + b] for s in "LR" for b in ("ForearmTwist01", "ForearmTwist02", "Hand"))
    return p.keep(np.minimum.reduceat(w[p.lv], p.fs[:-1]) > .3)


def trim(p, inside):
    return p.keep(np.minimum.reduceat(inside(p.v)[p.lv].astype(int), p.fs[:-1]) > 0)


def thing(name):
    try:
        return firearm.make(name)
    except KeyError:
        return blade.make(name)


def build(rows="free,worn,hold", cells="", **kw):
    out, rows = [], rows.split(",")
    if "free" in rows:
        free(FREE, 0, 1.75, out)
    if "worn" in rows:
        free(WORN, -3.3, 1.75, out)
    if "hold" in rows:
        pick = [int(x) for x in cells.split(",")] if cells else range(len(HOLD))
        for i, k in enumerate(pick):
            rig, anim, frame, side, what, how, turn, opt = HOLD[k]
            f = Still("Hold%d" % k, rig)
            f.frame = frame
            f.add(arms(rig).mat(opt.get("skin", limbs.SKIN)), "arms")
            limbs.hold(f, thing(what), **(dict(how=how) if how in blade.HOLDS else dict(point=how or "WeaponPrimary")), **opt)
            W = limbs.posed(rig, anim, frame)
            at = W[side + "Hand"] @ (.6, 0, 0, 1)
            b, m = f.point(blade.HOLDS[how][0] if how in blade.HOLDS else how or "WeaponPrimary")
            near = (f.bone(b) @ np.linalg.inv(W[b]) @ at)[:3]    # only what is close to this hand is shown
            f.parts["weapon"] = trim(f.parts["weapon"], lambda v: np.linalg.norm(v - near, axis=1) < 2.3)
            for k_ in ("arms", "hands"):
                f.parts[k_] = trim(f.parts[k_], lambda v: v[:, 1] * (1 if side == "L" else -1) > 0)
            f.turn, f.at = turn, np.array([0, 2.4 + 5.0 * (i % 4), -7.4 - 4.6 * (i // 4)]) - rot("z", turn) @ at[:3]
            f.show = dict(anim=anim)
            out.append(f)
    return out


SHOW = dict(ground="none")
