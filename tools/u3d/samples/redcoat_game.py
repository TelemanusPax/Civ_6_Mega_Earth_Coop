"""The game's own redcoat, to compare with."""
import extract
from kit.core import *
from kit.figure import Figure


def build():
    f = Figure("Redcoat", "Redcoat_ArmorA")
    f.add(join([Part(m["co"], m["tri"], mat="wool #8a2020").skin("Pelvis") for m in extract.unit("Redcoat_ArmorA")["meshes"]]), "coat")
    f.hold(cyl(.1, 12, axis="x").move(-4, 0, 0).mat("walnut"), "WeaponPrimary", "gun")
    return f


SHOW = dict(ground="grass", anim="Redcoat_IdleC")
