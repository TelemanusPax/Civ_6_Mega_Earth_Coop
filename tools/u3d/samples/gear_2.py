"""Morgan's rifleman, 1777: the hunter set with fringe and blanket roll"""
from kit.soldier import *
from kit import gear, wear_line as W


def build():
    s = Soldier("Rifleman", "hunter", "English", variant=6, beard="stubble")
    W.trousers(s, "buff", cut="tight")
    W.huntingshirt(s, "linen #8f7a55")
    gear.wear(s, "hunter", wear=.6, fringe=8, roll="#6d6a5e", hatchet=True)
    s.shoes("woodland moccasin")
    s.hat("round hat")
    s.weapon("kentucky")
    return s.done("dry")
