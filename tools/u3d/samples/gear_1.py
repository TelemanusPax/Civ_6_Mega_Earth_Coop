"""British fusilier of 1808: complete Napoleonic set, one thing more"""
from kit.soldier import *
from kit import gear, wear_line as W


def build():
    s = Soldier("Fusilier", "line", "English", variant=3)
    W.trousers(s, "grey")
    W.stock(s)
    W.coatee(s, "madder", "blue", shoulder="strap", lace=dict(m="white", kind="square", length=(9, 6.5), pairs=True))
    gear.wear(s, "napoleonic british", wear=.5)
    gear.hang(s, "powder flask", 62, 7.1, kind="copper", bones="left")
    s.shoes("ankle boot")
    s.hat("shako stovepipe")
    s.weapon("brown bess")
    return s.done("grass")
