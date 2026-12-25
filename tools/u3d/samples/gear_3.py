"""Toradar man of the Mughal army, 1650: matchlock set over a sash"""
from kit.soldier import *
from kit import gear, wear_india as wi


def build():
    s = Soldier("Banduqchi", "musket", "rajput", variant=1, beard="moustache")
    wi.churidar(s)
    wi.jama(s, "cotton #d9cfb4", hem="knee", edge="silk #8a1c1c rough=.6")
    wi.patka(s, "silk #2f5a4a rough=.65")
    gear.wear(s, "matchlock", wear=.4, style="india")
    s.shoes("curled shoe", "#7a4424")
    s.hat("turban", color="muslin #e6dcc6", style="flat")
    s.weapon("toradar")
    return s.done("dry")
