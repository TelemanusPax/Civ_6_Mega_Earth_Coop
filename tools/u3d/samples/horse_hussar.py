"""Bay warmblood with the full kit of a hussar: bridle with crossed straps, shabraque with vandyked border over sheepskin and holsters, valise, breast strap, crupper"""
from kit.horse import *

WHITE, RED, BLACK = "#e6e0d2", "#a8202a", "#1f2026"


def build(rider=0):
    h = horse("Hussar horse", "warmblood", "bay", face="star", legs="HL:half", mane="loose", tail="banged")
    lt = h.leather = hide("#2a1a12", "#8a7350", wear=.35)
    h.bridle(lt, "brass", "curb", cross=True, bosses="brow cheek", halter=None, reins="hand" if rider else "neck")
    h.saddle("hussar", girth=dict(x=1.4, w=.42), stirrup=False)
    h.holsters(cap="leather #2a1a12")
    # shabraque: long points behind, round in front, red teeth on a white band
    h.cloth([(-4.3, 0), (3.1, 0)], None, fabric("#23284a", "wool", border=[(0, .10, RED), (.10, .16, WHITE)], teeth=(.16, .34, .42, WHITE), dirt=.25), .06,
            hem_z=[(0, 6.7), (.10, 7.5), (.26, 8.9), (.45, 9.6), (.8, 9.3), (1, 9.7)], corner=(0, 1.3), lean=[(0, -1.3), (.2, -.6), (.45, 0), (1, 0)], folds=.06, wave=1.9, nu=52, nv=30)
    h.sheepskin((-1.95, 2.3), [(0, 11.2), (.2, 10.7), (.8, 10.7), (1, 11.2)], "#2b2624", 700, teeth=RED)
    h.roll(-2.4, 4.2, .46, "wool #2d3b5c", "flat", straps=3, lace="wool " + WHITE)
    h.belt((-.1, 0, 10.4), (1, 0, 0), .34, .05, lt, .20, "girth")
    h.breast(mat=lt, ornament=heart(.34, "brass"))
    h.crupper(mat=lt, start=(-3.6, 0, 12.7))
    h.stirrups("iron", hang=None if rider else 2.8)
    h.show.update(ground="grass", view=(-55, 8))
    return h
