"""PERSIA_FC, gun only: bronze one-pounder of the Zamburakchi corps on the swivel of a camel saddle. The unit sets saddle() on the camel's back and gun() on the bone that aims."""
from kit.gun import *

SEAT = V(31, 0, 13.4)                                           # where the fork stands on the saddle, cm
FORK = 19.0


def gun():
    """gun and fork in cm, the trunnions at the origin, the foot of the fork at z = -FORK"""
    b = barrel("ottoman", 76, 4.4, bronze("#a1773f", patina=.12, tarnish=.5, polish=.6), walls=(1.5, 1.42, 1.38, 1.26, 1.22, 1.06), muzzle=1.42, trunnion=.47, trun_d=4.2, trun_l=4.4, base=(.5, .16), vent="pan",
               rings=[(.075, "ring", .26, .1), (.27, "astragal", .5, .13), (.40, "ring", .2, .07), (.56, "astragal", .5, .13), (.70, "ring", .2, .07), (.86, "double", .5, .1)])
    b.relief(lion_and_sun(), 14.4, size=8.2, h=.32, up="fwd")
    b.band(vine(), 26.6, 0, 5.0, .2, gap=0)
    b.band(palmette(), 48, 0, 5.4, .22)
    b.relief(arabic("یا علی مدد"), 60, size=5.2, h=.22, up="fwd")
    return b.part() + swivel(b, FORK, tiller=0)


def build(stand=True):
    p = camel_saddle().move(0, 0, 100) + gun().rot("y", -4).move(SEAT + (0, 0, 100 + FORK))
    if stand:                                                   # wooden rack, only to show the piece
        p = p + turned([(-46, 24), (46, 24)], 28, AGED, "x", 1, caps=True).move(0, 0, 73)
        p = p + join([beam((x, s * 20, 62), (x + k * 8, s * 46, 1), 8, 8, AGED, .6) for x, k in ((-34, -1), (34, 1)) for s in (1, -1)]) + join([beam((x, -38, 22), (x, 38, 22), 5, 7, AGED, .5) for x in (-39, 39)])
    return [units(p)]


SHOW = dict(ground="sand")
