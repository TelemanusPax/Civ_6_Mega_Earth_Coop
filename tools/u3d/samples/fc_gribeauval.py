"""FRANCE_FC Grande Batterie: Gribeauval 12-pounder of 1765 as it stood at Austerlitz and Wagram."""
from kit.gun import *


def build():
    olive = painted("#53562f", wear=.6, fade=.25)
    b = barrel("french", 211, 12.1, bronze("#a8824c", patina=.06, tarnish=.3))
    b.relief(cypher("N"), 40, size=19, h=.6)
    b.relief(ribbon("LA FURIEUSE", 3.4), 160, size=6.5, h=.45, up="fwd")
    b.relief(writing("STRASBOVRG 1807"), 2.6, angle=62, size=2.2, h=.18, up="top")
    C = field_carriage(b, "bracket", axis=112, x=2, trail=250, wheel_=dict(d=152, spokes=14, wood=olive), track=150, wood=olive, travel=48)
    return field_gun("Gribeauval", b, C, elev=3)
