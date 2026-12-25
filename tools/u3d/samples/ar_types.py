"""Twelve guns of 1896-1945 made with modern_carriage(), to copy or to import: from samples.ar_types import m101; b, C = m101(); return modern_gun("M101", b, C).
Each function returns (barrel, carriage). See them with: python look.py samples/ar_types.py --arg kind=zis3"""
from kit.gun import *
O = "paint #5a5f43 wear=.4 dirt=.45 rough=.6"


def m101():
    """105 mm howitzer M101 (USA 1941)"""
    b = rifle(236, 10.5, [(0, 13), (40, 13), (40, 11.4), (120, 10), (120, 9.2), (228, 7.6), (228, 8.4), (236, 8.4)], O, trun=(66, -15))
    breech(b, "wedge", 36, 30, 33, back=12)
    cradle(b, "box", 4, 180, 24, 13, mat=O, straps=4)
    cylinder(b, 30, 176, 0, 17, 6.4, front="flat", rear="flat")
    return b, modern_carriage(b, "split", axis=112, track=178, L=305, elev=22, mat=O, wheel_=dict(d=98, width=22, rim=48, tread="bar", n=20), shield_=dict(kind="small", z1=158), seats=2)


def zis3():
    """76 mm divisional gun ZiS-3 (USSR 1942)"""
    G = "paint #5d6848 wear=.45 dirt=.45 rough=.6"
    b = rifle(300, 7.62, [(0, 9.6), (36, 9.6), (36, 8.2), (130, 7.0), (130, 6.2), (292, 4.6), (292, 5.4), (300, 5.4)], G, trun=(52, -11))
    breech(b, "vwedge", 32, 22, 26, back=12)
    brake(b, "double")
    cradle(b, "trough", 6, 118, 19, 20, mat=G, straps=3, nails=5)
    cylinder(b, 20, 126, 0, 13, 4.2, front="nut", rear="flat")
    return b, modern_carriage(b, "split", axis=88, track=140, L=250, elev=14, mat=G, spread=27, wheel_=dict(d=84, width=16, rim=48, tread="block", n=24, bolts=6), shield_=dict(kind="step", z1=140, lean=14), seats=1)


def krupp():
    """Krupp 7.5 cm field gun with box trail (1903)"""
    G = "paint #6b6f5c wear=.45 dirt=.45 rough=.55"
    b = rifle(225, 7.5, [(0, 11.4), (52, 11.4), (52, 9.6), (120, 8.6), (120, 7.4), (217, 5.8), (217, 6.8), (225, 6.8)], "steel dirt=.5 rough=.45", trun=(100, -14))
    breech(b, "wedge", 34, 25, 26, mat="steel dirt=.55 rough=.42", back=7)
    cradle(b, "box", 6, 170, 16, 15, mat=G, straps=4)
    return b, modern_carriage(b, "box", axis=101, track=148, L=245, elev=8, mat=G, wheel_=dict(d=130, spokes=12), shield_=dict(kind="flat", z1=150), apron=True, seats=2)


def pak36():
    """3.7 cm Pak 36 (also a base for the Bofors 37 and the Japanese 47 mm)"""
    G = "paint #5b5f58 wear=.5 dirt=.45 rough=.55"
    b = rifle(166, 3.7, [(0, 6.2), (28, 6.2), (28, 4.6), (84, 3.9), (84, 3.3), (158, 2.6), (158, 4.0), (166, 4.0)], G, trun=(48, -6))
    breech(b, "vwedge", 22, 13, 15, back=8)
    cradle(b, "box", 8, 96, 11, 9, mat=G, straps=3)
    return b, modern_carriage(b, "split", axis=62, track=100, L=205, elev=4, mat=G, legs="tube", spread=28, wheel_=dict(d=74, width=14, rim=40, tread="block", n=26, bolts=5), shield_=dict(kind="low", z1=108, z0=30, lean=28, wings=(38, 24)), seats=1)


def m114():
    """155 mm howitzer M114 (USA 1942)"""
    b = rifle(355, 15.5, [(0, 19), (60, 19), (60, 17.5), (70, 17.5), (70, 15.5), (200, 13.5), (345, 11), (345, 12.2), (355, 12.2)], O, trun=(92, -20))
    breech(b, "screw", 34, 42, 40, side=-1, back=8)
    cradle(b, "box", 6, 200, 34, 20, mat=O, straps=4)
    cylinder(b, 30, 190, 0, 25, 8.5, front="flat", rear="flat", bands=3)
    return b, modern_carriage(b, "split", axis=140, track=207, L=390, elev=20, mat=O, equil="upright", jack=True, wheel_=dict(d=123, width=32, rim=52, tread="bar", n=22, bolts=10), shield_=dict(kind="small", z1=190), seats=0)


def ml20():
    """152 mm gun-howitzer ML-20 (USSR 1937)"""
    G = "paint #55613f wear=.45 dirt=.45 rough=.6"
    b = rifle(405, 15.2, [(0, 19), (75, 19), (75, 16.5), (210, 14), (210, 13), (400, 10.2), (405, 10.2)], G, trun=(100, -20))
    breech(b, "screw", 36, 42, 40, side=-1, back=8)
    brake(b, "slots", l=62, r=15)
    cradle(b, "trough", 6, 210, 40, 40, mat=G, straps=5, nails=6)
    cylinder(b, 30, 215, 0, 25, 7.5, front="nut", rear="flat", bands=3)
    return b, modern_carriage(b, "split", axis=142, track=190, L=370, elev=24, mat=G, twin=30, equil="front", wheel_=dict(d=125, width=24, rim=60, tread="block", n=28, bolts=10, holes=8), shield_=dict(kind="step", z1=205, over=14), seats=1)


def c155():
    """Schneider 155 mm howitzer 1917"""
    G = "paint #6c7657 wear=.45 dirt=.5 rough=.6"
    b = rifle(233, 15.5, [(0, 18), (30, 18), (30, 16.8), (150, 14.6), (222, 12.6), (222, 13.8), (233, 13.8)], G, trun=(72, -22))
    breech(b, "screw", 30, 40, 38, side=-1, back=6)
    cradle(b, "box", 0, 190, 34, 28, mat=G, straps=5)
    return b, modern_carriage(b, "box", axis=118, track=152, L=300, elev=24, mat=G, wheel_=dict(d=133, spokes=12, width=13, felloe=11, hub=(44, 32), spoke=(6, 8)), shield_=dict(kind="flat", z1=172), seats=2)


def m37():
    """QF 3.7 inch mountain howitzer"""
    G = "paint #6f7b58 wear=.4 dirt=.45 rough=.6"
    b = rifle(118, 9.4, [(0, 13), (28, 13), (28, 11), (70, 10), (70, 9.4), (110, 7.6), (110, 8.6), (118, 8.6)], G, trun=(38, -14))
    breech(b, "vwedge", 28, 28, 30, back=8)
    cradle(b, "box", 2, 118, 26, 22, mat=G, straps=3)
    return b, modern_carriage(b, "split", axis=84, track=132, L=215, elev=8, mat=G, wheel_=dict(d=88, width=16, rim=52, tread="rib", bolts=6), shield_=dict(kind="step", z1=150, lean=8, over=4, hw=19, zc=70), seats=0)


def pdr2():
    """2-pounder on its three-legged platform"""
    G = "paint #7c7a55 wear=.45 dirt=.5 rough=.6"
    b = rifle(208, 4.0, [(0, 6), (40, 6), (40, 5), (110, 4.2), (200, 2.9), (200, 3.6), (208, 3.6)], G, trun=(55, -7))
    breech(b, "vwedge", 24, 14, 16, back=8)
    cradle(b, "box", 6, 92, 11, 10, mat=G, straps=3)
    return b, modern_carriage(b, "three", axis=82, L=140, elev=4, mat=G, shield_=dict(kind="square", w=48, z0=38, z1=118, lean=14, hood=100, x=18), seats=1)


def coast():
    """6 inch coast gun on a pedestal"""
    G = "paint #8b9289 wear=.4 dirt=.4 rough=.55"
    b = rifle(700, 15.2, [(0, 30), (180, 30), (180, 25), (340, 22), (340, 17), (690, 11.5), (690, 13), (700, 13)], G, trun=(210, 0))
    breech(b, "screw", 30, 58, 56, side=-1, back=6)
    cradle(b, "sleeve", 120, 300, 66)
    for y, z, r in ((0, -44, 9), (22, -38, 7), (-22, -38, 7)):
        cylinder(b, 60, 290, y, z, r, front="flat", bands=3)
    return b, modern_carriage(b, "pedestal", axis=170, elev=9, mat=G, heavy=1.7, shield_=None, seats=1)


def skoda305():
    """Skoda 30.5 cm siege mortar on its steel bed"""
    G = "paint #676a5a wear=.45 dirt=.5 rough=.55"
    b = rifle(305, 30.5, [(0, 38), (120, 38), (120, 33), (230, 28), (290, 25), (290, 28), (305, 28)], G, trun=(95, 0))
    breech(b, "wedge", 60, 78, 74, back=14)
    cradle(b, "sleeve", 40, 170, 84)
    for y in (-20, 20):
        cylinder(b, 20, 215, y, 46, 12, front="nut", rear="flat", bands=3)
    return b, modern_carriage(b, "bed", axis=205, L=330, elev=50, mat=G, base=52, heavy=1.7, shield_=None, seats=0)


def longtom():
    """155 mm Long Tom, twin tyres on a bogie"""
    b = rifle(700, 15.5, [(0, 24), (120, 24), (120, 20), (330, 17), (330, 15.5), (700, 10.5)], O, trun=(150, -22))
    breech(b, "screw", 40, 50, 48, side=-1, back=8)
    cradle(b, "box", 10, 330, 42, 26, mat=O, straps=6)
    cylinder(b, 60, 320, 0, 32, 10, front="flat", rear="flat", bands=4)
    return b, modern_carriage(b, "split", axis=165, track=200, L=460, elev=14, mat=O, twin=33, bogie=125, equil="front", wheel_=dict(d=118, width=28, rim=52, tread="bar", n=22, bolts=10), shield_=None, seats=0)


def build(kind="m101"):
    b, C = globals()[kind]()
    return modern_gun(kind, b, C)


SHOW = dict(ground="grass")
