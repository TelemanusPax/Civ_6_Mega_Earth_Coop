"""Armour of Europe on real soldiers. what = names of the functions below, joined with commas.
python look.py samples/armour_1.py --arg what=french,prussian,ironside,tercio --views front --size 1600x800 [--anim ready]"""
from kit.soldier import *
from kit import armour as ar, wear_early as we, wear_line as wl


# ---------------------------------------------------------------- cuirassiers 1804-1914: coatee, white breeches, the cuirass last
def heavy(s, coat, facing, collar=None):
    wl.breeches(s.o, "white")
    wl.coatee(s.o, coat, facing, breast="single", tails="short", shoulder=None)
    s.shoes("heavy jackboot", "#17120f")


def french(at):
    s = Soldier("Cuirassier", "sabre", "French", variant=2, age=34, beard="moustache", at=at)
    heavy(s, "blue", "red")
    ar.cuirass(s, "french")
    s.hat("helmet cuirassier"); s.weapon("pallasch_an13")
    return s.done()


def austrian(at):
    s = Soldier("Austrian Cuirassier", "sabre", "Austrian", variant=1, age=30, beard="moustache", at=at)
    heavy(s, "white", "red")
    ar.cuirass(s, "austrian")
    s.hat("helmet austrian"); s.weapon("pallasch")
    return s.done()


def prussian(at):
    s = Soldier("Garde du Corps", "sabre", "German", variant=4, age=28, beard="moustache", at=at)
    heavy(s, "white", "red")
    ar.cuirass(s, "prussian")
    s.hat("helmet garde du corps"); s.weapon("pallasch_eagle")
    return s.done()


def russian(at):
    s = Soldier("Chevalier Guard", "sabre", "Russian", variant=3, age=30, beard="moustache", at=at)
    heavy(s, "white", "red")
    ar.cuirass(s, "russian")
    s.hat("helmet chevalier guard"); s.weapon("pallasch")
    return s.done()


def tulancingo(at):
    s = Soldier("Tulancingo Cuirassier", "sabre", "Spanish", variant=5, age=33, beard="moustache", at=at)
    heavy(s, "blue", "red")
    ar.cuirass(s, "brass")
    s.hat("helmet cuirassier"); s.weapon("pallasch_an13")
    return s.done()


# ---------------------------------------------------------------- pikemen and halberdiers 1530-1690: doublet, breeches, then plate
def foot(s, doublet, breeches, stockings="wool #b8ae98", shoes="buckle shoe"):
    s.tight("stockings", stockings, t=(.5, 1.05))
    we.breeches(s.o, breeches)
    we.doublet(s.o, doublet)
    s.shoes(shoes)


def ironside(at):
    s = Soldier("Ironside Pikeman", "pike", "English", variant=3, age=30, beard="short moustache", at=at)
    foot(s, "#8c2a22", "#6b5a44")
    ar.gorget(s, "plate #8f8d88 rough=.3 rust=.25")
    ar.cuirass(s, "pikeman")
    s.hat("pikeman pot"); s.weapon("pike", L=420)
    return s.done()


def brandenburg(at):
    s = Soldier("Brandenburg Pikeman", "pike", "German", variant=6, age=35, beard="moustache", at=at)
    foot(s, "#2d3f66", "#2d3f66")
    ar.cuirass(s, "brandenburg")
    we.waist_sash(s.o, "silk #3f6aa8")
    s.hat("pikeman pot black"); s.weapon("pike", L=420)
    return s.done()


def harquebusier(at):
    s = Soldier("Harquebusier", "sabre", "English", variant=7, age=36, beard="full", at=at)
    foot(s, "#b9975a", "#6b5a44")
    ar.cuirass(s, "harquebusier")
    ar.vambraces(s, "plate #85837f rough=.3 rust=.2", upper=False, sides=(1,))          # the bridle gauntlet
    s.hat("lobster pot"); s.weapon("mortuary")
    return s.done()


def jamestown(at):
    s = Soldier("Jamestown Halberdier", "spear", "English", variant=9, age=32, beard="full", at=at)
    foot(s, "#6b4a2e", "#57503f")
    ar.cuirass(s, "jamestown")
    s.hat("cabasset"); s.weapon("halberd")
    return s.done()


def tercio(at):
    """half armour: breast, back, tassets, gorget, shoulders and arms"""
    s = Soldier("Tercio", "pike", "Spanish", variant=2, age=38, beard="goatee", at=at)
    foot(s, "#7a1f1c", "#a8842c", "wool #8c2a24")
    m = "plate #9c9a95 rough=.26 rust=.12"
    ar.cuirass(s, "peascod")
    ar.vambraces(s, m); ar.pauldrons(s, m)
    ar.gorget(s, m, rope=1.0)
    s.hat("morion"); s.weapon("pike", L=480)
    return s.done()


def conquistador(at):
    s = Soldier("Conquistador", "sword", "Spanish", variant=8, age=34, beard="full", at=at)
    foot(s, "#3a2f28", "#7a1f1c", "wool #3a3128")
    ar.mail_shirt(s, hem="seat", sleeve=.5, brass=3)
    ar.cuirass(s, "almain")
    s.hat("burgonet"); s.weapon("rapier_swept"); s.weapon("rotella", hand="L")
    return s.done()


def archer(at):
    """brigandine over mail sleeves; jack of plates: ar.jack(s)"""
    s = Soldier("Border Reiver", "sword", "English", variant=1, age=40, beard="full", at=at)
    foot(s, "#5a4a34", "#4a4438")
    ar.mail_shirt(s, hem="seat", sleeve=.55)
    ar.brigandine(s, "velvet #5a1420")
    ar.mail_collar(s)
    s.hat("burgonet"); s.weapon("basket_hilt")
    return s.done()


def build(what="french,prussian,ironside,tercio", cols=0):
    w = what.split(",")
    c = min(int(cols) or len(w), len(w))
    men = [globals()[n]((0, (i % c - (c - 1) / 2) * 7.4, ((len(w) - 1) // c - i // c) * 15)) for i, n in enumerate(w)]
    for f in men:
        f.show = dict(ground="none")
    return men
