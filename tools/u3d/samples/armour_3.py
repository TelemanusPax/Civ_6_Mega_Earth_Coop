"""Armour of East Asia, America, Bengal and Africa on real soldiers. what = names of the functions below, joined with commas.
python look.py samples/armour_3.py --arg what=takeda,ashigaru,banner,raven --views front --size 1600x800 [--anim ready]"""
from kit.soldier import *
from kit import armour as ar, wear_east as wa, wear_islam as wx


def takeda(at):
    s = Soldier("Takeda Red Horse", "lancer", "Japanese", variant=3, age=35, beard="moustache", at=at)
    s.legs("legs", "cotton #6a5a44", length=.62, ease={0: 2.4, .25: 2.4, .45: 2, .6: 1})
    s.top("shirt", "cotton #3a4668", hem="hip", sleeve=.95, ease=dict(chest=1.2, waist=1.2, hip=1.8), arm=(1.8, 1.2, .8), neck=(8, 0))
    ar.tosei(s, "#7a1a12", "#1d2a4d", mon=("gold wear=.5", "takeda", 11))
    s.shoes("waraji"); s.hat("kabuto_horns"); s.weapon("yari")
    return s.done()


def gusoku(at):
    """sugake lacing, one smooth breast plate, the other clan marks"""
    s = Soldier("Samurai", "two_hand", "Japanese", variant=5, age=40, beard="goatee", at=at)
    s.legs("legs", "cotton #6a5a44", length=.62, ease={0: 2.4, .25: 2.4, .45: 2, .6: 1})
    s.top("shirt", "cotton #5a2a28", hem="hip", sleeve=.95, ease=dict(chest=1.2, waist=1.2, hip=1.8), arm=(1.8, 1.2, .8), neck=(8, 0))
    ar.tosei(s, "#17110f", "#8f1d1a", style="sugake", dou_="hotoke", mon=("urushi #8f1d1a", "sun", 14))
    s.shoes("waraji"); s.hat("kabuto_zunari"); s.weapon("katana")
    return s.done()


def ashigaru(at):
    s = Soldier("Teppo Ashigaru", "musket", "Japanese", variant=1, age=26, at=at)
    s.legs("legs", "cotton #6a5a48", length=.6, ease={0: 2.4, .25: 2.4, .45: 2, .6: 1})
    s.top("shirt", "cotton #6a6f86", hem="hip", sleeve=.95, ease=dict(chest=1.2, waist=1.2, hip=1.8), arm=(1.8, 1.4, 1), neck=(8, 0))
    ar.okashi(s)
    s.shoes("waraji"); s.hat("jingasa"); s.weapon("tanegashima")
    return s.done()


def banner(at):
    s = Soldier("Eight Banners", "horse_bow", "Manchu", variant=2, age=33, beard="moustache", at=at)
    wa.kuzi(s.o, "dyed #3a3a44", tuck=.55)
    ar.qing(s, "#d8a82c", "#b02a22")
    s.shoes("chinese boot"); s.hat("qing_helmet")
    return s.done()


def guard(at):
    s = Soldier("Imperial Guard", "sabre", "Manchu", variant=6, age=36, beard="moustache", at=at)
    wa.kuzi(s.o, "dyed #3a3a44", tuck=.55)
    ar.qing(s, "#e8e2d2", "#b02a22", sleeves="gold wear=.4")
    s.shoes("chinese boot"); s.hat("qing_helmet_white"); s.weapon("dao")
    return s.done()


def scales(at):
    s = Soldier("Royal Guard", "spear", "Vietnamese", variant=2, age=30, at=at)
    wa.kuzi(s.o, "dyed #2c3a4a")
    s.top("shirt", "cotton #7a2a22", hem="hip", sleeve=.95, ease=dict(chest=1.2, waist=1.2, hip=1.8), arm=(2.2, 2.2, 1.6), neck=(8, 0))
    ar.scale_coat(s, "urushi #6a1a14", hem="thigh", sleeve=.3)
    s.shoes("bare"); s.hat("non_la"); s.weapon("qiang")
    return s.done()


def raven(at):
    s = Soldier("Raven Warrior", "musket", "Tlingit", variant=2, age=34, at=at)
    ar.hide_coat(s)
    ar.slats(s, coins=12)
    s.shoes("bare"); s.hat("raven_helmet")
    return s.done()


def lautaro(at):
    s = Soldier("Lautaro's Pikeman", "pike", "Mapuche", variant=4, age=28, at=at)
    s.legs("legs", "wool #2a2c34", length=.5, ease={0: 2.4, .25: 2.6, .5: 3})
    s.top("shirt", "wool #3a3f4a", hem="hip", sleeve=.4, ease=dict(chest=1.4, waist=1.6, hip=2), arm=(2.4, 2.6, 2.6), neck=(8, 0))
    ar.leather_cuirass(s)
    s.shoes("bare"); s.hat("mapuche_helmet"); s.weapon("mapuche_lance")
    return s.done()


def paik(at):
    s = Soldier("Paik", "spear_shield", "Bengali", variant=6, age=27, beard="moustache", at=at)
    s.legs("dhoti", "cotton #e3dac6", length=.55, ease={0: 5, .3: 8, .55: 7}, crotch=12)
    ar.leather_cuirass(s, "rawhide #3a251a coat=.15", lames=5, collar=0, bosses="brass wear=.5", sleeves=4)
    s.sash("waist", 11, "cotton #9b2f24")
    s.shoes("bare"); s.hat("bengali"); s.weapon("ballam"); s.weapon("dhal", hand="L")
    return s.done()


def tlaxcalan(at):
    s = Soldier("Tlaxcalan Ally", "club_shield", "Nahua", variant=3, age=28, at=at)
    ar.quilted(s, ties=4, binding="cotton #b03a2a")
    s.shoes("bare"); s.weapon("macuahuitl"); s.weapon("chimalli", hand="L")
    return s.done()


def lifida(at, colors="sokoto"):
    s = Soldier("Lifida Knight", "lancer", "Hausa", variant=3, age=36, at=at)
    s.legs("legs", "cotton #e4dcc8", length=.9, ease={0: 3, .5: 3, .9: 1.5})
    ar.lifida(s, colors=colors)
    s.shoes("riding boot"); s.hat("lifida"); s.weapon("lifida_lance")
    return s.done()


def mamprusi(at):
    return lifida(at, "mamprusi")


def build(what="takeda,ashigaru,banner,raven", cols=0):
    w = what.split(",")
    c = min(int(cols) or len(w), len(w))
    men = [globals()[n]((0, (i % c - (c - 1) / 2) * 7.4, ((len(w) - 1) // c - i // c) * 15)) for i, n in enumerate(w)]
    for f in men:
        f.show = dict(ground="none")
    return men
