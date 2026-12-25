"""Armour of the Islamic world, India and the steppe on real soldiers. what = names of the functions below, joined with commas.
python look.py samples/armour_2.py --arg what=sipahi,durrani,nawab,batyr --views front --size 1600x800 [--anim ready]"""
from kit.soldier import *
from kit import armour as ar, wear_india as wi, wear_islam as wx


def under(s, shirt, legs, tuck=None):
    """what is worn below mail: loose trousers and a shirt with narrow sleeves"""
    wx.trousers(s.o, legs, kind="shalvar", **(dict(tuck=tuck) if tuck else {}))
    wx.shirt(s.o, shirt, sleeve="long", hem="hip")


def sipahi(at):
    s = Soldier("Sipahi", "lancer", "Turkish", variant=3, age=36, beard="full", at=at)
    under(s, "silk #7a1f1c", "wool #35436a", .55)
    ar.mail_and_plate(s, style="krug")
    ar.bazuband(s)
    ar.kneecaps(s)
    s.sash("waist", 9, "silk #a8842c")
    s.shoes("turkish boot"); s.hat("sipahi_helmet"); s.weapon("kilij"); s.weapon("kalkan", hand="L")
    return s.done()


def qizilbash(at):
    s = Soldier("Qizilbash", "lancer", "Persian", variant=2, age=32, beard="moustache", at=at)
    under(s, "silk #2f5a4a", "silk #a03a2a", .55)
    ar.mail_and_plate(s, style="yelman")
    ar.bazuband(s, hand="velvet #274a33")
    ar.greaves(s, knee=True)
    s.shoes("persian boot"); s.hat("qizilbash"); s.weapon("neyze")
    return s.done()


def durrani(at):
    s = Soldier("Durrani Chieftain", "sabre", "Afghan", variant=4, age=42, beard="full", at=at)
    under(s, "cotton #3d5a6a", "cotton #d8cfb8")
    ar.mail_shirt(s, hem="thigh", brass=2.5)
    ar.char_aina(s)
    ar.bazuband(s, hand="chainmail #96938e size=.85")
    ar.kneecaps(s, gold="gold")
    s.shoes("persian boot"); s.hat("kulah_khud"); s.weapon("talwar"); s.weapon("dhal_steel", hand="L")
    return s.done()


def nawab(at):
    s = Soldier("Nawab's Mail Horse", "sabre", "Bengali", variant=5, age=35, beard="moustache", at=at)
    under(s, "cotton #d8cfb8", "cotton #8a2a24")
    ar.mail_and_plate(s, style="bagtar")
    ar.bazuband(s, hand="velvet #6e1620")
    s.shoes("curled shoe"); s.hat("kulah_khud"); s.weapon("talwar"); s.weapon("dhal", hand="L")
    return s.done()


def huzurat(at):
    """many small lames over the whole trunk"""
    s = Soldier("Huzurat", "sabre", "Maratha", variant=1, age=35, beard="moustache", at=at)
    under(s, "cotton #c9682a", "cotton #d8cfb8")
    ar.mail_and_plate(s, style="behterets")
    ar.bazuband(s)
    s.shoes("curled shoe"); s.hat("kulah_khud"); s.weapon("firangi")
    return s.done()


def ahadi(at):
    """coat of ten thousand nails"""
    s = Soldier("Ahadi", "horse_bow", "Mughal", variant=2, age=30, beard="moustache", at=at)
    under(s, "cotton #d8cfb8", "silk #6a2a4a")
    ar.nails(s, "velvet #6e1620")
    ar.bazuband(s)
    s.shoes("curled shoe"); s.hat("kulah_khud")
    return s.done()


def batyr(at):
    s = Soldier("Batyr", "sabre", "Kazakh", variant=3, age=38, beard="moustache", at=at)
    under(s, "wool #6a3a2a", "suede #a8845a", .55)
    ar.mail_shirt(s, "chainmail #7f7c76 size=.9 rust=.3", hem="thigh", ragged=1.6)
    ar.mirror(s, plates=True)
    ar.greaves(s)
    ar.arm_hoops(s, "plate #8f8c86 rough=.3 rust=.2", t=(.55, .95), n=8)
    s.shoes("mongol boot"); s.hat("batyr"); s.weapon("shokpar")
    return s.done()


def build(what="sipahi,durrani,nawab,batyr", cols=0):
    w = what.split(",")
    c = min(int(cols) or len(w), len(w))
    men = [globals()[n]((0, (i % c - (c - 1) / 2) * 7.4, ((len(w) - 1) // c - i // c) * 15)) for i, n in enumerate(w)]
    for f in men:
        f.show = dict(ground="none")
    return men
