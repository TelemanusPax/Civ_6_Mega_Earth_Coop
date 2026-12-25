"""Everything needed for a man (or woman), a rider or a crew, joined. See GUIDE_soldier.md.
s = Soldier("Barqandaz", "musket", "Bengali", variant=2, age=35, build="lean", beard="moustache"); s.legs(...); s.top(...); s.shoes("curled shoe"); s.hat("pagri"); s.weapon("toradar"); return s.done("grass")"""
import inspect
import numpy as np
from .core import *
from . import blade, core, firearm, garment, hats, headgear, horse as _horse, limbs, moves, people, skin
from .figure import Figure, rig as _rig
from .garment import Outfit, Z
from .skin import MEN, STANDARD, Body

WAYS = dict(sword="sword", knife="sword", two_hand="sword", sword_shield="sword", club_shield="sword", axe="axe", spear="pike", pike="pike", spear_shield="spear", staff="pike", throw="spear", two_blades="sword", lancer="sword", sabre="sword", sling="sword")
SHIELDS = dict(spear_shield="impi_shield", lancer="knight_shield", sabre="knight_shield")


class Soldier(Figure):
    """fights: a word of moves.MOVES (rig and animations follow from it). The person: people, variant, age, female, hair, beard, skin, ... as in people.face.
    build: a word of skin.MEN (average lean wiry strong heavy old boy woman) or a dict. All functions of garment.Outfit work directly on the soldier: s.top(...), s.belt(...)"""

    def __init__(self, name, fights="musket", who="English", build="average", place=None, at=None, turn=0.0, seed=0, hair=None, beard=None, **person):
        m = moves.moves(fights)
        rig = m.pop("rig")
        super().__init__(name, rig, place={**limbs.place(rig), **(place or {})}, at=at, turn=turn)
        self.fights, self.moves = fights, m
        self.P = people.face(who, hair=hair, beard=beard, **person)
        woman = self.P.sex == "f"
        self.shape = dict(MEN["woman"]) if woman else dict(STANDARD)       # build is only a wish of older files: all men share one body
        same = np.abs(_rig(rig)["skeletons"][0]["world"][self.names.index("LFoot")][:3, 3] - (.11, 1.2, 1.06)).max() < .05
        J = None if same else {b: np.array(v[:3, 3]) for b, v in limbs.bones(rig).items()}
        self.o = Outfit(Body(self.shape, face={"female": 1.0} if woman else None, feet=False, **({"J": J} if J else {})), seed)
        self.cover, self.hatted, self._hands, self._feet = None, None, {}, None
        self.show = dict(ground="grass", anim="ready" if "ready" in m else "idle")

    def __getattr__(self, k):
        if k.startswith("__") or k in ("o", "sk", "names"):
            raise AttributeError(k)
        return getattr(self.o, k)

    def hat(self, name, *a, fit=None, tilt=None, **kw):
        """headgear by name from hats.py (Europe, settlers, modern armies) or headgear.py (all others), or a finished (part, cover)"""
        if not isinstance(name, str):
            part, self.cover = name if isinstance(name, tuple) else (name, None)
        else:
            f = self.P.face
            fit = fit or (f.get("width", 1), f.get("depth", 1))
            try:
                part, self.cover = hats.make(name, *a, fit=fit, **kw)
            except KeyError as x:
                try:
                    part, self.cover = headgear.make(name, *a, fit=fit, **kw)
                except KeyError:
                    raise KeyError("no headgear '%s' in hats.py or headgear.py" % name) from x
        if not part.w:
            part = part.skin("Head")
        self.add(part, "hat")
        return self

    def hands(self, **kw):
        """gloves=, ring=, paint=, dirt= ... as in limbs.hands"""
        self._hands = kw
        return self

    def shoes(self, kind="ankle boot", color=None, **kw):
        """footwear by name (limbs.shoe); None or "bare" = bare feet (limbs.feet options)"""
        self._feet = (kind, color, kw)
        return self

    def weapon(self, name, hand="R", how=None, scabbard=None, label=None, **kw):
        """a firearm or a cold weapon by name, or a finished Part, into the right (R) or left (L) hand. Shields go on the left arm by themselves"""
        left = hand == "L"
        if isinstance(name, str) and (name in firearm.MODELS or name in getattr(firearm, "SAME", {})):
            g = firearm.make(name, **kw)
            firearm.give(self, g, side=hand, label=label or ("gun2" if left else "gun"), point="WeaponSecondary" if left else "WeaponPrimary")
            return g
        if isinstance(name, str):
            shield = name in blade.names("shield")
            p = blade.make(name, **({"scabbard": scabbard} if scabbard is not None else {}), **kw)
        else:
            p, shield = name, how and "shield" in how
        how = how or (SHIELDS.get(self.fights, "shield") if shield else "left" if left else WAYS.get(self.fights, "sword"))
        blade.hold(self, p, how, label=label or ("shield" if shield else "arm2" if left else "arm"))
        return p

    def done(self, ground=None, **show):
        """dresses the figure: body, clothes, hands, feet, hat, face, hair. show: ground, anim, frame, view (azimuth, elevation), lens"""
        self.o.b.part = self.o.b.part.mat(self.P.skin)
        self.o.dress(self)
        rg = {"rig_name": self.rig_name} if "rig_name" in inspect.signature(limbs.hands).parameters else {}
        f = self.P.face.get("female", 0) if isinstance(self.P.face, dict) else 0
        self.add(limbs.hands(skin=self.P.skin, **{**dict(female=f), **rg, **self._hands}), "hands")
        kind, color, kw = self._feet or ("ankle boot", None, {})
        if kind in (None, "bare"):
            self.add(limbs.feet(skin=self.P.skin, **{**rg, **kw}), "feet")
        else:
            self.add(limbs.shoe(kind, color, **{**rg, **kw}), "shoes")
        self.P.put(self, cover=self.cover)
        if ground:
            show["ground"] = ground
        self.show.update(show)
        return self


def mounted(h, s, ground=None, **show):
    """rider s on the horse or camel h (both dressed); gives the pair: return mounted(h, s)"""
    m = moves.moves(s.fights, True)
    m.pop("rig")
    h.moves = {**getattr(h, "moves", {}), **m}
    h.carry(s, "RiderAttach")
    h.show.update(anim=show.pop("anim", "ready"), **({"ground": ground} if ground else {}), **show)
    return h


def crew(gun, left=None, right=None, ground=None, **show):
    """serves a gun Figure: men made with the fights crew_left / crew_right (field gun), crew_bombard (left only) or crew_artillery (left only)"""
    P = gun.points
    for man, names in ((left, ("AttachOperatorL", "OperatorAttach", "AttachInfantry")), (right, ("AttachOperatorR",))):
        if man is None:
            continue
        p = next((n for n in names if n in P), None)
        if p is None:
            raise KeyError("no place for a man at %s: %s" % (gun.rig_name, ", ".join(P)))
        gun.carry(man, p)
    slot = {"FieldCannon": "FC", "BombardCannon": "BO", "ArtilleryA": "AR"}
    k = next((v for n, v in slot.items() if gun.rig_name.startswith(n)), None)
    if k:
        m = dict(moves.MACHINE[k])
        m.pop("rig")
        gun.moves = {**m, **getattr(gun, "moves", {})}
    gun.show.update(**({"ground": ground} if ground else {}), **{**dict(anim="ready" if "ready" in gun.moves else "idle"), **show})
    return gun
