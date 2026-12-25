"""The 22 special units whose model already exists in the game: taken over in full dress (cast.py), with the game's own animations.
army/<CIV>_<SLOT>.py contains only: from reused import unit; build = lambda: unit("<CIV>_<SLOT>")"""
import cast

FOOT = dict(run="Conquistador_RunFwdA", death="Redcoat_DeathA")
HORSE = dict(idle="UnitHorse_IdleC", ready="UnitHorse_CombatIdleA", run="UnitHorse_RunFwdB", death="UnitHorse_MountedDeathC")
CARBINE = (dict(HORSE, attack="CavalryHorse_AttackA"), dict(idle="Cavalry_IdleD", ready="Cavalry_CombatA", run="Cavalry_RunFwdB", attack="Cavalry_AttackA", death="UnitMedium_MountedDeathC"))
SABRE = (CARBINE[0], dict(CARBINE[1], idle="Cavalry_IdleE"))
LANCE = (dict(HORSE, attack="!Horse_JoustDefendA"), dict(idle="Knight_IdleC", ready="Knight_CombatIdleA", run="KnightMounted_RunFwdB", attack="!Knight_JoustDefendA", death="UnitMedium_MountedDeathC"))
VARU = lambda r: dict(idle="VaruRider%s_IdlePoseA" % r, ready="VaruRider%s_CombatIdlePoseA" % r, run="VaruRider%s_Run" % r, attack="VaruRider%s_CombatIdlePoseA" % r, death="VaruRider%s_Death" % r)
DRIVER = dict(idle="VaruDriver_IdlePoseA", ready="VaruDriver_CombatIdlePoseA", run="VaruDriver_Run", attack="VaruDriver_CombatIdlePoseA", death="VaruDriver_Death")
ELEPHANT = dict(idle="Varu_IdleA", run="Varu_Run", attack="Varu_AttackA", death="Varu_Death")
SHIP = lambda n, a="_A", l="_L": dict(idle=n + "_IdleA", run=n + "_RunA", attack=n + "_Attack" + l, death=n + "_Death")

# key: member of the game, civ colour, moves of the model, moves of the riders, stage
UNITS = dict(
    BRITAIN_LI=("Redcoat", "#8c1c22", dict(idle="Redcoat_IdleC", run="Redcoat_RunFwdA", attack="Redcoat_AttackA", death="Redcoat_DeathA"), {}, dict(ground="grass", anim="attack", frame=26, view=(-35, 5))),
    FRANCE_LI=("FrenchGardeImperiale", "#23366e", dict(FOOT, idle="Musketman_IdleA", ready="Musketman_CombatIdlePoseA", attack="Musketman_ShootAndReload"), {}, dict(ground="grass", anim="ready", view=(-35, 5))),
    SPAIN_MM=("SpanishConquistador", "#a3761f", dict(FOOT, idle="Conquistador_IdleA", attack="Conquistador_AttackA"), {}, dict(ground="dry", anim="idle", view=(-32, 5))),
    OTTOMANS_MM=("Janissary_XP2", "#9c1f24", dict(FOOT, idle="Musketman_IdleA", ready="Musketman_CombatIdlePoseA", attack="Musketman_ShootAndReload"), {}, dict(ground="sand", anim="ready", view=(-35, 5))),
    ZULU_PS=("Impi", "#7a3b20", dict(idle="Impi_IdleA", ready="Impi_CombatIdlePoseA", run="Impi_RunFwdA", attack="Impi_PokeAttack", death="Spearman_DeathFlyBackA"), {}, dict(ground="dry", anim="ready", view=(-35, 6))),
    MAORI_PS=("Toa", "#7c2a20", dict(idle="Okihtcitaw_IdleA", ready="Okihtcitaw_IdleCombatA", run="Okihtcitaw_Run", attack="Okihtcitaw_AttackA", death="Scout_DeathA"), {}, dict(ground="grass", anim="ready", view=(-35, 6))),
    AUSTRIA_HUNGARY_CV=("Huszar", "#8c1f2a", SABRE[0], {"RiderAttach": SABRE[1]}, dict(ground="grass", anim="run", frame=6, view=(-40, 7))),
    RUSSIA_CV=("Cossack", "#7a2222", CARBINE[0], {"RiderAttach": CARBINE[1]}, dict(ground="dry", anim="idle", view=(-48, 7))),
    UNITED_STATES_CU=("RoughRider", "#2f4a7a", CARBINE[0], {"RiderAttach": CARBINE[1]}, dict(ground="dry", anim="idle", view=(-48, 7))),
    SOKOTO_CV=("Mandekalu", "#2b6d57", LANCE[0], {"RiderAttach": LANCE[1]}, dict(ground="sand", anim="idle", view=(-48, 7))),
    ETHIOPIA_CV=("OromoCavalry", "#3f7a3a", LANCE[0], {"RiderAttach": LANCE[1]}, dict(ground="dry", anim="idle", view=(-48, 7))),
    GRAN_COLOMBIA_CV=("Llanero", "#b58a1c", LANCE[0], {"RiderAttach": LANCE[1]}, dict(ground="dry", anim="idle", view=(-48, 7))),
    MAPUCHE_CV=("MalonRaider", "#2a5f8f", LANCE[0], {"RiderAttach": LANCE[1]}, dict(ground="grass", anim="idle", view=(-48, 7))),
    KAZAKHS_CV=("Keshig", "#2f7f95", dict(HORSE, attack="Saka_Horse_ArcherAttackA"), {"RiderAttach": dict(idle="Saka_HorseArcher_IdleC", ready="Knight_CombatIdleA", run="SakaHorseArcher_RunFwdB", attack="Saka_HorseArcher_AttackLeftA", death="UnitMedium_MountedDeathC")}, dict(ground="dry", anim="idle", view=(-48, 7))),
    MUGHAL_CU=("Varu", "#2f7a4a", ELEPHANT, dict(attachDriver=DRIVER, attachRiderA=VARU("A"), attachRiderB=VARU("B")), dict(ground="sand", anim="idle", view=(-42, 8), front=0)),
    VIETNAM_CU=("VoiChien", "#8f7a1f", ELEPHANT, dict(attachDriver=DRIVER, attachRiderA=dict(idle="Archer_StandingIdleA", ready="Archer_CombatIdleA", run="Archer_StandingIdleB", attack="!Archer_FireArrowStraightA", death="VaruRiderA_Death")), dict(ground="grass", anim="idle", view=(-42, 8))),
    BRITAIN_PR=("EnglishSeadog", "#8c1c22", SHIP("Privateer"), {}, dict(ground="sea", anim="idle", view=(-50, 9))),
    OTTOMANS_PR=("Barbary_Corsair", "#9c1f24", SHIP("BarbaryCorsair"), {}, dict(ground="sea", anim="idle", view=(-50, 9))),
    JAVA_FR=("Jong", "#8a2f25", SHIP("Jong"), {}, dict(ground="sea", anim="idle", view=(-50, 9))),
    BRAZIL_BB=("MinasGaraes", "#2f7a3a", dict(idle="MinasGaraes_Idle_A", run="MinasGaraes_Run", attack="MinasGaraes_Attack_Left", death="MinasGaraes_Death_A"), {}, dict(ground="sea", anim="idle", view=(-50, 9))),
    PRUSSIA_SU=("UBoat", "#5c6670", dict(idle="Nuclear_Submarine_IdleSurfacedA", run="Nuclear_Submarine_RunSurfaceA", attack="Nuclear_Submarine_Attack_Torpedos", death="Nuclear_Submarine_Death"), {}, dict(ground="sea", anim="run", z=-1.6, view=(-50, 10))),
    UNITED_STATES_FI=("P51Mustang", "#2f4a7a", dict(idle="P51Mustang_IdleA", run="P51Mustang_IdleA", attack="P51Mustang_AttackA", death="P51Mustang_Death"), {}, dict(ground="air", anim="idle", view=(-40, 12))),
)


PEOPLE = dict(ZULU="African", SOKOTO="African", ETHIOPIA="African", MUGHAL="Indian", VIETNAM="SouthEastAsian", KAZAKHS="Asian", MAORI="Maori", OTTOMANS="MiddleEastern", MAPUCHE="NativeAmerican", GRAN_COLOMBIA="SouthAmerican", SPAIN="Mediterranean")


def unit(key):
    member, color, own, riders, show = UNITS[key]
    a = cast.cast(member, seed=3, civ=color, culture=PEOPLE.get(key.rsplit("_", 1)[0], "European"))
    a.moves = dict(own)
    a.rig_name = "game:" + member
    a.show = dict(show, reused=member)
    for r in a.riders:
        r.moves = dict(riders.get(r.point) or next(iter(riders.values())))
        r.rig_name = r.name
        r.on_spot = r.point == "RiderAttach"
    return a


if __name__ == "__main__":                                      # system Python: writes the small unit files
    import os
    d = os.path.join(os.path.dirname(os.path.abspath(__file__)), "army")
    for k, u in UNITS.items():
        open(os.path.join(d, k + ".py"), "w", encoding="utf8").write('"""%s: the game\'s own model (%s)"""\nfrom reused import unit\n\n\ndef build():\n    return unit("%s")\n' % (k, u[0], k))
        cast.textures(u[0], PEOPLE.get(k.rsplit("_", 1)[0], "European"))
    print(len(UNITS), "files")
