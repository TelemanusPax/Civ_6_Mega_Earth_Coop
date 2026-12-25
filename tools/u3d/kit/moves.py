"""Which of the game's skeletons and animations fit which way of fighting. MOVES[name] = rig, idle, ready (aiming or on guard), run, attack, death.
The hands follow the animation: right hand = WeaponPrimary, left hand = WeaponSecondary or the fore-end of a two-handed weapon."""

DEATH = "Pikeman_DeathA"
MOVES = dict(
    musket=dict(rig="Musketman_ArmorA", idle="Musketman_IdleA", ready="Musketman_CombatIdlePoseA", run="Conquistador_RunFwdA", attack="Musketman_ShootAndReload", death="Redcoat_DeathA"),      # aims, fires, grounds the butt, rams
    line=dict(rig="Redcoat_ArmorA", idle="Redcoat_IdleC", ready="Redcoat_IdleC", run="Redcoat_RunFwdA", march="Redcoat_MarchFwdA", attack="Redcoat_AttackA", death="Redcoat_DeathA"),              # stands to attention, volley with fixed bayonet
    rifle=dict(rig="ArtilleryDefender_ArmorA", idle="Infantry_IdleA", ready="Infantry_CombatIdlePoseA", run="Conquistador_RunFwdA", attack="Infantry_ShootAndReload", death="Infantry_DeathB"),    # bolt-action or self-loading rifle, submachine gun
    hunter=dict(rig="Ranger_ArmorA", idle="Ranger_IdlePoseA", ready="Ranger_CombatPoseA", run="Ranger_RunA", attack="Ranger_AttackB", stand="Ranger_AttackA", death="Scout_DeathA"),              # long rifle, kneels to fire
    sniper=dict(rig="SpecOps_ArmorA", idle="Shooter_IdleA", ready="Shooter_CombatIdlePoseA", run="Shooter_RunFwdA", attack="Shooter_Attack", death="Shooter_DeathA"),                             # modern low stance: assault rifle, submachine gun, carbine
    pistol=dict(rig="SpecOps_ArmorB", idle="Spotter_IdleA", ready="Spotter_IdleB", run="Spotter_RunFwdA", attack="Spotter_AttackA", death="Scout_DeathB"),                                      # field glass in the right hand, pistol in the left
    spear=dict(rig="PikeandShot_B", idle="Pikeman_IdleA", ready="Pikeman_BreathingCombatIdleA", run="Pikeman_Run", attack="Pikemen_AttackInfantry", death="Pikeman_DeathA"),                     # two-handed spear, halberd, bayonet, glaive
    pike=dict(rig="PikeandShot_B", idle="Pikeman_IdleA", ready="Pikeman_BreathingCombatIdleA", run="Pikeman_Run", attack="Pikemen_AttackInfantry", death="Pikeman_DeathA"),
    spear_shield=dict(rig="Impi_ArmorA", idle="Impi_IdleA", ready="Impi_CombatIdlePoseA", run="Impi_RunFwdA", attack="Impi_PokeAttack", death="Spearman_DeathFlyBackA"),                          # short spear in the right hand, shield in the left
    sword=dict(rig="Toa_armor_04", idle="Okihtcitaw_IdleA", ready="Okihtcitaw_IdleCombatA", run="Okihtcitaw_Run", attack="Okihtcitaw_AttackA", again="Okihtcitaw_AttackC", death="Scout_DeathA"), # one-handed blade or club, left hand free
    knife=dict(rig="Toa_armor_04", idle="Okihtcitaw_IdleA", ready="Okihtcitaw_IdleCombatA", run="Okihtcitaw_Run", attack="Okihtcitaw_AttackC", death="Scout_DeathA"),
    sword_shield=dict(rig="Khevsureti_ArmorA", idle="Khevsureti_IdleCombatA", ready="Khevsureti_IdleCombatA", run="Khevsureti_Run_SwordAndShieldA", attack="Khevsureti_AttackA", death="Pikeman_DeathB"),
    two_hand=dict(rig="Samurai_ArmorA", idle="Samurai_IdleA", ready="Samurai_IdleA", run="Samurai_RunCombat_KatanaA", attack="Samurai_AttackA", death="Pikeman_DeathB"),                         # sword held in both hands
    axe=dict(rig="Warrior_ArmorA", idle="Warrior_IdleA", ready="Warrior_IdleB", run="!Warrior_RunFwdA", attack="Warrior_AttackMeleeB", death="Warrior_DeathMeleeB"),                              # long heavy axe or club swung with both hands
    club_shield=dict(rig="EagleWarrior_ArmorA", idle="EagleWarrior_IdleA", ready="EagleWarrior_FortA", run="EagleWarrior_Run", attack="EagleWarrior_AttackA", death="Scout_DeathB"),
    two_blades=dict(rig="Berzerker_ArmorA", idle="Berzerker_IdleA", ready="Berzerker_IdleCombatA", run="Berzerker_RunA", attack="Berzerker_AttackA", death="Berzerker_DeathA"),                 # a blade in each hand
    bow=dict(rig="Archer_Armor_02", idle="Archer_StandingIdleA", ready="Archer_CombatIdleA", run="UnitMedium_Run_BowAndArrowA", attack="Archer_FireArrowStraightA", death="Scout_DeathA"),          # bow in the left hand, arrow in the right
    crossbow=dict(rig="Crossbowman_ArmorA", idle="Crossbowman_Idle_CombatA", ready="Crossbowman_Idle_CombatB", run="Crossbowman_RunA", attack="Crossbowman_AttackA", death="Pikeman_DeathA"),
    throw=dict(rig="Hulche_Armor_01", idle="Hulche_StandingIdleA", ready="Hulche_CombatIdleA", run="Hulche_RunCombat", attack="Hulche_Attack", death="Slinger_DeathA"),                          # javelin, grenade: thrown by the right hand, more in the left
    sling=dict(rig="Slinger_ArmorA", idle="Slinger_IdleA", ready="Slinger_Idle_CombatA", run="Slinger_Combat_Run", attack="Slinger_Attack", death="Slinger_DeathA"),
    staff=dict(rig="SCOUT", idle="!Scout_IdleA", ready="Scout_FortifyA", run="Scout_Run", walk="Scout_Jog", attack="Scout_AttackE", again="Scout_AttackD", death="Scout_DeathA"),              # staff, spear or long gun held across the body
    fists=dict(rig="WarriorMonk_ArmorA", idle="WarriorMonk_IdleA", ready="WarriorMonk_Idle_CombatA", run="WarriorMonk_Run", attack="WarriorMonk_Attack", death="WarriorMonk_Death"),
    rocket=dict(rig="AT_Crew", idle="AT_Crew_IdleA", ready="AT_Crew_AttackPoseA", run="AT_Crew_RunFwdA", attack="AT_Crew_AttackA", death="AT_Crew_DeathA"),                                   # launcher on the right shoulder
    rocket_helper=dict(rig="AT_Crew_Thin_ArmorA", idle="AT_Crew_Support_IdleA", ready="AT_Crew_Support_AttackPoseA", run="AT_Crew_Support_RunFwdA", attack="AT_Crew_Support_AttackA", death="AT_Crew_Support_DeathA"),
    mgun=dict(rig="MachineGun_Gunner_Armor", idle="MachineGun_Gunner_IdleA", ready="MachineGun_Gunner_Combat", run="MachineGun_Gunner_Run", attack="MachineGun_Gunner_SetupTriKnee", death="MachineGun_Gunner_DeathA"),
    mgun_helper=dict(rig="MachineGun_Ammo_Armor", idle="MachineGun_AmmoHolder_IdleA", ready="MachineGun_AmmoHolder_Combat", run="MachineGun_AmmoHolder_Run", attack="MachineGun_AmmoHolder_SetupTriKnee", death="MachineGun_AmmoHolder_DeathA"),
    crew_left=dict(rig="FieldCannonOperatorL", idle="FieldCannonOperatorL_IdlePoseA", ready="FieldCannonOperatorL_CombatIdlePoseA", run="FieldCannonOperatorL_RunA", attack="FieldCannonOperatorL_AttackA", death="Pikeman_DeathB"),   # sponge staff in the right hand
    crew_right=dict(rig="FieldCannonOperatorR", idle="FieldCannonOperatorR_IdlePoseA", ready="FieldCannonOperatorR_CombatIdlePoseA", run="FieldCannonOperatorR_RunA", attack="FieldCannonOperatorR_AttackA", death="Pikeman_DeathA"),
    crew_bombard=dict(rig="BombardCannonOperator_ArmorA", idle="Battering_RamOperator_IdleB", ready="Battering_RamOperator_IdleCombatA", run="Battering_RamOperator_RunFwdA", attack="FieldCannonOperatorL_BraceA", death="Pikeman_DeathA"),
    crew_artillery=dict(rig="ArtilleryInfantryA", idle="ArtilleryInfantry_IdleA", ready="ArtilleryInfantry_CombatA", run="ArtilleryInfantry_MovementPushSlowed", attack="ArtilleryInfantry_AttackA", death="ArtilleryInfantry_DeathB"),
    tank_gunner=dict(rig="TankGunner_ArmorA", idle="TankGunner_IdleD", ready="TankGunner_FortComC", run="TankGunner_Run", attack="TankGunner_AttackA", death="TankGunner_TankDeathA"),
    # riders; the horse's part is in HORSE under the same name
    rider=dict(rig="Cavalry_Armor_A", idle="Cavalry_IdleE", ready="Cavalry_CombatA", run="Cavalry_RunFwdB", attack="Cavalry_AttackA", death="UnitMedium_MountedDeathC"),                        # fires a carbine from the saddle
    sabre=dict(rig="Cuirassier_Armor_01", idle="Cavalry_IdleE", ready="Cavalry_CombatA", run="!KnightMounted_RunFwdB", attack="!Hero_JoustAttackA", death="UnitMedium_MountedDeathC"),        # gallops and cuts from high right to low left
    lancer=dict(rig="Cuirassier_Armor_01", idle="!Knight_IdleC", ready="!Knight_CombatIdleA", run="!KnightMounted_RunFwdB", attack="!Knight_JoustDefendA", death="UnitMedium_MountedDeathC"),  # lance in the right hand, reins or shield in the left; charges
    horse_bow=dict(rig="Keshig_ArmorA", idle="Saka_HorseArcher_IdleC", ready="Knight_CombatIdleA", run="SakaHorseArcher_RunFwdB", attack="Saka_HorseArcher_AttackLeftA", death="UnitMedium_MountedDeathC"),
)
_H = dict(rig="Cavalry_HorseArmor_A", idle="UnitHorse_IdleC", ready="UnitHorse_CombatIdleA", run="UnitHorse_RunFwdB", death="UnitHorse_MountedDeathC")
HORSE = dict(rider=dict(_H, attack="CavalryHorse_AttackA"), sabre=dict(_H, attack="UnitHorse_RunFwdB"), lancer=dict(_H, attack="!Horse_JoustDefendA"), horse_bow=dict(_H, attack="!Saka_Horse_ArcherAttackA"))
SPAN = {"Knight_JoustDefendA": (0, 28), "Horse_JoustDefendA": (0, 28)}      # only this part of the animation is an attack
# machines
MACHINE = dict(
    CA=dict(rig="Caravel", idle="Caravel_IdleA", run="Caravel_RunA", attack="Caravel_Attack_Cannons_L", again="Caravel_Attack_Cannons_R", death="Caravel_Death"),
    FR=dict(rig="Frigate", idle="Frigate_IdleA", run="Frigate_RunA", attack="Frigate_AttackL", again="Frigate_AttackR", death="Frigate_DeathA"),
    PR=dict(rig="PrivateerA", idle="Privateer_IdleA", run="Privateer_RunA", attack="Privateer_Attack_L", again="Privateer_Attack_R", death="Privateer_Death"),
    IR=dict(rig="IroncladA", idle="Ironclad_IdleA", run="Ironclad_RunA", attack="Ironclad_AttackL", again="Ironclad_AttackR", death="Ironclad_Death"),
    BB=dict(rig="Battleship", idle="Battleship_Idle_A", run="Battleship_Run", attack="Battleship_Attack_Left", again="Battleship_Attack_Right", death="Battleship_Death_A"),
    DD=dict(rig="DestroyerA", idle="Destroyer_IdleA", run="Destroyer_RunA", attack="Destroyer_Attack_L", again="Destroyer_Attack_R", death="Destroyer_Death"),
    CR=dict(rig="AircraftCarrier", idle="AircraftCarrier_IdleA", run="AircraftCarrier_RunA", attack="AircraftCarrier_AttackLeft", again="AircraftCarrier_AttackRight", death="AircraftCarrier_DeathA"),
    SU=dict(rig="Submarine", idle="Nuclear_Submarine_IdleSurfacedA", run="Nuclear_Submarine_RunSurfaceA", attack="Nuclear_Submarine_Attack_Torpedos", death="Nuclear_Submarine_Death"),
    BI=dict(rig="BiplaneA", idle="Biplane_IdleA", run="Biplane_IdleA", attack="Biplane_AttackA", death="Biplane_Death"),
    FI=dict(rig="FighterA", idle="Fighter_IdleA", run="Fighter_IdleA", attack="Fighter_AttackA", death="Fighter_Death", takeoff="Fighter_Takeoff", landing="Fighter_Landing"),
    BM=dict(rig="Bomber", idle="Bomber_IdleA", run="Bomber_IdleA", attack="Bomber_AttackA", death="Bomber_Death"),
    HE=dict(rig="HelicopterA", idle="Helicopter_IdleB", run="Helicopter_Run", attack="Helicopter_AttackA", death="Helicopter_DeathA"),
    TK=dict(rig="TANKA", idle="Tank_BreatheSingleA", run="Tank_Run", attack="Tank_AttackA", death="Tank_TankDeathA"),
    FC=dict(rig="FieldCannon_A", idle="FieldCannon_IdlePoseA", ready="FieldCannon_CombatIdlePoseA", run="FieldCannon_RunA", attack="FieldCannon_AttackA", death="FieldCannon_IdlePoseA"),
    BO=dict(rig="BombardCannon", idle="BombardCannon_IdleA", run="BombardCannon_RunFwdA", attack="BombardCannon_AttackA", death="BombardCannon_IdleA"),
    AR=dict(rig="ArtilleryA", idle="Artillery_IdleA", ready="Artillery_CombatA", run="Artillery_MovementPushSlowed", attack="Artillery_AttackA", death="Artillery_DeathB"),
)


def moves(name, mount=False):
    return dict((HORSE if mount else MOVES)[name])
