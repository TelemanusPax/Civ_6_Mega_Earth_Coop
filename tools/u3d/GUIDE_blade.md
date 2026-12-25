# Weapons for the hand: `kit/blade.py`  (first version, more follows)

```python
from kit import blade
from kit.blade import *           # make, hold, sword, spear, axe, club, mace, shield, Blade, Stem ... and the metals BRASS SILVER GOLD KOFT ...
p = make("talwar")                # a finished Part in units: middle of the fist at the origin, blade along +X, edge down
hold(f, p)                        # puts it into the right hand of a Figure
```
All measures inside `blade.py` are **centimetres**; `make()` gives units. Parts you build yourself with the functions below: `units(part)`.
`names()` lists everything, `names("sword")`, `names("spear")`, `names("axe")`, `names("club")`, `names("mace")`, `names("shield")` one group.

## Names
- **Swords, knives** (72): South Asia, Iran: talwar firangi khanda pata khyber shamshir pesh_kabz khanjar jambiya kukri · Ottoman, Arab, African: kilij pala yatagan nimcha kattara takouba kaskara shotel gurade akrafena afena lunda ikakalaka ngulu seme machete panga bush_knife · East: katana wakizashi tanto gunto dao niuweidao dadao jian guom kris golok klewang bolo · Europe, America: rapier rapier_swept smallsword mortuary basket_hilt sabre_1796 sabre_an11 pallasch_an13 pallasch pallasch_eagle sabre_hussar szabla shashka shashka_1881 sabre_1860 sabre_1908 cutlass briquet espada_ancha · knives: bowie facon corvo tlingit_dagger plains_knife kindjal trench_knife trench_knife_1917 fighting_knife commando_dagger puukko bayonet_98
- **Pole weapons**: pike half_pike spontoon partisan halberd halberd_straight glaive berdysh rogatina war_scythe pitchfork uhlan_lance steel_lance cossack_pike cuera_lance llanero_lance gaucho_lance mapuche_lance comanche_lance lakota_lance rejon tlingit_spear inca_halberd tepoztopilli obsidian_spear neyze rumh harba barcha bamboo_lance ballam bell_spear trishula naiza ethiopian iklwa isijula maasai hausa_spear lifida_lance lunda_spear swahili_spear yari nagae_yari jumonji_yari naginata takeyari qiang ji guandao podao tiger_fork javelin jerid staff lathi bell_staff shoulder_pole uurga crook taiaha tewhatewha pouwhenua
- **Axes, clubs, maces**: axe topor bearded_axe hatchet boarding_axe fokos tabar ono zaghnal tomahawk pipe_tomahawk zulu_axe nsapo · knobkerrie rungu shillelagh cudgel truncheon shokpar macana macuahuitl patu mere kotiate wahaika ball_club gunstock_club · mace bozdogan gurz ball_mace star_mace morning_star
- **Chains, whips, tools**: flail nagaika sjambok bullwhip arriador sling bolas chain bicycle_chain lasso tongs
- **Shields**: dhal dhal_steel dhal_hide sipar kalkan lathial_shield madu turs gasha gasha_plain beja_shield zulu_shield zulu_shield_black zulu_shield_small ngoni_shield maasai_shield sokoto_shield tuareg_shield lunda_shield congo_shield tiger_shield tengpai tameng lakota_shield kiowa_shield comanche_shield chimalli cuera_shield adarga targe rotella buckler
- **Bows, quivers, arrows, worn scabbards with straps**: coming next.

## make(name, scabbard=False, **changes)
- `scabbard=True`: the sword in its scabbard; `scabbard="only"`: the empty scabbard at the same place.
- Changes are the arguments of the functions behind the name: `make("talwar", L=85, metal=BRASS, cover="velvet #274a33")`, `make("pike", L=420, grip=100)`, `make("uhlan_lance", flag=dict(top="wool #fff", low="wool #a22"))`, `make("dhal", R=25)`.
- Swords: `L` blade length, `w`, `t` width and thickness (numbers or tables `[(0..1, cm)]`), `bend`, `look` (steel: bright satin old dark forged wootz hamon pamor blued park), `metal`, `grip`; scabbard `cover`, `fit`, `mouth`, `chape`, `rings`.
- Pole weapons: `L` whole length, `grip` from the butt to the fist, `r` thickness, `wood`, `head=dict(L, w, shape...)`, `tuft`, `flag`, `butt`, `wraps`, `bands`.

## Into the hands: hold(f, part, how="sword", label=None, shift=(0,0,0))
| how | animations that fit | notes |
|---|---|---|
| `sword` | `Swordsman_IdleA/IdleCombatA/AttackA`, `Okihtcitaw_*`, `EagleWarrior_*`, `UnitMedium_Run_SwordAndShieldA` | one hand: swords, axes, clubs, maces, slings |
| `sword` | `Samurai_IdleA/AttackA/RunCombat_KatanaA` | both hands on a long grip (katana, dadao) |
| `sword` | riders: `Knight_IdleA/CombatIdleA`, `KnightMounted_RunFwdB` on `Horseman_ArmorA` | sabres and lances (`grip=62`) |
| `spear` | `Spearman_IdleA/PokeAttack/RunFwdA`, `Impi_*` | foot spears with `grip=108`: the butt stands on the ground |
| `pike` | `Pikeman_IdleA/Run`, `Pikemen_AttackInfantry` | `grip=130`: in the idle pose the butt lies in the palm |
| `axe` | `Warrior_IdleA/RunFwdA/AttackMeleeB` | two hands, haft at least 90 cm |
| `shield` | `Swordsman_*`, `Okihtcitaw_*` | left arm |
| `spear_shield`, `impi_shield`, `knight_shield` | `Spearman_*`, `Impi_*`, `Knight_*` | |
| `left` | `Berzerker_*` | second weapon |

The `Cavalry_*` animations hold a carbine; sabres and lances need the `Knight_*` animations (the bone names are the same, so any rider can play them).
