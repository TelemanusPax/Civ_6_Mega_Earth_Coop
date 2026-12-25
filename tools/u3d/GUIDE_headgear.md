# Headgear of Asia, the Middle East, Africa, indigenous America and Oceania (kit/headgear.py)

(First version. The names below work now. The American and Oceanian types at the end of the list are being added.)

```python
from kit import headgear
part, cover = headgear.make("janissary")                                   # units, rest pose, skinned to "Head"
part, cover = headgear.make("fez", color="#9a1f1f", trim="#17182a", fit=(FACE["width"], FACE["depth"]), height=11)
f.add(part, "hat")                                                          # part.w is set already
hair = ...(cover=cover)                                                     # hair above these heights (cm) is hidden
```
- `color`, `trim`: `"#rrggbb"` (the type puts its own material in front) or a whole material text (`"silk #1a1a22"`, `"cloth pat=stripes,#20242c:1,#8a1f1f:.5 kind=silk"`).
- `fit=(width, depth)` of the head. `seed=` another fall of folds, hair, feathers.
- All other options are named in the list. `headgear.names()` gives all names.
- Straps, veils and mail follow the face, neck and shoulders. A chin strap hugs a clean-shaven chin.

## Names
`a = b` means the same type under two names. Options in brackets.

**Turbans** `turban` (style= round cross sikh flat loose coil high, turns, w width, t thickness, folds, bulk= plain small big ..., tails, cap, fringe_, turra)
with ready versions: `ottoman` `ottoman_small`=`azap` `bashi_bazouk` `mughal` `mughal_plain` `rajput` `rajput_court` `maratha`=`mavala` `pagdi` `pathan` `afghan` `afghan_dark` `sikh` `sikh_army` `omani` `baluchi` `swahili`=`zanzibar` `persian` `tofangchi` `bengali` `fakir` `sepoy` `java_white` `qing_wrap` `tonkinese` `qizilbash`
`hausa`=`sokoto` (veil over the mouth; down=True: mouth free) `dogarai` `tuareg` `keffiyeh` (wrapped, agal) `kurdish`=`hamidiye` `shash`=`ethiopian_wrap`

**Caps of the Middle East, Central and South Asia** `fez` (height, taper, tassel, side, wrap, badge) `tarbush` `fez_soft` `fez_askari` `fez_khaki` `fez_wrapped` `nizam` `fez_tall_dark` `chechia` `force_publique` `sikke` `sikke_destar` `felt_tall`=`topcu` `kolah` `kullah` `kavuk` `bork`=`janissary` (holder= spoon plume None) `solak`
`kalpak`=`kuvayi` `kalpak_officer` `qajar` `qajar_short` `qajar_tall` `papakha` `karakul_round` `durrani_lambskin` `telpek` `tymak`=`malakhai` (up) `tymak_up` `ushanka_kazakh` `borik` (tuft) `felt_kalpak`=`ak_kalpak` `kazakh_felt` `kazakh_cone` `naderi`=`jazayerchi`
`topi`=`kofia_low` `kofia` `kofia_tall` `tubeteika` `peci`=`songkok` `indian_topi` `gobi` `pillbox`=`kilmarnock` `gandhi_cap` `karakul`=`jinnah` `pakol` `pahlavi` (badge, peak)

**Helmets** `kulah_khud` `top`=`indian_top` (bun) `sikh_top` `deccan_top` `rajput_top` `durrani_helmet`=`afghan_helmet` `turban_helmet` `chichak`=`sipahi_helmet` `mongol`=`steppe_helmet` (guard= lamellar quilt mail) `batyr` `padded_helmet`=`lifida` `indian_padded` `qing_helmet` `qing_helmet_white` `qing_helmet_blue` `korean_helmet`=`tugu` `kabuto` (style, crest_, lace, mask) `kabuto_zunari` `kabuto_hoshi` `kabuto_momonari` `kabuto_eboshi` `kabuto_antlers` `kabuto_horns`

**China** `qing_summer`=`liangmao` (button, feather_) `qing_straw` `qing_winter`=`nuanmao` `qing_winter_fur` `qing_winter_red` `douli` (R, H, kind) `douli_wide` `boxer` `towel`=`yangbu` `skullcap`=`guapi` `field_cap`=`nationalist` (badge= kmt star bar None) `eighth_route` `viet_minh_cap` `mao_cap`=`liberation_cap` `red_army_cap` `new_army_cap` `tiger_hood`
**Japan** `jingasa` `jingasa_flat` `jingasa_point` `sandogasa` `sugegasa` `amigasa` `hachimaki` `hachigane` `tenugui` `zukin`=`ninja` `bokuzukin` `nirayama`=`shogunate_hat` `shaguma` `shaguma_white` `shaguma_black` `ija_field_cap` `ija_cap` `meiji_cap` `ija_tropical`
**Korea** `jeonrip`=`beonggeoji` `gat` `korean_topknot`=`manggeon` `korean_white_band` `paeraengi`
**Vietnam** `non_la` `non_dau` `non_wide` `salacco`=`linh_tap` `khan`=`man_turban` `khan_ran` `mu_coi`=`pith` `mu_nan` `mu_tai_beo`=`boonie` `tiger_official`=`ho_dau`
**Java, Malaya, Philippines** `blangkon` `iket`=`udeng`=`destar` `tanjak` `kuluk` `kuluk_white` `wirabraja` `java_officer_hat` `peta_cap` `pemuda_band` `salakot`

**Africa** `zulu` (ring_, band_, crane, widow, ball_) `zulu_ring`=`isicoco` `zulu_veteran` `zulu_chief` `zulu_ostrich` `zulu_rebel` `basotho_ostrich` `ngoni` `mokorotlo`=`basotho_hat` `lion_mane`=`gofer` `zabagna`=`lion_cap` `ethiopian_horn`=`kallacha` `oromo` `malafa`=`fulani_hat` `ashanti` `asafo` `ashanti_scout`=`kwadwom` `swordbearer`=`ntakerakye` `ashanti_helmet`=`krobonkye` `akan_cap` `mpu` `mpu_flat`=`kongo_chief` `lunda`=`cibangula` `chokwe`=`chibinda` `kongo_feathers`=`feather_bonnet` `ovimbundu` `ruga_ruga` `straw_cloth`=`yeke_hat` `dozo`

**America and Oceania (being added)** `war_bonnet` `war_bonnet_trailer` `war_bonnet_double` `horned_bonnet` `eagle_feather` `roach` `otter_cap` `coonskin` `wolf_scout` `clan_helmet` (animal=) `spruce_hat` `cedar_hat` `frontlet` `maori_feathers` `maori_comb` `chullo` `montera` `andean_hat` `inca_crown` `trarilonko` `mapuche_band` `mapuche_helmet` `gaucho_hat` `llanero_hat`

## Own pieces
Everything is modelled in centimetres round the ear canals (x forward, y left, z up) and moved to the skeleton by `finish(parts, cover, fit)`.
`cap(rows, mat, fit)` / `crown(rows, ...)` a hat turned round the head's own outline → `Shell` (`.at(angle, height) .frame() .belt() .cord() .part()`), `Wind` wound cloth (`.lap() .rope() .dome()`), `drape`/`drop`/`aventail` hanging cloth and mail, `fur` `pelt` `boa` `tassel` `feather` `plume` `aigrette` `horn` `knot` `strap` `chin` `brooch` `finial`.
Own materials: `"cloth pat=<pattern>,#c1,#c2 kind=cotton|silk|velvet|linen|muslin size=1 gold=1"`, `"fur #.."`, `"mail #.."`, `"curl #.."` (lambskin), `"basket kind=twill|coil|braid|leaf|open #.."`, `"inlay #steel gold=#.. pat=arabesque"`, `"carved #wood"`.
