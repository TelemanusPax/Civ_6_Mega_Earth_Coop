# Design sheets: what exactly each unit looks like

One file per civilization: `design/<CIV>.json`. A builder who has never heard of the unit must be able to build it from the sheet alone, and a historian must find nothing wrong in it.
Check a file with `python design_check.py <CIV>`.

```json
{
  "civ": "BRITAIN",
  "style": {
    "colours": ["madder red #8e2a24", "..."],
    "emblems": ["..."],
    "faces": "which peoples, skin (#hex), hair, beards, typical ages; differences between the periods",
    "ground": {"default": "grass", "MM": "mud"},
    "patterns": "typical cloth, ornament, lettering",
    "avoid": "anachronisms, wrong clichés, sacred or offensive things"
  },
  "units": {
    "MM": {
      "name": "New Model Army Musketeer",
      "year": 1645,
      "line": "One lively sentence for the gallery: who they were and what they are known for.",
      "basis": "documented",
      "known": "What the design rests on (finds, pictures, regulations, texts) and what is guessed.",
      "sources": ["..."],
      "figures": [
        {
          "role": "musketeer",
          "people": "English", "sex": "m", "age": 26, "build": "average", "skin": "#c98f6d",
          "face": "weather-beaten, broken nose", "hair": "brown, to the collar", "beard": "short moustache",
          "head": "Black felt hat #2a2622, round crown, 8 cm brim, thin white ribbon",
          "upper": ["Linen shirt #d9d0ba, collar 5 cm turned down over the coat", "Coat of venice red wool #9a3329, to the hip, 12 pewter buttons, grey lining, cuffs turned back with blue facing #3b4f6b"],
          "lower": ["Grey wool breeches #6f6a60, full, gathered below the knee, tape ties"],
          "feet": "Knitted grey stockings, straight-last shoes of brown leather with latchets",
          "gear": ["Buff leather bandolier from the left shoulder with twelve blue wooden flasks, bullet bag and priming flask", "Linen snapsack on the back"],
          "weapon": "English matchlock musket, 117 cm barrel, plain stock, lit match in the left hand",
          "other": ["Tuck (sword) at the left hip in a black scabbard"],
          "fights": "Fires, reloads with the ramrod, clubs with the butt",
          "moves": "musket",
          "condition": "Six weeks on campaign: muddy to the knee, faded shoulders"
        }
      ]
    },
    "BB": {
      "name": "HMS Dreadnought", "year": 1907, "line": "...", "basis": "documented", "known": "...", "sources": ["..."],
      "machine": {
        "type": "Dreadnought battleship", "size_m": [160.6, 25.0, 8.0],
        "shape": ["features from bow to stern, or nose to tail, in the order one sees them"],
        "colours": ["hull and upperworks dark grey #5f6468", "boot topping #2b2b2b", "below water #7a2f28", "deck teak #b59a6e"],
        "marks": ["White ensign at the stern"], "weapons": ["five twin 12-inch turrets: ..."],
        "condition": "well kept, rust streaks below the hawse pipes", "crew": "a few sailors in blue on deck",
        "base": "name of a type that other civs also use (UH-1B, Vickers 25-pounder, Mi-4 ...) or empty"
      }
    }
  }
}
```

- `figures`: SC MM M1 LI RA M2 IN M3 SO one man (or woman); PS two (pike, shot); CV CU one `rider` plus `mount` (animal, colour, tack, saddle cloth, armour, mane and tail); AT and MG two (gunner, helper); BO FC AR a `machine` (the gun) plus one or two crew in `figures`; TK a `machine` plus the commander or gunner in the hatch if one is seen.
- `basis`: `documented` (pictures or objects), `texts` (known from writing only), `extrapolated` (from the same culture or neighbours), `what-if`.
- `ground`: grass dry sand mud red stone beach snow ice jungle deck sea river air.
- `moves`: musket line rifle hunter sniper pistol spear spear_shield pike sword sword_shield two_hand axe club_shield knife bow crossbow throw staff rocket mgun gun_crew rider.
- Colours always as a name plus `#hex` as seen in daylight; real dyes and metals, not toy colours.
- A `mount` for riders: `{"animal": "horse", "colour": "...", "tack": ["..."], "armour": "", "tail": "..."}`.
- Optional everywhere: `"with"`: an animal or thing at the unit's side (a scout's dog, a falcon, a pack llama).
- Optional: `"picture"`: a better free picture for the gallery `{"file": "File:... on Wikimedia Commons", "licence": "...", "author": "...", "why": "..."}`.

## Still to write

17 sheets are done. Missing: SOKOTO ZANZIBAR LUNDA ZULU PERSIA DURRANI MARATHAS KAZAKHS VIETNAM JAVA TLINGIT COMANCHE MEXICO GRAN_COLOMBIA PERU BRAZIL.
The older sheets still describe the seven Atomic units (MG SO HE DD CR FI BM), which nobody builds any more.

How the finished ones were made: own knowledge first, a search only where in doubt; one precise moment per unit (year, place, regiment); a clear silhouette and one colour accent for each; no swastikas or party symbols, nothing sacred as
decoration, no real living persons; at the end `python design_check.py <CIV>`. MEXICO and BRAZIL are well documented: let a second pair of eyes check them. TLINGIT and COMANCHE may be immersive historical fiction where nothing is known, built on real art and materials.

These units have no reference picture; they rest on texts:

| Unit | What it is | Where to look |
|---|---|---|
| SOKOTO_BO, FR, PR | Zaria wall gun, Niger River flotilla, Kede war canoe | Barth, Clapperton, Lander, Baikie, Nadel |
| ZANZIBAR_M3 | fighter of the revolution of January 1964 | contemporary reports |
| LUNDA_SC, PR | pombeiro (travelling trader), Congo war canoe | Cavazzi, Baptista and José, Livingstone, Stanley, Cameron, Torday |
| PERSIA_SC | shatir, the king's running footman | Chardin, Tavernier, Olearius, Morier |
| JAVA_SC | telik sandi, spy of Mataram | Babad Tanah Jawi, De Graaf |
| PERU_M3 | ronda campesina of Cajamarca, 1970s | |
| ASHANTI_M3, SC, BENGAL_SC, MUGHAL_SC | see their sheets | |
