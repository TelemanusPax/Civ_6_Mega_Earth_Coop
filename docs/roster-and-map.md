# The roster and the larger map

What was decided for the 33 civilizations and the 256 x 128 map, how they are built, and what the next step (making each
civilization unique) can build on. How the turns got faster is in [late-game-speed.md](late-game-speed.md).

## Decisions

* **33 civilizations and 29 city-states.** Together 62, the most the game can have. The list is
  [civ_plan/roster_v2](civ_plan/roster_v2/README.md); the data is `tools/civs/roster.py`. All city-states are in every game, so the
  number is no longer a setting.
* **Hawaii is the city-state Honolulu**, no longer a civilization (decided on 2026-12-23, after the roster was approved with 34 and 28). It has the bonus of Kabul,
  which is in the base game, and its symbol is the sea turtle picked for the civilization.
* **Plain.** No civilization or leader has an ability, a unit, a building or an agenda of its own. `python tools/check_civs.py` counts them: 0.
  The AI still gets one random agenda each, as every leader of the game does.
* **Only the two expansions are needed.** Building styles, unit clothing, music and city-state bonuses come from the base game, Rise and Fall
  and Gathering Storm, never from another pack, so both players see the same.
* **Paintings instead of 3D leaders.** Every picture is in the public domain or CC0, 499 to choose from in three rounds (the third, 147 paintings, is for the 12 civilizations the user commented on; `ROUND_3` in `pictures.py` says where it begins); `tools/civs/SOURCES.json` has the page, the maker
  and the licence of each. Civilization and city-state symbols are drawn by `tools/civs/emblems.py` and `city_states.py`, the
  frames are rendered with Blender: a plain dark walnut one for the game (`frame_plain_blender.py`), a carved gilt one for the showcase (`frame_blender.py`).
* **Up to four paintings for each leader.** They take turns on the diplomacy screen, one every 10 seconds, in a random order that goes on where it was when
  the leader is opened again. The first one picked is the main one: round icon, loading screen, and the person on it is the leader.
* **The first map stays** (`Maps/MegaEarth.Civ6Map`), only for games saved on it. New games always use the larger one.

Where two leaders were named:

| Civilization | Leader | Why |
|---|---|---|
| Prussia | Frederick the Great | He made Prussia a great power, and his portraits are the best of the choices |
| United States | George Washington | The founder, in the middle of the period, with the best paintings |
| Vietnam | Gia Long | He united the country and gave it its name |

Named after the main painting picked in the showcase (2026-12-23):

| Civilization | Leader |
|---|---|
| Spain | Francisco Pizarro |
| Austria-Hungary | Maria Theresa |
| Ottomans | Selim III |
| Durrani | Dost Mohammad Khan |
| Marathas | Shivaji |
| Mexico | Agustín de Iturbide |

If another person becomes the main painting, change `roster.py`, `MegaEarthSetup.lua`, `starts_larger.py` and `faces.py` together, then build the map again.

For some leaders no likeness from life exists. The showcase says so for each picture concerned; those show the leader as a later
artist imagined him, or somebody of the same people and time.

## The map

| | First map | Larger map |
|---|---|---|
| Size | 230 x 116 | 256 x 128 |
| Tiles | 26,680 | 32,768 |
| Land tiles | 10,956 | 13,750 (+26 %) |
| Strategic deposits | 903 | 1,132 (+25 %) |
| of them more than 3 tiles from the sea | 429 | **0** |
| All resources | 3,583 | 4,458 |
| Natural wonders / volcanoes | 34 / 42 | 34 / 42 |

`python tools/build_map.py` builds both. `mapbuilder/larger.py` stretches the land (Europe keeps its size relative to the rest, the empty Arctic
is cut, the Americas move north), `larger_resources.py` places the resources, `starts_larger.py` the starts.

**Strategic resources** are at the same real places as on the first map, more of them for the larger land. A deposit further than
three tiles from the sea moves to the nearest coast of the same land. Europe has a quarter more than the rule for the others gives. "The sea" is a body of water
of at least 10 tiles, what the game itself calls a coast, so the Caspian and the Great Lakes count.

Counted again from the finished map file, for the 33 capitals (tiles to the nearest deposit):

| | Horses | Iron | Niter | Coal | Oil | Aluminum | Uranium |
|---|---|---|---|---|---|---|---|
| Half of the capitals within | 3 | 4 | 4 | 4 | 5 | 5 | 6 |
| Farthest | 12 | 14 | 12 | 13 | 13 | 11 | 12 |

The far ones are the capitals deep inland: Mughals, Lunda, Lakota, Durrani. Their deposits lie on the nearest coast, because of the
three-tile rule.

## How a civilization is put together

```
tools/civs/roster.py       who: names, leader, start, music, building style, city-states
tools/civs/names.py        city names, texts
tools/civs/colors.py       colors
tools/civs/pictures.py     the paintings to choose from, and which part of each is shown
tools/civs/picks.json      the choices from the showcase; without it the suggested ones
tools/build_civ_art.py     makes the pictures of the mod     (needs build/art/src: tools/civs/fetch_pictures.py)
tools/build_civs.py        writes mods/MegaEarthCivs
tools/check_civs.py        looks for broken links and missing texts
tools/build_showcase.py    the page to choose from
```

What the game needs of a leader without a 3D figure:

| Where | Picture |
|---|---|
| Lists, ribbon, banners | icon atlases, 22 to 256 pixels |
| Loading screen | the painting in its frame (`LoadingInfo.ForegroundImage`) on a wall in the color of the civilization |
| Diplomacy | a wall in the color of the civilization; `MegaEarthFrame_*` and `MegaEarthPainting_*` hang on it, wide or tall as the painting is. `PART` in `UI/LeaderPainting.lua` is their size: 0.59 of the free space, 65 % of what it first was, at the user's wish |

`ArtDefs/Leaders.artdef` gives each leader a music theme of the game (20 themes for 33 leaders). `build_civs.py` also enters the civilizations in the game's lists of
named rivers, mountains, deserts, lakes and seas, so that the names on the map fit the places.

The game puts another leader's 3D figure in front of the picture if a leader has none. `UI/DiplomacyActionView_MegaEarth.lua` answers the calls
that concern the figure and `UI/LeaderPainting.lua` shows the painting instead. The game's own diplomacy script runs unchanged. It
also makes diplomacy open at once: there is no figure to load.

Which paintings a leader has is in `UI/MegaEarthPaintings.lua`, not in the game's database, so changing the paintings does not touch the rules or saved games.
`SECONDS_EACH` in `UI/LeaderPainting.lua` is the time each one hangs. The order is drawn on each player's own PC and has nothing to do with the game's
shared random numbers, so two players may see different paintings and stay in step.

## Ideas for the unique abilities

`mods/MegaEarthCivs/Uniques/README.md` says how to add them. Things that came up while building:

* **The Māori need early ocean travel.** This is the most urgent one.
* **Inland civilizations** (Mughals, Lunda, Lakota, Durrani) are far from the strategic deposits. Something that eases this would suit them:
  Lakota and Comanche horsemen without horses, Durrani gunsmiths, Mughal artillery.
* **Europe is crowded**: abilities that pay off with few cities (Prussia: drill, Austria-Hungary: many peoples, Britain: the
  sea) are better there than ones that need land.
* Abilities of leaders the game already has as other civilizations (Zulu, Brazil, Ethiopia, Vietnam) can start from the game's own.
* The AI judges what it knows. Plain bonuses on yields, combat and production help it; abilities that need a plan (a certain building order, a
  certain tile) only help people.
* Rather keep each ability to modifiers the game has. New Lua that runs for every unit or tile would cost turn time.
