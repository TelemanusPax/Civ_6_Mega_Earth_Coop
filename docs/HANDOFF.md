# State of the work, for whoever continues it

Written on 25 December 2026, when the work moved to a second PC. Update it when something is finished or decided.

* [In one minute](#in-one-minute)
* [Setting up a PC](#setting-up-a-pc)
* [The units: what was decided](#the-units-what-was-decided)
* [The units: where we are](#the-units-where-we-are)
* [After the yes](#after-the-yes)
* [How the units reach the players](#how-the-units-reach-the-players)
* [The game part](#the-game-part)
* [What is not on GitHub](#what-is-not-on-github)
* [Not checked](#not-checked)

## In one minute

The campaign is finished and online. The user wants to finish the civilizations before playing it. First come the units: every civilization gets
its own look and historical name for every military unit from the Renaissance to the Modern era, as realistic 3D models made in Blender. That is
738 models. Five soldiers were made to prove the method. Their page is online, and the user still has to say yes or no.

**Next:** read the verdict (see below), and start only after a yes.

Two private pages belong to the user's claude.ai account; Claude finds them with `list_artifacts` when it is signed in to the same account:

| Page | What it is | Verdicts (`db_list`, collection `feedback`) |
|---|---|---|
| Five test soldiers | old picture, turning film and close-ups of the five men | `usa` `russia` `ottoman` `lakota` `qing` `ALL`, each `{v: "good" or "fix", t: text}`. `ALL` is the yes or no. Empty on 25 December |
| Mega Earth unit gallery | reference picture, name and idea of every unit | one document per civilization, `{units: {SLOT: {v, t}}, note}` |

In the gallery the user marked these references "fix": **France PR, Spain FC** ("not a good reference image"), **Qing IN**. Everything else they
marked is good. A third page with portraits of the leaders is finished business: leave it alone.

## Setting up a PC

Everything was written on Windows 11 and needs Windows.

| Program | For | |
|---|---|---|
| Git for Windows | everything; its Git Bash runs the `.sh` files | |
| Python 3.11 | everything | `pip install numpy==1.26.4 pillow`. `python` has to be on the PATH |
| Blender 5.2 LTS | units | the normal folder, or set `BLENDER` |
| Civilization VI on Steam with both expansions | test games; the game's own models, bones and animations | not needed to build the units |
| .NET SDK | building the launcher | |
| Visual Studio with C++ | after a change of `tools/u3d/real/craft.cpp`; after an update of the game (`tools/build_engine_patches.py`, needs its LLVM tools; paths at the top of the file) | not needed otherwise |

Not needed: the Workshop mods, the Civ VI development tools, the Blender add-on MPFB (its free body data is in `tools/u3d/real/body.xz`).

```
git clone https://github.com/TelemanusPax/Civ_6_Mega_Earth_Coop.git
cd Civ_6_Mega_Earth_Coop
python tools/u3d/where.py          shows which programs were found
```

`git clone`, not "Download ZIP": the ZIP has no `tools/u3d`, `tools/units` and `docs/units`.

**Pushing** needs the user's own sign-in to GitHub on that PC (`gh auth login` or an SSH key) and their `git config user.name` and `user.email`. On the
first PC there was only an SSH key, so pushes went to the SSH address: `git push git@github.com:TelemanusPax/Civ_6_Mega_Earth_Coop.git main:main`, then
`git fetch origin main`.

**First thing to do there:** build one man and compare him with [units/usa.jpg](units/usa.jpg).

```
cd tools/u3d/real
python men/usa.py                                                              builds him, 2 to 6 minutes on 16 threads
python show.py usa.py "front,side,back" --old --shots "stand:0" --out first    picture in build/u3d/look
```

The renderer takes an RTX card if there is one, else another graphics card, else the processor. `RENDER=CPU` forces the processor, also when the video memory is too
small (a man has 1.3 to 2.4 million points; the first PC had 8 GB).

## The units: what was decided

By the user, in this order:

* Every civilization gets its own version of every unit, with a historical name and look, and **exactly the stats** of the standard unit. Two units
  per civilization are **special**: typical of the culture, and with a buff. They are marked `*` in `tools/units/roster_*.txt`, with the idea for the buff.
* Quality: at least the base game, better if possible. **Realistic, not Civilization's cartoon style**: lifelike proportions first, then detailed clothing,
  weapons and faces.
* Where the game has the right unit already (redcoat, U-boat, Impi ...), its model is reused. That is 21 units.
* Where nothing is documented, build it anyway from texts and from related units; it has to feel right for the culture. The United States and Britain are
  expected to be historically accurate. For the Native American nations immersive historical fiction is fine.
* **Scope since 24 December: Renaissance to Modern**, 23 units per civilization. Atomic and Information use the game's own units. The Atomic
  slots MG SO HE DD CR FI BM in older files are dropped.
* Four or five good humans are made once and reused for all units.
* **No downloads of models or textures.** Work out how others get good models from Blender with an AI, and make a repeatable method that starts from reference
  pictures and works for horses, guns, ships and vehicles too. If five realistic humans cannot be made, the whole unit project is dropped.
* The figures stand in a natural default pose and are fully rigged. The game's animations are put on them later, and they go into the game later still.
* At the end the gallery shows art and model side by side, with some animation.
* No swastikas or party symbols, nothing sacred as decoration, no likeness of living people.

The slots: `SC` scout, `MM` musketman, `PS` pike and shot, `BO` bombard, `CA` caravel, `FR` frigate, `PR` privateer, `M1` militia | `LI` line infantry, `CV` cavalry,
`CU` cuirassier, `FC` field cannon, `RA` ranger, `IR` ironclad, `M2` militia | `IN` infantry, `AT` AT crew, `TK` tank, `AR` artillery, `BB` battleship, `SU` submarine, `BI` biplane,
`M3` militia. 33 x 23 = 759, minus 21 of the game's own = **738**.

The United States had the P-51 as a special unit. It fell out with the Atomic era; USS Monitor (`IR`) took its place, and the user knows.

## The units: where we are

**The five men are finished**: Union infantryman of the 4th US Colored Infantry, Russian guardsman, Ottoman New Order soldier, Lakota rifleman, Qing guardsman.
Pictures: [all five](units/five_soldiers.jpg), [before and after](units/before_after.jpg), one sheet each: [usa](units/usa.jpg), [russia](units/russia.jpg),
[ottoman](units/ottoman.jpg), [lakota](units/lakota.jpg), [qing](units/qing.jpg). Each has a skeleton of 87 bones with fingers, eyes and weapon.

**How it got there.** Every complaint was about a place that had not been looked at:

| The user said | Cause | Now |
|---|---|---|
| The first five humans look terrible | a formula for everything, no reference | measured from pictures, cloth that falls, clay before color |
| Feet twisted, lower half out of proportion | the game's idle clips turn thigh, shin and foot against each other | own calm stance, measured legs |
| Awkward stance, twisted hands, popped shoulders | the skeleton of the game's figures has arms too long and joints in the wrong places | own skeleton with the game's bone names, poses that are worked out, hands that close round the weapon |
| A slight bump on the waist of all of them, seen from behind | spare cloth rolls up above the belt when the arms come down | the coat is drawn down under the belt; `waist.py` measures it |
| Stuck on one issue for some time | two hours of side effects without a picture | show the fix at once, polish after |

Faces, skin and clothes were praised ("look great"). Do not change that look without need.

**What an independent reviewer gave**: 6.5 to 7 of 10 against a close-up in a strategy game of today, 8.5 to 9 against the base game (7 = as good). Verdict: show them.

**Weak spots, first to work on after a yes:** sharply bent elbows fold too hard, and most cloth is too smooth and clean for soldiers.

**Not proven yet with this method:** horses, cannons, ships, vehicles, planes.

**Lists and sheets.** `python tools/units/read_units.py` counts the units; `python tools/u3d/design_show.py UNITED_STATES_LI` prints everything known about one. Reference pictures are in
`tools/units/ref/` with [authors and licenses](../tools/units/ref/CREDITS.md). Design sheets exist for 17 civilizations; which are missing, and how to write them, is in
[tools/u3d/design/README.md](../tools/u3d/design/README.md).

## After the yes

1. Repair the two weak spots on one of the five men and show it.
2. **United States first**: 22 units, its sheet is done. Infantry first, because everything for it exists. Then one of every new kind (a rider with horse, a gun with crew, a ship,
   a tank, a plane), and show each to the user before making more of its kind.
3. For each unit: design sheet and reference, recipe in `tools/u3d/real/men/`, gray clay from all sides, picture, a second pair of eyes, then on. The way is in
   [METHOD.md](../tools/u3d/METHOD.md), including what a new man needs first.
4. The other 32 civilizations, each after its sheet. Replace the three references that the user marked.
5. Gallery: model beside the picture. `tools/build_unit_showcase.py` builds the page; it still expects stills and films from the old `shoot.py`, so it has to learn the names of `real/`.
6. Later, when the user asks: the game's animations (turns of the joints carried over, hands and feet brought back to weapon and ground, the twist of the legs spread over hip and
   thigh), fewer points with baked detail, then into the game. See [How the units reach the players](#how-the-units-reach-the-players) first.

Afterwards, also decided but not started: three abilities, one leader ability, one district or improvement and one AI agenda for each civilization. Ideas are at the end of
[roster-and-map.md](roster-and-map.md), the place for them is [mods/MegaEarthCivs/Uniques](../mods/MegaEarthCivs/Uniques/README.md).

## How the units reach the players

The user asked how the models can reach the friend when their Blender files are too big for GitHub (25 December). The plan below went into these notes with the user's OK. **Nothing of it is built yet.**

* **The friend only needs `MegaEarthCoop.exe`.** It is 0.1 MB and contains no mods: at every start it asks GitHub for the ZIP of the main branch and unpacks `mods/`. Units arrive the same way.
* **Blender files never go to players.** A soldier is 107 to 187 MB there. The game gets a version with few triangles and the fine detail baked into textures.
* **Size to aim for: that of the game's own units, 1 to 5 MB each.** Measured in the installed game: musketman (body) 1.3 MB of textures and 1,800 triangles, conquistador (body) 4.4 MB and 2,000,
  tank 1.3 MB and 6,700, battleship 5.1 MB and 6,000. All 1,187 models of the game together take about 550 MB, because they share a lot. Ours may have more triangles, they cost little space; textures are what counts.
* **738 units at that size are about 1 to 3 GB** (an estimate). Today's ZIP is about 100 MB, and the launcher downloads all of it again whenever anything on main has changed, even a text file.
  So before the units go in:
  1. Share faces, hands, weapons, horses and fabrics between units instead of baking them again for each.
  2. Split the units into one pack per civilization, outside the main ZIP. Files attached to a GitHub release suit this: they may be up to 2 GB each, while a file in the repository may have 100 MB.
  3. Teach the launcher (`launcher/Pack.cs`) to download only packs that are new or changed. Both players still need exactly the same files, so the version check has to cover the packs.
* Start with one civilization and look at download, loading time and video memory before making the packs of the others.

## The game part

What was built, tested and left open is in [update-1750-1890.md](update-1750-1890.md). Decisions that are not written there:

* Paintings instead of 3D leaders, no new music, no copyrighted art at all. The coasts never change. True start locations.
* All civilizations and city-states are in every game, except civilizations the host removes in the lobby. 62 players are the game's limit.
* The first map stays playable for old saves. Nothing but the base game and the two expansions may be required of the friend.
* The militia stays as it is. Every military unit costs a strategic resource; support units keep the game's costs.
* Only leaders that the user owns can be used in a game: check `Modding.IsLeaderAllowed`, not the folder of the DLCs.
* Out of scope since the start: seven Workshop mods that the user had unsubscribed from. Do not bring them back.

**How test games are run**

* Always as a hosted multiplayer game, that is what the two will play. Fog of war off and the test mod with 5x speed on; that mod is for tests only and must never ship.
* `python tools/dev_run.py test/scenarios/<name>.json` starts one. It uses the real option files of the PC, backs them up first and puts them back.
* Steam has to be signed in and online. If `Steam/logs/connection_log.txt` does not end with "Logged On", ask the user: they may be playing on another PC, and a new sign-in would throw that out.
* Started from Claude's own shell, the game may say that Steam is missing, because the Claude app sees a private copy of the registry. Start it from a tab of the app's Terminal panel instead. `tools/dev_cmd.py` works from everywhere.
* `test/bench.sh` measures how long a human waits for the AI. A faster turn must not change what the AI does; `test/ingame/turn_state.lua` writes down every unit and city to compare.
* The engine changes fit exactly one version of the game, 1.0.12.74 (build 26595377, DirectX 11). After an update of the game the launcher stops until they are made again, see [engine-limits.md](engine-limits.md).

## What is not on GitHub

| What | Why | How to get it |
|---|---|---|
| `build/` (18 GB): built men, pictures, films, caches | everything in it is made by the tools | run the tool again |
| The five `.blend` files (660 MB) | GitHub takes no file over 100 MB | `python men/usa.py && bash blends.sh usa` in `tools/u3d/real` |
| Pictures of the game's own 22 units in the gallery | they show Firaxis' art | they are in the gallery page itself |
| Two reference pictures (Russia BI, Durrani CA) | license | links in [CREDITS.md](../tools/units/ref/CREDITS.md) |
| Saved games, logs, game settings, Claude's transcripts and memory | private | stay on the first PC; what matters from them is in this file |

The page "Five test soldiers" cannot be built again as a whole on another PC (`real/present.py` needs the old "before" pictures). Change single files of the page instead.

## Not checked

**Made on 25 December so that the tools run on any PC, and not tried since**, because the user wanted no more tests. No man was built and no picture rendered after these changes:

* `tools/u3d/where.py` finds Blender, game and compiler instead of fixed paths.
* `real/body.xz` replaces the add-on MPFB, `real/human.json` the game's skeleton. Their numbers were compared with the originals and are the same.
* `real/bin/` holds the cloth library ready to use. It is compiled with other settings than before (no file of Visual Studio needed) and only answered one short call. If cloth falls differently, look here first.
* `kit/studio.py: device()` picks the graphics card.
* `real/things.py` works man by man, poses moved to `real/poses/`, `extract.py` loads the list of the game's models only when it is wanted, `read_units.facts()` replaces `build/u3d/units.json`.
* `tools/u3d/machines.py` and `test/bench.sh` were one-off scripts before and are now files.

**Older:** a game on two PCs with this version, the loading screen with the plain picture frame, and an old launcher replacing itself with the newest one.
