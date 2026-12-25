# Mega Earth Co-op: start here, Claude

**Read [docs/HANDOFF.md](docs/HANDOFF.md) before you do anything.** It has the state of the work, every decision, what the user liked and
disliked, and how to set up a new PC. Keep it up to date when something is finished or decided: the user works on two PCs, and Claude's
own memory stays on the PC where it was written.

## What this is

A ready-to-play co-op campaign for Civilization VI (Rise and Fall, Gathering Storm) for the user and a friend: a giant Earth map, 33
civilizations of 1750 to 1890, 29 city-states, and a launcher (`MegaEarthCoop.exe`) that downloads `mods/` from the main branch at every start.

## Where we stand (25 December 2026)

* The campaign (map, civilizations, rules, launcher, shorter AI turns) is finished and on main.
* Now every military unit of every civilization gets its own 3D model, made in Blender from nothing but code: 738 models. The method is
  proven on five test soldiers ([docs/units/five_soldiers.jpg](docs/units/five_soldiers.jpg)).
* **The user has not said yes or no to them yet. No work on the 738 units before a yes.**

## Next step

1. Read the user's verdicts on their private page "Five test soldiers" (`list_artifacts`, then `db_list` with the collection `feedback`;
   the document `ALL` is the yes or no). On 25 December it was empty. If it still is, ask: should I start on the units at this level?
2. After a yes: "After the yes" in [docs/HANDOFF.md](docs/HANDOFF.md). If something is marked "fix": that first.

## Rules that always hold

* **Commit and push only when the user asks for it**, and each OK covers that push only. A push to main reaches both players at their next
  start. Never touch `mods/` or the exe in passing.
* **This repository is public.** No names, e-mail or Steam names, keys, saves or logs. No file of the game and no picture of its art.
* **Nothing copyrighted**: only free pictures (public domain, CC0, CC BY, CC BY-SA) with credit, or things made here.
* **No downloaded 3D models, scans, textures or asset packs.** The user refused them: the method has to work for units nobody offers.
* Units keep exactly the stats of the unit they replace; only the two special ones of each civilization get a buff. Nothing is put into the
  game until the user asks.
* Rule changes are plain constants, the same for humans and AI. Whatever changes AI decisions, unit counts or rules needs the user's OK first.
* Show pictures early. When something the user criticized is fixed, show before and after at once and polish later.
* Big multi-agent workflows only when the user asks for them in words. They switched Ultracode off.
* Test games only on copies of saves, never on the user's own. Do not sign in to Steam, restart it, or end programs you did not start.

## Where things are

| | |
|---|---|
| [docs/HANDOFF.md](docs/HANDOFF.md) | state, decisions, setup of a new PC |
| [tools/u3d/METHOD.md](tools/u3d/METHOD.md) | how a unit is made: the method in force, with all commands |
| `tools/u3d/real/` | the tools of that method; `real/men/*.py` are the five recipes |
| `tools/u3d/kit/`, `GUIDE*.md` | older toolkits: firearms, blades and hats are good, the people in them were rejected |
| `tools/u3d/design/` | what each unit looks like, 17 of 33 civilizations done |
| `tools/units/` | the list of all units, their reference pictures (`ref/`) and the gallery page |
| [README.md](README.md), [docs/](docs) | the game part: how to play, rules, map, engine changes, tests |

If `tools/u3d` or `tools/units` is missing, this folder came from GitHub's "Download ZIP". Use `git clone` instead: the ZIP leaves them out,
because the launcher downloads it at every start.
