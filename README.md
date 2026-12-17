# Mega Earth Co-op

A co-op campaign for **Civilization VI: Gathering Storm** on the largest Earth map there is: 230 x 116 tiles,
25 or more AI civilizations that all start where they belong on the globe, and 20 city-states.

The launcher does everything: it downloads and installs the mods, starts the game and opens a lobby with all
settings and AI players, or finds your friend's lobby and joins it. You choose your civilizations and press Ready.

## Playing

You both need Windows 10 or 11 and Civilization VI **on Steam** with *Rise and Fall* and *Gathering Storm*.
The game needs up to 13 GB of memory late in a game and 8 GB of video memory for this map, so a PC with 16 GB is
the minimum and 32 GB is better. Close other games first.

1. Download [MegaEarthCoop.exe](https://github.com/TelemanusPax/Civ_6_Mega_Earth_Coop/raw/main/MegaEarthCoop.exe) and
   start it. Windows may warn about an unknown publisher, because the program is not signed: *More info*, *Run anyway*.
2. One of you chooses **Host**, the other **Join**. Use the same room name, then press **Start Civilization VI**.
3. Only the very first time, the game shows a legal notice. Click *Continue*.
4. The lobby opens by itself. Choose your civilizations and press Ready. An AI player that has your civilization
   takes another one.
5. Loading takes 6 to 9 minutes. The game can look frozen during that time, so just let it work.

**Always start through the launcher**, both of you, also to continue a game. The map is too big for the game as it
is, and the launcher raises two limits while the game starts. Started from Steam, the game would freeze.

* **Continue a game:** the host chooses the saved game in the launcher, the friend joins as usual.
* **Connection lost:** press *Start* with *Join* again while the host keeps the game open.
* **Join does not find the room:** check that both of you typed the same room name and that Steam is online.
  The host can also invite you from the lobby (*Friends* tab).

### Settings for the host

| Setting | Default | |
|---|---|---|
| AI players | 25 | Up to 36. Only leaders that the host owns are used. |
| City-states | 20 | Up to 24 |
| AI difficulty | Prince | For the AI players. You choose your own difficulty in the lobby. |
| Game speed | Standard | |
| Last era | No limit | Technologies and civics after this era do not exist. |
| Turn limit | On | After turn 500 (Standard speed) the best score wins. You can play on after that. |
| One team | On | You share technologies, visibility and victory. |
| Rules | On | See below. Every rule can be switched off. |

## What is in it

Everything lives in six small mods. The launcher installs them when it starts the game and removes them when the game
closes, so your other Civilization VI games stay as they are.

| Mod | What it does |
|---|---|
| [Map](mods/MegaEarthMap) | *YnAMP - Largest Earth*, ported to the current game: same size and terrain, now with rivers, cliffs, continents, 34 natural wonders, 42 volcanoes, all resources, and start positions for 77 leaders and 48 city-states. |
| [Rules](mods/MegaEarthRules) | Longer eras, faster units, no upkeep, no loyalty, removable districts, last era. |
| [No sea level rise](mods/MegaEarthNoSeaRise) | The coasts never change. The rest of the climate system (storms, floods, droughts, melting ice) stays. |
| [Units](mods/MegaEarthUnits) | More and smaller figures per unit, so that units fit the scale of the map. |
| [Smooth Turns](mods/MegaEarthSmoothTurns) | While the AI players take their turns, units move and fight in quick mode, so the turns do not wait for hundreds of animations. Your own turn keeps your own settings. See [docs/late-game-speed.md](docs/late-game-speed.md). |
| [Lobby](mods/MegaEarthLobby) | Raises the lobby's limit of 12 players and sets everything up. |

### Credits

These mods replace Workshop mods that no longer work or do not work together. Thank you to their authors:

* Map: [YnAMP](https://github.com/Gedemon/Civ6-YnAMP) and [YnAMP - Largest Earth](https://steamcommunity.com/sharedfiles/filedetails/?id=1319390557)
  by **Gedemon**, converted from the Civilization IV map by **Genghis Kai**
* Units: the ideas and numbers of [R.E.D. Modpack](https://steamcommunity.com/sharedfiles/filedetails/?id=870768749) by **Gedemon**,
  [Rise and Fall](https://steamcommunity.com/sharedfiles/filedetails/?id=1297879416) by **GeloDGreat** and **Gedemon**,
  [Gathering Storm](https://steamcommunity.com/sharedfiles/filedetails/?id=1655820012) by **Gedemon**
* Longer eras: the balance values of [Extended Eras](https://steamcommunity.com/sharedfiles/filedetails/?id=2123444827) by **p0kiehl** and **Zee**
* Faster units: [More Movement](https://steamcommunity.com/sharedfiles/filedetails/?id=1093506745) by **p0kiehl**
* No upkeep: [Remove Maintenance Costs](https://steamcommunity.com/sharedfiles/filedetails/?id=2409225495) by **thecheat789**
* No loyalty: [Disable Loyalty](https://steamcommunity.com/sharedfiles/filedetails/?id=1988685982) by **T1meLord**
* Last era: [Real Era Stop](https://steamcommunity.com/sharedfiles/filedetails/?id=880843004) by **Infixo**
* Removable districts: [Removable Districts](https://steamcommunity.com/sharedfiles/filedetails/?id=970184582) by **TC** and **qqqbbb**

Civilization VI belongs to Firaxis Games and 2K. No file of the game is in this repository: where a mod needs one
(the lobby screen, the unit art), the launcher makes it from the game on your own PC.

## What the launcher changes on your PC

* While the game runs, six `MegaEarth...` folders are in `Documents\My Games\Sid Meier's Civilization VI\Mods`.
  The game would use every mod in that folder in all your games, so the launcher removes them again when the game closes.
* It keeps its settings and the last download in `%LOCALAPPDATA%\MegaEarthCoop`.
* While the game runs, it sets the game's option `LobbyZone` to a number made from the room name. That is why the two
  of you see only each other's lobby. Your old value comes back when the game ends.
* It raises two limits in the memory of the running game. No file of the game is changed.
  [docs/engine-limits.md](docs/engine-limits.md) explains them. This part fits one version of the game
  (1.0.12.74, DirectX 11). After a game update the launcher stops with a message until it has been adapted.

## Development

```
launcher/   the launcher (C#, .NET Framework 4.8, part of Windows)
mods/       the six mods
tools/      builds the map, checks mods and launcher, runs automated tests in the game (Python 3.11)
test/       a test-only mod (5x speed, AI plays everything) and test scenarios
docs/       background
```

| | |
|---|---|
| `dotnet build launcher -c Release -o build/launcher` | builds the launcher |
| `build\launcher\MegaEarthCoop.exe --pack mods` | starts it with the mods of this folder instead of a download |
| `python tools/check_lobby.py` | plays through the lobby scripts without the game |
| `python tools/check_rules.py` | compares the rules with the Workshop mods they replace |
| `python tools/build_map.py` | builds the map from the original's terrain |
| `python tools/dev_run.py test/scenarios/lobby.json` | starts the game with a scenario and follows its logs |
