# Mega Earth Co-op

A co-op campaign for **Civilization VI: Gathering Storm** on the largest Earth map there is: 230 x 116 tiles,
28 civilizations that all start where they belong on the globe, and 20 city-states. You and your friend play two
of the civilizations, AI players all the others.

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
4. The lobby opens by itself, with all 28 civilizations. You start as America and your friend as Arabia. To play
   another civilization, click its row and choose **Swap**: you take over its slot and the AI player takes over
   yours. Then press Ready.
5. Loading takes 6 to 9 minutes. The game can look frozen during that time, so just let it work.

**Always start through the launcher**, both of you, also to continue a game. The map is too big for the game as it
is, and the launcher raises two limits while the game starts. Started from Steam, the game would freeze.

* **Continue a game:** the host chooses the saved game in the launcher, the friend joins as usual.
* **Connection lost:** press *Start* with *Join* again while the host keeps the game open.
* **Join does not find the room:** check that both of you typed the same room name and that Steam is online.
  The host can also invite you from the lobby (*Friends* tab).

### Controls and music

* **Arrow keys** go through your military units that wait for orders, **Shift + arrow keys** through all of them, also
  those that sleep, are fortified or heal. This also works while the other players move: you can look, and give orders
  on your turn. The camera moves with **W, A, S, D** instead of the arrow keys.
* **Music** in the pause menu (Esc) lists the theme of every civilization in its four versions (Ancient, Medieval,
  Industrial, Atomic). Tick the ones you like (or a whole civilization at once), then *Play my playlist*. *Play* on a
  line plays that theme now, *Repeat one* plays it again and again, *Shuffle* mixes the order. *Game music* goes back to
  the game's own music. Only you hear your playlist; your friend has their own.

### Settings for the host

| Setting | Default | |
|---|---|---|
| City-states | 20 | Up to 24 |
| AI difficulty | Prince | For the AI players. You choose your own difficulty in the lobby. |
| Game speed | Standard | |
| Start era | Ancient | Everybody starts in this era, with the units, technologies and civics the game gives for it. |
| Last era | No limit | Technologies and civics after this era do not exist. It cannot be before the start era. |
| Turn limit | On | After turn 500 (Standard speed) the best score wins. You can play on after that. |
| One team | On | You share technologies, visibility and victory. |
| Rules | On | See below. Every rule can be switched off. |

### The civilizations

Every game has the same 28, each at its place on the globe:

America (Teddy Roosevelt), Arabia (Saladin), Australia (John Curtin), Aztecs (Montezuma), Brazil (Pedro II),
China (Qin Shi Huang), Cree (Poundmaker), Egypt (Cleopatra), England (Eleanor of Aquitaine), France (Catherine de
Medici), Germany (Frederick Barbarossa), Hungary (Matthias Corvinus), Inca (Pachacuti),
India (Chandragupta), Japan (Hojo Tokimune), Kongo (Mvemba a Nzinga), Korea (Seondeok), Mali (Mansa Musa),
Māori (Kupe), Mapuche (Lautaro), Mongolia (Genghis Khan), Norway (Harald Hardrada), Ottomans (Suleiman),
Rome (Trajan), Russia (Peter the Great), Scythia (Tomyris), Spain (Philip II), Zulu (Shaka). Phoenicia and Sumeria
are left out so the Middle East is less crowded; you can still pick them in the lobby.

* **Swap** in the lobby is the way to play one of them. Picking a leader in your own list works as well: the AI
  player who had it takes over your old one.
* You can also pick a civilization from outside the list. The one you had then goes to an extra AI player, so all
  28 stay in the game. An AI player of the list cannot be removed: it comes back.
* If the host does not own a leader of the list, another leader of the same civilization takes its place, or else
  a civilization from a short list of substitutes (Greece, Persia, Indonesia ...).
* Where two of them would start too close, a start moved by a tile or a few: the Ottomans start in Constantinople,
  Japan in Kamakura and Hungary at Buda and Pest, and Catherine and Eleanor a tile away from Paris and
  Oxford. All 28 start at least 8 tiles apart.
* The list is in [mods/MegaEarthLobby/UI/MegaEarthSetup.lua](mods/MegaEarthLobby/UI/MegaEarthSetup.lua).

### Getting an update

Close the game and the launcher on both PCs and start the launcher again. It downloads the newest mods and replaces
itself. Both of you need the same version, so do this before you play together. New rules (the line-up, builder charges,
districts on strategic resources, unit costs, amenities, range and sight) apply to games started after the update; a game saved before keeps its rules. The
shorter AI turns apply to every game.

## What is in it

Everything lives in seven small mods. The launcher installs them when it starts the game and removes them when the game
closes, so your other Civilization VI games stay as they are.

| Mod | What it does |
|---|---|
| [Map](mods/MegaEarthMap) | *YnAMP - Largest Earth*, ported to the current game: same size and terrain, now with rivers, cliffs, continents, 34 natural wonders, 42 volcanoes, all resources, and start positions for 77 leaders and 48 city-states, and a color of its own for every leader, so no banner is drawn without color. |
| [Rules](mods/MegaEarthRules) | Longer eras, faster units, no upkeep, no loyalty, removable districts, last era, triple builder and engineer charges, districts on strategic resources, a resource cost for every military unit with a militia for those who run out, triple amenities, +1 range for siege units, +1 sight for units and territory. [docs/rules.md](docs/rules.md) has the details of the last six. |
| [No sea level rise](mods/MegaEarthNoSeaRise) | The coasts never change. The rest of the climate system (storms, floods, droughts, melting ice) stays. |
| [Units](mods/MegaEarthUnits) | More and smaller figures per unit, so that units fit the scale of the map. |
| [Smooth Turns](mods/MegaEarthSmoothTurns) | *Quick Movement* and *Quick Combat* are on and locked for every player, so the turns do not wait for hundreds of animations. See [docs/late-game-speed.md](docs/late-game-speed.md). |
| [Controls](mods/MegaEarthControls) | Arrow keys cycle through your military units, W, A, S, D move the camera, and a music playlist in the pause menu. Only changes what each player sees and hears. |
| [Lobby](mods/MegaEarthLobby) | Raises the lobby's limit of 12 players, sets everything up and keeps all 28 civilizations in the game. |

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
* It raises two limits in the memory of the running game, makes the AI turns shorter
  ([docs/late-game-speed.md](docs/late-game-speed.md)) and allows districts on strategic resources. No file of the game is changed.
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
