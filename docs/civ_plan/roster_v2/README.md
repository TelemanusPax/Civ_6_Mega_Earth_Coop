# Roster version 2 (1750s-1890s)

Changes the user asked for on 2026-12-22, on top of [roster_1750-1890](../roster_1750-1890/README.md). A plan only: `tools/civs/roster.py`,
`tools/mapbuilder/starts_larger.py`, the mods and the launcher still have the first version. Tiles are on the 256x128 map (Mega Earth XL).

**34 civs and 28 city-states: 62 players, exactly the game's limit.** See [Player limit](#player-limit).

**Changed on 2026-12-23:** Hawaii became the city-state Honolulu, so it is now 33 civs and 29 city-states. The rest of this page is the plan as approved before that.

## Civs (34)

Years are the leader's rule, or the leader's best known years where there was no throne.

| # | Civ | Proposed leader | Years | Change |
|---|---|---|---|---|
| 1 | Britain | Victoria | 1837-1901 | |
| 2 | France | Napoleon | 1804-1815 | |
| 3 | Spain | Charles III | 1759-1788 | |
| 4 | Prussia | Frederick the Great | 1740-1786 | |
| 5 | Austria-Hungary | Franz Joseph I | 1848-1916 | |
| 6 | Russia | Catherine the Great | 1762-1796 | |
| 7 | Ottomans | Mahmud II | 1808-1839 | |
| 8 | Sokoto | Usman dan Fodio | 1804-1817 | |
| 9 | Ashanti | Osei Bonsu | c. 1804-1824 | |
| 10 | Ethiopia | Menelik II | 1889-1913 | |
| 11 | Zanzibar | Said bin Sultan | 1806-1856 | |
| 12 | Lunda | Nawej II | c. 1800-1852, sources differ | Leader gets a name; "Mwata Yamvo" is the title |
| 13 | Zulu | Shaka | c. 1816-1828 | |
| 14 | Persia | Naser al-Din Shah | 1848-1896 | |
| 15 | Durrani Empire | Ahmad Shah Durrani | 1747-1772 | |
| 16 | Mughal Empire | Shah Alam II | 1760-1806 | |
| 17 | Marathas | Mahadji Shinde | 1768-1794 | |
| 18 | Bengal | Siraj ud-Daulah | 1756-1757 | |
| 19 | Kazakhs | Ablai Khan | 1771-1781 | |
| 20 | Qing China | Qianlong | 1735-1796 | |
| 21 | Japan | Meiji | 1867-1912 | |
| 22 | Vietnam | Gia Long | 1802-1820 | Start moves south, Huế (126,71) to Gia Định, now Saigon (126,63) |
| 23 | Java | Diponegoro | Java War, 1825-1830 | |
| 24 | Hawaii | Kamehameha I | 1795-1819, all islands from 1810 | **New**, starts at Honolulu (179,82) |
| 25 | Māori | Tāwhiao | 1860-1894 | |
| 26 | Tlingit | K'alyaan | Battle of Sitka, 1804 | |
| 27 | Lakota | Sitting Bull | Little Bighorn, 1876 | |
| 28 | Comanche | Quanah Parker | 1870s | |
| 29 | United States | George Washington | 1789-1797 | |
| 30 | Mexico | Benito Juárez | 1858-1872 | |
| 31 | Gran Colombia | Simón Bolívar | 1819-1830 | |
| 32 | Peru | Andrés de Santa Cruz | 1836-1839 | |
| 33 | Brazil | Pedro II | 1831-1889 | |
| 34 | Mapuche | Calfucurá | c. 1830s-1873 | |

Removed as civs: Egypt, Joseon and Merina (now city-states) and Siam.

### Why Hawaii

- It fits the period, and its islands are the only group in the open Pacific with room for a real start: 18 usable land tiles. Tonga, Samoa,
  Fiji and Tahiti have 1 to 4 land tiles each on this map.
- Three cities fit in the home islands at the plan's spacing of 4 tiles. After that Hawaii has to cross the ocean, so it needs the same early
  ocean travel that the plan assumes for the Māori. Without it Hawaii stays at three cities for a long time.
- The Honolulu city-state goes, because the civ starts on its tile.

## City-states (28)

### New

| City-state | People | Type | Tile | Note |
|---|---|---|---|---|
| Cairo | Egypt | Scientific | 47,77 | The old Egypt start |
| Lisbon | Portugal | Trade | 9,84 | Coast, 8 tiles from Madrid |
| Ghardaïa | Berbers | Trade | 22,76 | Northern Sahara, an oasis within 2 tiles, 12 from Marrakesh |
| Georgetown | Guyana | Industrial | 239,66 | Coast |
| Hanseong | Joseon | Cultural | 140,98 | The old Joseon start; Cultural has the fewest city-states |
| Lahore | Sikhs | Militaristic | 87,87 | 7 from the Mughal capital, 9 from the Durrani capital |
| Antananarivo | Merina | Cultural | 66,30 | The old Merina start |
| Diriyah | Emirate of Najd | Religious | 64,70 | An oasis within 2 tiles, 11 from Muscat |
| Reykjavík | Iceland | Cultural | 4,124 | Coast |

### Moved

| City-state | People | Type | Tile | Note |
|---|---|---|---|---|
| Kathmandu | Nepal | Militaristic | 102,84 to 103,86 | Was already a city-state. 8 mountains within 3 tiles, none next to it, open to the south |

### Kept

Stockholm, Rome, Marrakesh, Omdurman, Bissandugu, Mengo, Pretoria, Muscat, Lhasa, Srirangapatna, Ava, Kutaraja, Manila, Sydney, Ottawa,
New Echota, Cap-Haïtien, Asunción.

### Dropped (user's decision, 2026-12-22)

| City-state | People | Why this one |
|---|---|---|
| Shuri | Ryukyu | A single-tile island |
| Anadyr | Chukchi | Far Arctic corner, few players will ever meet it |
| Gunib | Caucasian Imamate | Gives the Middle East and Russia more room |
| Red River | Métis | Close to the Lakota, and Ottawa already covers Canada |

Types of the 28: 5 Scientific, 5 Religious, 5 Industrial, 5 Trade, 4 Militaristic, 4 Cultural.

## Player limit

The game's own lobby code calls 62 the hardwired maximum of players (`MAX_EVER_PLAYERS` in `StagingRoom.lua`). Civs and city-states share it.

| | Civs | City-states | Total |
|---|---|---|---|
| First version | 37 | 24 | 61 |
| Everything asked for, before the drops | 34 | 32 | 66 |
| **Final** | **34** | **28** | **62** |

The roster is full: a new civ or city-state can only come in for another one.

## Every civ and city-state must appear

What stands in the way today:

- The launcher asks for 20 city-states by default (`launcher/Settings.cs`) and allows 24 at most (`launcher/MainWindow.cs`), so some are
  left out at random. Both have to become 28.
- The map allows 24 (`MAX_CITY_STATES` in `tools/build_map.py`). It has to become 28, and the civ limit 34 instead of 38.
- Settings saved by an older launcher may still hold 20, so the number should be fixed by the roster and not be a choice.

When the count equals the number of city-states on the list, the game has none to leave out. More than 24 city-states has not been tried in this
project. A test game has to confirm that all 28 are on the map at turn 1, and that removing a civ in the lobby still leaves all 28.

## Still to do when this goes into the game

- New for Hawaii: emblem, colors, leader picture, city names, building style and music.
- City names to take out of civ lists because a city-state now has them: Lahore (Mughal Empire) and Manila (Spain, already
  a clash in the first version).
- Vietnam's first city name becomes Gia Định instead of Huế.
- Simulate the borders again. The land scores of the first version no longer hold around Egypt, Korea, Siam, Vietnam and Madagascar.
