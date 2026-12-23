-- ===========================================================================
--	Mega Earth Co-op: what every game has in common
--	The host's own choices (game speed, start era ...) come from the launcher.
-- ===========================================================================
MegaEarthSetup = {
	Ruleset = "RULESET_EXPANSION_2",

	Mods = {
		"ccdef404-cd68-48a8-bfd2-8a677593149b",		-- MegaEarthMap
		"54f26ee2-26f6-479c-85f3-7f7199ca254b",		-- MegaEarthRules
		"d09f0bda-1794-45a1-8f1f-32d011e16961",		-- MegaEarthNoSeaRise
		"ac8f42cc-cb86-442f-9860-951a2cb970da",		-- MegaEarthUnits
		"288c0f4d-91a3-48ae-8a5d-1e67a227cc61",		-- MegaEarthSmoothTurns
		"4606bbe6-5750-44d2-95f8-7cd979809e89",		-- MegaEarthControls
		"5d3b9c52-8a6e-4b0f-9f52-6c1f7be0a137",		-- MegaEarthCivs
	},

	Options = {
		{ "Map", "{ccdef404-cd68-48a8-bfd2-8a677593149b}Maps/MegaEarthXL.Civ6Map" },
		{ "MapSize", "MAPSIZE_MEGAEARTH_XL" },
		-- With these checks on, players could not pick a civilization that an AI player has.
		-- MegaEarthLineup.lua swaps them instead, and lets no civilization be in the game twice.
		{ "NoDupeCivilizations", false },
		{ "NoDupeLeaders", false },
	},

	-- Every city-state of the roster (tools/civs/roster.py) is on the map. With as many as there are on the list, the
	-- game has none to leave out. This holds whatever the ticket's options say: older launchers ask for fewer.
	CityStates = 29,

	-- The civilizations of every game, in the order of the lobby. You and your friend start with
	-- the first two; "Swap" on another row in the lobby takes over that one (MegaEarthLineup.lua).
	-- An AI player that the host removes there stays out.
	Lineup = {
		"LEADER_ME_VICTORIA",	-- Britain
		"LEADER_ME_NAPOLEON",	-- France
		"LEADER_ME_PIZARRO",	-- Spain
		"LEADER_ME_FREDERICK",	-- Prussia
		"LEADER_ME_MARIA_THERESA",	-- Austria-Hungary
		"LEADER_ME_CATHERINE",	-- Russia
		"LEADER_ME_SELIM",	-- Ottomans
		"LEADER_ME_USMAN",	-- Sokoto
		"LEADER_ME_OSEI_BONSU",	-- Ashanti
		"LEADER_ME_MENELIK",	-- Ethiopia
		"LEADER_ME_SAID",	-- Zanzibar
		"LEADER_ME_MWATA_YAMVO",	-- Lunda
		"LEADER_ME_SHAKA",	-- Zulu
		"LEADER_ME_NASER_AL_DIN",	-- Persia
		"LEADER_ME_DOST_MOHAMMAD",	-- Durrani Empire
		"LEADER_ME_SHAH_ALAM",	-- Mughal Empire
		"LEADER_ME_SHIVAJI",	-- Marathas
		"LEADER_ME_SIRAJ",	-- Bengal
		"LEADER_ME_ABLAI",	-- Kazakhs
		"LEADER_ME_QIANLONG",	-- Qing China
		"LEADER_ME_MEIJI",	-- Japan
		"LEADER_ME_GIA_LONG",	-- Vietnam
		"LEADER_ME_DIPONEGORO",	-- Java
		"LEADER_ME_TAWHIAO",	-- Māori
		"LEADER_ME_KALYAAN",	-- Tlingit
		"LEADER_ME_SITTING_BULL",	-- Lakota
		"LEADER_ME_QUANAH",	-- Comanche
		"LEADER_ME_WASHINGTON",	-- United States
		"LEADER_ME_AGUSTIN",	-- Mexico
		"LEADER_ME_BOLIVAR",	-- Gran Colombia
		"LEADER_ME_SANTA_CRUZ",	-- Peru
		"LEADER_ME_PEDRO_II",	-- Brazil
		"LEADER_ME_CALFUCURA",	-- Mapuche
	},

	-- For leaders of the line-up that a host does not own. Everybody has all of these.
	Substitutes = {},
};
