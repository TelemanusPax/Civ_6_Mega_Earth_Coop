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
	},

	Options = {
		{ "Map", "{ccdef404-cd68-48a8-bfd2-8a677593149b}Maps/MegaEarth.Civ6Map" },
		{ "MapSize", "MAPSIZE_MEGAEARTH" },
		-- With these checks on, the line-up could not have two French leaders, and players could
		-- not pick a civilization that an AI player has. MegaEarthLineup.lua swaps them instead.
		{ "NoDupeCivilizations", false },
		{ "NoDupeLeaders", false },
	},

	-- The civilizations of every game, in the order of the lobby. You and your friend start with
	-- the first two; "Swap" on another row in the lobby takes over that one (MegaEarthLineup.lua).
	Lineup = {
		"LEADER_T_ROOSEVELT",			-- America
		"LEADER_SALADIN",				-- Arabia
		"LEADER_JOHN_CURTIN",			-- Australia
		"LEADER_MONTEZUMA",				-- Aztecs
		"LEADER_PEDRO",					-- Brazil
		"LEADER_QIN",					-- China
		"LEADER_POUNDMAKER",			-- Cree
		"LEADER_CLEOPATRA",				-- Egypt
		"LEADER_ELEANOR_ENGLAND",		-- England
		"LEADER_CATHERINE_DE_MEDICI",	-- France
		"LEADER_ELEANOR_FRANCE",		-- France
		"LEADER_BARBAROSSA",			-- Germany
		"LEADER_MATTHIAS_CORVINUS",		-- Hungary
		"LEADER_PACHACUTI",				-- Inca
		"LEADER_CHANDRAGUPTA",			-- India
		"LEADER_HOJO",					-- Japan
		"LEADER_MVEMBA",				-- Kongo
		"LEADER_SEONDEOK",				-- Korea
		"LEADER_MANSA_MUSA",			-- Mali
		"LEADER_KUPE",					-- Maori
		"LEADER_LAUTARO",				-- Mapuche
		"LEADER_GENGHIS_KHAN",			-- Mongolia
		"LEADER_HARDRADA",				-- Norway
		"LEADER_SULEIMAN",				-- Ottomans
		"LEADER_DIDO",					-- Phoenicia
		"LEADER_TRAJAN",				-- Rome
		"LEADER_PETER_GREAT",			-- Russia
		"LEADER_TOMYRIS",				-- Scythia
		"LEADER_PHILIP_II",				-- Spain
		"LEADER_GILGAMESH",				-- Sumeria
		"LEADER_SHAKA",					-- Zulu
	},

	-- Only for a host who does not own a leader of the line-up: another leader of the same
	-- civilization takes its place, or else the first of these with a civilization of its own.
	Substitutes = {
		"LEADER_PERICLES",				-- Greece
		"LEADER_CYRUS",					-- Persia
		"LEADER_GITARJA",				-- Indonesia
		"LEADER_MENELIK",				-- Ethiopia
		"LEADER_WILHELMINA",			-- Netherlands
		"LEADER_LAURIER",				-- Canada
		"LEADER_JAYAVARMAN",			-- Khmer
		"LEADER_KRISTINA",				-- Sweden
		"LEADER_TAMAR",					-- Georgia
		"LEADER_JADWIGA",				-- Poland
		"LEADER_JOAO_III",				-- Portugal
		"LEADER_SIMON_BOLIVAR",			-- Gran Colombia
		"LEADER_LADY_SIX_SKY",			-- Maya
		"LEADER_LADY_TRIEU",			-- Vietnam
		"LEADER_AMANITORE",				-- Nubia
		"LEADER_HAMMURABI",				-- Babylon
		"LEADER_ROBERT_THE_BRUCE",		-- Scotland
		"LEADER_BASIL",					-- Byzantium
		"LEADER_ALEXANDER",				-- Macedon
		"LEADER_AMBIORIX",				-- Gaul
	},
};
