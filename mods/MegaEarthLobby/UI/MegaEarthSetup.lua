-- ===========================================================================
--	Mega Earth Co-op: what every game has in common
--	The host's own choices (game speed, number of AI players ...) come from the launcher.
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
		-- With these checks on, players could not pick a civilization that an AI player has.
		-- MegaEarthLineup.lua moves the AI player aside instead.
		{ "NoDupeCivilizations", false },
		{ "NoDupeLeaders", false },
	},

	-- AI players, most wanted first. The game uses as many as the host asked for. Leaders the host
	-- does not own and civilizations picked by a player are skipped, and the next one moves up.
	AI = {
		-- The first 25 cover the whole world.
		"LEADER_T_ROOSEVELT",			-- America
		"LEADER_VICTORIA",				-- England
		"LEADER_CATHERINE_DE_MEDICI",	-- France
		"LEADER_BARBAROSSA",			-- Germany
		"LEADER_PHILIP_II",				-- Spain
		"LEADER_TRAJAN",				-- Rome
		"LEADER_PERICLES",				-- Greece
		"LEADER_PETER_GREAT",			-- Russia
		"LEADER_CLEOPATRA",				-- Egypt
		"LEADER_SALADIN",				-- Arabia
		"LEADER_SULEIMAN",				-- Ottomans
		"LEADER_GANDHI",				-- India
		"LEADER_QIN",					-- China
		"LEADER_HOJO",					-- Japan
		"LEADER_GENGHIS_KHAN",			-- Mongolia
		"LEADER_SEONDEOK",				-- Korea
		"LEADER_MANSA_MUSA",			-- Mali
		"LEADER_MVEMBA",				-- Kongo
		"LEADER_SHAKA",					-- Zulu
		"LEADER_MONTEZUMA",				-- Aztecs
		"LEADER_PACHACUTI",				-- Inca
		"LEADER_PEDRO",					-- Brazil
		"LEADER_POUNDMAKER",			-- Cree
		"LEADER_JOHN_CURTIN",			-- Australia
		"LEADER_KUPE",					-- Maori
		-- Spare players, also used when the host wants more than 25.
		"LEADER_CYRUS",					-- Persia
		"LEADER_GITARJA",				-- Indonesia
		"LEADER_MENELIK",				-- Ethiopia
		"LEADER_HARDRADA",				-- Norway
		"LEADER_LAUTARO",				-- Mapuche
		"LEADER_TOMYRIS",				-- Scythia
		"LEADER_GILGAMESH",				-- Sumeria
		"LEADER_WILHELMINA",			-- Netherlands
		"LEADER_LAURIER",				-- Canada
		"LEADER_JAYAVARMAN",			-- Khmer
		"LEADER_KRISTINA",				-- Sweden
		"LEADER_DIDO",					-- Phoenicia
		"LEADER_TAMAR",					-- Georgia
		"LEADER_JADWIGA",				-- Poland
		"LEADER_JOAO_III",				-- Portugal
		"LEADER_MATTHIAS_CORVINUS",		-- Hungary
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
