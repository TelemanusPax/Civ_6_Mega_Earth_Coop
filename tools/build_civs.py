"""Writes mods/MegaEarthCivs: the plain civilizations and city-states of tools/civs/roster.py.

  python tools/build_civs.py

A civilization here has a name, a leader, cities, colors, icons, a painting and one of the game's own building
styles, unit clothings and music. It has no ability, unique unit, building, improvement or agenda. To give one
something of its own, add files to mods/MegaEarthCivs/Uniques (see the README there); this tool lists every
file it finds there in the mod and never writes into that folder.
The pictures come from tools/build_civ_art.py.
"""
import glob
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv
from civs import art, names, roster  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MOD = os.path.join(ROOT, "mods", "MegaEarthCivs")
MOD_ID = "5d3b9c52-8a6e-4b0f-9f52-6c1f7be0a137"
ART_ID = "b0a7f0b4-6d0c-4a83-9a43-2f6f7a1d9c55"
GATHERING_STORM = "4873eb62-8ccc-4574-b784-dda455e74e68"
MAP_ID = "ccdef404-cd68-48a8-bfd2-8a677593149b"
DOMAIN = "Players:Expansion2_Players"
# Building styles are read from these parts of the game only: every player has them.
STYLE_SOURCES = [("Base",), ("DLC", "Expansion1"), ("DLC", "Expansion2")]
# The building style of civilizations that are in other packs, as groups of the base game.
STYLE_OF = {
    "ETHIOPIA": (["RowHouse", "AncientBrick"], "African"),
    "INDONESIA": (["AncientWood", "Colonial", "Indonesian"], "SouthEastAsian"),
    "KHMER": (["AncientWood", "Colonial", "Indonesian"], "SouthEastAsian"),
    "VIETNAM": (["AncientWood", "ModernGlass", "SoutheastAsian"], "Asian"),
    "PERSIA": (["AncientBrick", "RowHouse", "Mughal", "ModernGlass"], "MiddleEastern"),
    "CREE": (["AncientWood"], "NativeAmerican"),
    "KAZAKH": (["Mughal", "AncientEarth", "RowHouse"], "Asian"),
    "GRAN_COLOMBIA": (["AncientBrick", "Colonial", "Brazil"], "SouthAmerican"),
}
# Music names the game's sound banks know; the packs of some civilizations are not on every computer.
MUSIC_OF = {"Ottoman": "Ottomans", "Persia": "Arabia", "Khmer": "China", "Indonesia": "Maori", "Vietnam": "China",
            "Ethiopia": "Mali", "GranColumbia": "Brazil"}

# The same for the leaders, whose theme plays on the diplomacy screen and in the playlist: a leader entry has names of its own.
LEADER_MUSIC = {"England": "ENGLAND", "France": "FRANCE", "Spain": "SPAIN", "Germany": "GERMANY", "Russia": "RUSSIA", "Kongo": "KONGO", "Arabia": "ARABIA",
                "India": "INDIA", "Scythia": "SCYTHIA", "China": "CHINA", "Japan": "JAPAN", "America": "AMERICA", "Brazil": "BRAZIL"}
# The player who finds a river, mountain range or sea first gives it a name from the list of their civilization; without a list
# the game takes any name of the world. So each gets the lists of the game's civilizations of the same region, and single names.
PLACES_OF = {
    "BRITAIN": "ENGLAND SCOTLAND +OCEAN_ATLANTIC_OCEAN", "FRANCE": "FRANCE GAUL +OCEAN_ATLANTIC_OCEAN", "SPAIN": "SPAIN PORTUGAL +OCEAN_ATLANTIC_OCEAN",
    "PRUSSIA": "GERMANY POLAND", "AUSTRIA_HUNGARY": "HUNGARY", "RUSSIA": "RUSSIA +OCEAN_ARCTIC_OCEAN", "OTTOMANS": "OTTOMAN BYZANTIUM",
    "SOKOTO": "MALI", "ASHANTI": "MALI +SEA_GULF_OF_GUINEA +OCEAN_ATLANTIC_OCEAN", "ETHIOPIA": "ETHIOPIA NUBIA +SEA_RED_SEA +SEA_GULF_OF_ADEN",
    "ZANZIBAR": "+SEA_MOZAMBIQUE_CHANNEL +OCEAN_INDIAN_OCEAN", "LUNDA": "KONGO", "ZULU": "ZULU +OCEAN_INDIAN_OCEAN", "PERSIA": "PERSIA +SEA_PERSIAN_GULF",
    "DURRANI": "PERSIA SCYTHIA +SEA_ARABIAN_SEA", "MUGHAL": "INDIA", "MARATHAS": "INDIA +SEA_ARABIAN_SEA +OCEAN_INDIAN_OCEAN", "BENGAL": "INDIA +OCEAN_INDIAN_OCEAN",
    "KAZAKHS": "SCYTHIA MONGOLIA", "QING": "CHINA MONGOLIA", "JAPAN": "JAPAN +OCEAN_PACIFIC_OCEAN", "VIETNAM": "VIETNAM KHMER",
    "JAVA": "INDONESIA +OCEAN_INDIAN_OCEAN",
    "MAORI": "MAORI AUSTRALIA +OCEAN_PACIFIC_OCEAN",
    "TLINGIT": "+SEA_GULF_OF_ALASKA +SEA_BERING_SEA +SEA_BEAUFORT_SEA +RIVER_YUKON +MOUNTAIN_COAST +MOUNTAIN_ALASKAN +VOLCANO_NOVARUPTA +OCEAN_PACIFIC_OCEAN",
    "LAKOTA": "CREE +RIVER_MISSOURI +MOUNTAIN_ROCKIES +VOLCANO_YELLOWSTONE", "COMANCHE": "+RIVER_ARKANSAS +RIVER_RIO_GRANDE +RIVER_COLORADO +MOUNTAIN_ROCKIES +SEA_GULF_OF_MEXICO",
    "UNITED_STATES": "+RIVER_POTOMAC +RIVER_DELAWARE +RIVER_OHIO +RIVER_MISSISSIPPI +RIVER_SUSQUEHANNA +RIVER_SAINT_LAWRENCE +MOUNTAIN_APPALACHIANS "
                     "+LAKE_LAKE_ERIE +LAKE_LAKE_HURON +LAKE_LAKE_MICHIGAN +LAKE_LAKE_ONTARIO +LAKE_LAKE_SUPERIOR +LAKE_LAKE_CHAMPLAIN +SEA_CHESAPEAKE_BAY +SEA_MASSACHUSETTS_BAY +SEA_BAY_OF_FUNDY +SEA_GULF_OF_SAINT_LAWRENCE +SEA_GULF_OF_MEXICO +OCEAN_ATLANTIC_OCEAN",
    "MEXICO": "AZTEC MAYA +SEA_GULF_OF_MEXICO +SEA_GULF_OF_CALIFORNIA +OCEAN_PACIFIC_OCEAN", "GRAN_COLOMBIA": "GRAN_COLOMBIA",
    "PERU": "INCA +OCEAN_PACIFIC_OCEAN", "BRAZIL": "BRAZIL +OCEAN_ATLANTIC_OCEAN", "MAPUCHE": "MAPUCHE +OCEAN_PACIFIC_OCEAN",
}


# City-states that look like another one of the game than the one whose bonus they have.
STATE_STYLE = {"HONOLULU": "RAPA_NUI"}

# City-states whose bonus reads differently with Gathering Storm.
BONUS_XP2 = {"ARMAGH", "HATTUSA"}


def q(value):
    return "NULL" if value is None else "'" + str(value).replace("'", "''") + "'"


def civ_type(c):
    return "CIVILIZATION_ME_" + c.key


def leader_type(c):
    return "LEADER_ME_" + c.leader_key


def city_tag(key, index):
    return "LOC_CITY_NAME_ME_%s_%d" % (key, index + 1)


def insert(table, columns, rows):
    return ["INSERT INTO %s (%s) VALUES" % (table, ", ".join(columns)),
            ",\n".join("\t(%s)" % ", ".join(v if isinstance(v, Raw) else str(v) if isinstance(v, int) else q(v) for v in row) for row in rows) + ";", ""]


class Raw(str):
    pass


def config_sql():
    out = ["-- Written by tools/build_civs.py: the civilizations and city-states in the game setup.", ""]
    out += insert("Players", ["Domain", "CivilizationType", "LeaderType", "LeaderName", "LeaderIcon", "CivilizationName",
                              "CivilizationIcon", "LeaderAbilityName", "LeaderAbilityDescription", "LeaderAbilityIcon",
                              "CivilizationAbilityName", "CivilizationAbilityDescription", "CivilizationAbilityIcon",
                              "Portrait", "PortraitBackground", "PlayerColor", "SortIndex"],
                  [(DOMAIN, civ_type(c), leader_type(c), "LOC_%s_NAME" % leader_type(c), "ICON_" + leader_type(c), "LOC_%s_NAME" % civ_type(c),
                    "ICON_" + civ_type(c), "LOC_%s_NAME" % leader_type(c), "LOC_ME_PLAIN_LEADER", "ICON_" + leader_type(c),
                    "LOC_%s_DESCRIPTION" % civ_type(c), "LOC_%s_ABOUT" % civ_type(c), "ICON_" + civ_type(c),
                    art.portrait_name(c), art.background_name(c), leader_type(c), 10 * i + 10) for i, c in enumerate(roster.CIVS)])
    out += insert("CityStates", ["Domain", "CivilizationType", "Name", "Icon", "CityStateCategory", "Bonus", "Bonus_XP2", "SortIndex"],
                  [("Expansion2CityStates", "CIVILIZATION_ME_" + k, "LOC_CIVILIZATION_ME_%s_NAME" % k, "ICON_CIVILIZATION_ME_" + k, kind,
                    "LOC_CIVILIZATION_%s_BONUS" % bonus, "LOC_CIVILIZATION_%s_BONUS_XP2" % bonus if bonus in BONUS_XP2 else None, 10 * i + 10)
                   for i, (k, _n, _c, kind, bonus) in enumerate(roster.CITY_STATES)])
    return "\n".join(out)


def gameplay_sql():
    out = ["-- Written by tools/build_civs.py: %d plain civilizations and %d city-states. Nothing here is a bonus." % (len(roster.CIVS), len(roster.CITY_STATES)), ""]
    civs, states = roster.CIVS, roster.CITY_STATES
    out += insert("Types", ["Type", "Kind"],
                  [(civ_type(c), "KIND_CIVILIZATION") for c in civs] + [(leader_type(c), "KIND_LEADER") for c in civs]
                  + [("CIVILIZATION_ME_" + s[0], "KIND_CIVILIZATION") for s in states]
                  + [("LEADER_MINOR_CIV_ME_" + s[0], "KIND_LEADER") for s in states])
    out += insert("TypeProperties", ["Type", "Name", "Value"],
                  [("CIVILIZATION_ME_" + s[0], "CityStateCategory", s[3]) for s in states])
    out += insert("Civilizations", ["CivilizationType", "Name", "Description", "Adjective", "StartingCivilizationLevelType", "RandomCityNameDepth", "Ethnicity"],
                  [(civ_type(c), "LOC_%s_NAME" % civ_type(c), "LOC_%s_DESCRIPTION" % civ_type(c), "LOC_%s_ADJECTIVE" % civ_type(c),
                    "CIVILIZATION_LEVEL_FULL_CIV", 1, "ETHNICITY_" + c.people) for c in civs]
                  + [("CIVILIZATION_ME_" + s[0], "LOC_CIVILIZATION_ME_%s_NAME" % s[0], "LOC_CIVILIZATION_ME_%s_DESCRIPTION" % s[0],
                      "LOC_CIVILIZATION_ME_%s_ADJECTIVE" % s[0], "CIVILIZATION_LEVEL_CITY_STATE", 1, None) for s in states])
    out += insert("Leaders", ["LeaderType", "Name", "Sex", "InheritFrom", "SceneLayers"],
                  [(leader_type(c), "LOC_%s_NAME" % leader_type(c), c.sex, "LEADER_DEFAULT", 1) for c in civs]
                  + [("LEADER_MINOR_CIV_ME_" + s[0], "LOC_CIVILIZATION_ME_%s_NAME" % s[0], "Male", "LEADER_MINOR_CIV_" + s[3], 0) for s in states])
    out += insert("CivilizationLeaders", ["CivilizationType", "LeaderType", "CapitalName"],
                  [(civ_type(c), leader_type(c), city_tag(c.key, 0)) for c in civs]
                  + [("CIVILIZATION_ME_" + s[0], "LEADER_MINOR_CIV_ME_" + s[0], city_tag(s[0], 0)) for s in states])
    out += insert("CityNames", ["CivilizationType", "CityName", "SortIndex"],
                  [(civ_type(c), city_tag(c.key, i), i) for c in civs for i in range(len(c.cities))]
                  + [("CIVILIZATION_ME_" + s[0], city_tag(s[0], 0), 0) for s in states])
    out += insert("CivilizationCitizenNames", ["CivilizationType", "CitizenName", "Female", "Modern"],
                  [(civ_type(c), "LOC_CITIZEN_ME_%s_%s_%d" % (c.key, sex, i + 1), int(sex == "FEMALE"), modern)
                   for c in civs for modern in (0, 1) for sex in ("MALE", "FEMALE")
                   for i in range(modern * 4, modern * 4 + 4)])
    out += insert("CivilizationInfo", ["CivilizationType", "Header", "Caption", "SortIndex"],
                  [(civ_type(c), "LOC_CIVINFO_CAPITAL", city_tag(c.key, 0), 40) for c in civs])
    out += insert("LoadingInfo", ["LeaderType", "ForegroundImage", "BackgroundImage", "LeaderText", "PlayDawnOfManAudio"],
                  [(leader_type(c), art.portrait_name(c), art.background_name(c), "LOC_%s_ABOUT" % civ_type(c), 0) for c in civs])
    out += insert("DiplomacyInfo", ["Type", "BackgroundImage"], [(leader_type(c), art.background_name(c)) for c in civs])
    out += ["-- The suzerain bonus of a city-state is the one of a city-state of the game."]
    out += insert("LeaderTraits", ["LeaderType", "TraitType"],
                  [("LEADER_MINOR_CIV_ME_" + s[0], "MINOR_CIV_%s_TRAIT" % s[4]) for s in states])
    return "\n".join(out + places())


def places():
    """Names for rivers, mountains and seas. Taken from the lists as the game has them, because some are in packs not everybody owns."""
    out = ["-- Real names for the rivers, mountains and seas that a civilization finds."]
    for kind in ("River", "Mountain", "Desert", "Lake", "Sea", "Volcano", "Ocean"):
        table = "Named%sCivilizations" % kind
        for c in roster.CIVS:
            words = PLACES_OF[c.key].split()
            like = ["CIVILIZATION_" + w for w in words if w[0] != "+"]
            if like:
                out.append("INSERT OR IGNORE INTO %s (Named%sType, CivilizationType) SELECT Named%sType, '%s' FROM %s WHERE CivilizationType IN (%s);"
                           % (table, kind, kind, civ_type(c), table, ", ".join(map(q, like))))
            for word in words:
                if word.startswith("+%s_" % kind.upper()):
                    out.append("INSERT OR IGNORE INTO %s (Named%sType, CivilizationType) SELECT Named%sType, '%s' FROM Named%s WHERE Named%sType = 'NAMED_%s';"
                               % (table, kind, kind, civ_type(c), {"Volcano": "Volcanoes"}.get(kind, kind + "s"), kind, word[1:]))
    return out + [""]


def text_sql():
    rows = [("LOC_ME_PLAIN_LEADER", "No special ability yet.")]
    for c in roster.CIVS:
        t = civ_type(c)
        rows += [("LOC_%s_NAME" % t, c.name), ("LOC_%s_DESCRIPTION" % t, c.full), ("LOC_%s_ADJECTIVE" % t, c.adjective),
                 ("LOC_%s_ABOUT" % t, c.about), ("LOC_%s_NAME" % leader_type(c), c.leader),
                 ("LOC_PEDIA_CIVILIZATIONS_PAGE_%s_CHAPTER_HISTORY_PARA_1" % t, c.about),
                 ("LOC_PEDIA_LEADERS_PAGE_%s_CHAPTER_HISTORY_PARA_1" % leader_type(c), c.about)]
        rows += [(city_tag(c.key, i), n) for i, n in enumerate(c.cities)]
        for sex, people in zip(("MALE", "FEMALE"), names.NAMES[c.key]):
            people = [n.strip() for n in people.split(",")]
            if len(people) != 8 or len(set(people)) != 8:
                raise SystemExit("%s needs 8 %s names, has %d" % (c.key, sex, len(set(people))))
            rows += [("LOC_CITIZEN_ME_%s_%s_%d" % (c.key, sex, i + 1), n) for i, n in enumerate(people)]
    for key, name, culture, _kind, _bonus in roster.CITY_STATES:
        rows += [("LOC_CIVILIZATION_ME_%s_NAME" % key, name), ("LOC_CIVILIZATION_ME_%s_DESCRIPTION" % key, "%s, city-state of %s" % (name, culture)),
                 ("LOC_CIVILIZATION_ME_%s_ADJECTIVE" % key, name), (city_tag(key, 0), name)]
    return "\n".join(["-- Written by tools/build_civs.py.", "INSERT OR REPLACE INTO LocalizedText (Language, Tag, Text) VALUES",
                      ",\n".join("\t('en_US', %s, %s)" % (q(a), q(b)) for a, b in rows) + ";", ""])


def colors_xml():
    # The name of the file matters: the game has a Colors.xml of its own and would load that one instead.
    out = ['<?xml version="1.0" encoding="utf-8"?>', "<!-- Written by tools/build_civs.py from tools/civs/art.py. -->", "<GameInfo>", "\t<Colors>"]
    players = []
    for c in roster.CIVS:
        pairs = art.jerseys(c)
        fields = []
        for i, (main, second) in enumerate(pairs):
            for part, value in (("PRIMARY", main), ("SECONDARY", second)):
                name = "COLOR_ME_%s_%d_%s" % (c.key, i, part)
                out.append('\t\t<Row Type="%s" Color="%d,%d,%d,255"/>' % (name, *value))
                fields.append("<%s%sColor>%s</%s%sColor>" % (("Alt%d" % i if i else ""), part.capitalize(), name, ("Alt%d" % i if i else ""), part.capitalize()))
        players.append("\t\t<Row><Type>%s</Type><Usage>Unique</Usage>%s</Row>" % (leader_type(c), "".join(fields)))
    kinds = {"SCIENTIFIC": "SCIENCE"}
    for s in roster.CITY_STATES:
        players.append("\t\t<Row><Type>CIVILIZATION_ME_%s</Type><Usage>Minor</Usage><PrimaryColor>COLOR_PLAYER_CITY_STATE_PRIMARY</PrimaryColor>"
                       "<SecondaryColor>COLOR_PLAYER_CITY_STATE_%s_SECONDARY</SecondaryColor></Row>" % (s[0], kinds.get(s[3], s[3])))
    return "\n".join(out + ["\t</Colors>", "\t<PlayerColors>"] + players + ["\t</PlayerColors>", "</GameInfo>", ""])


HEAD = """<?xml version="1.0" encoding="UTF-8" ?>
<AssetObjects..ArtDefSet>
	<m_Version><major>4</major><minor>0</minor><build>474</build><revision>292</revision></m_Version>
	<m_TemplateName text="%s"/>
	<m_RootCollections>
"""


def civilizations_artdef():
    out = [HEAD % "Civilizations", '<Element><m_CollectionName text="Civilization"/><m_ReplaceMergedCollectionElements>false</m_ReplaceMergedCollectionElements>']
    rows = [(civ_type(c), MUSIC_OF.get(c.music, c.music)) for c in roster.CIVS] + [("CIVILIZATION_ME_" + s[0], None) for s in roster.CITY_STATES]
    for name, music in rows:
        audio = "" if music is None else (
            '<Element><m_Fields><m_Values><Element class="AssetObjects..StringValue"><m_Value text="%s"/><m_ParamName text="XrefName"/></Element></m_Values></m_Fields>'
            '<m_ChildCollections/><m_Name text="ME_Civilizations_Audio"/><m_AppendMergedParameterCollections>false</m_AppendMergedParameterCollections></Element>' % music)
        out.append('<Element><m_Fields><m_Values/></m_Fields><m_ChildCollections><Element><m_CollectionName text="Audio"/>'
                   '<m_ReplaceMergedCollectionElements>false</m_ReplaceMergedCollectionElements>%s</Element></m_ChildCollections><m_Name text="%s"/>'
                   '<m_AppendMergedParameterCollections>false</m_AppendMergedParameterCollections></Element>' % (audio, name))
    out.append("</Element></m_RootCollections></AssetObjects..ArtDefSet>\n")
    return "\n".join(out)


def leaders_artdef():
    """The theme of each leader. No 3D figure: UI/DiplomacyActionView_MegaEarth.lua shows the painting instead."""
    out = [HEAD % "Leaders", '<Element><m_CollectionName text="Leaders"/><m_ReplaceMergedCollectionElements>false</m_ReplaceMergedCollectionElements>']
    for c in roster.CIVS:
        music = MUSIC_OF.get(c.music, c.music)
        out.append('<Element><m_Fields><m_Values><Element class="AssetObjects..StringValue"><m_Value text="%s"/><m_ParamName text="Audio"/></Element></m_Values></m_Fields>'
                   '<m_ChildCollections/><m_Name text="%s"/><m_AppendMergedParameterCollections>false</m_AppendMergedParameterCollections></Element>'
                   % (LEADER_MUSIC.get(music, music), leader_type(c)))
    out.append("</Element></m_RootCollections></AssetObjects..ArtDefSet>\n")
    return "\n".join(out)


def styles():
    """civilization of the game -> (building groups, unit clothing groups), from the game's own files"""
    found = {}
    for parts in STYLE_SOURCES:
        path = os.path.join(civenv.game_dir(), *parts, "ArtDefs", "Cultures.artdef")
        with open(path, encoding="utf-8") as f:
            text = f.read()
        for root in text.split('<m_CollectionName text="')[1:]:
            kind = root[:root.index('"')]
            for element in root.split("<m_AppendMergedParameterCollections>")[:-1]:
                group = re.findall(r'<m_Name text="([^"]+)"/>', element)
                for civ in re.findall(r'm_ElementName text="CIVILIZATION_(\w+)"', element):
                    found.setdefault(civ, {"Culture": [], "UnitCulture": []})[kind].append(group[-1])
    for civ, (buildings, units) in STYLE_OF.items():
        found[civ] = {"Culture": buildings, "UnitCulture": [units]}
    return found


def cultures_artdef():
    style = styles()
    groups = {"Culture": {}, "UnitCulture": {}}
    rows = [(civ_type(c), c.buildings) for c in roster.CIVS] + [("CIVILIZATION_ME_" + s[0], STATE_STYLE.get(s[0], s[4])) for s in roster.CITY_STATES]
    # an official city-state's style where its place does not fit the new one's
    fix = {"STOCKHOLM": "SWEDEN", "ROMA": "ROME", "MARRAKESH": "ARABIA", "OMDURMAN": "ARABIA", "BISSANDUGU": "MALI", "MASQAT": "ARABIA",
           "KATHMANDU": "KANDY", "SRIRANGAPATNA": "INDIA", "AVA": "KANDY", "KUTARAJA": "JAKARTA", "MAYNILA": "JAKARTA", "SYDNEY": "ENGLAND",
           "BYTOWN": "CANADA", "NEW_ECHOTA": "AMERICA", "CAP_HAITIEN": "BRAZIL", "ASUNCION": "BRAZIL", "MENGO": "KONGO", "PRETORIA": "NETHERLANDS",
           "LHASA": "MONGOLIA", "CAIRO": "ARABIA", "LISBOA": "SPAIN", "GHARDAIA": "ARABIA", "GEORGETOWN": "BRAZIL", "HANSEONG": "KOREA",
           "LAHORE": "INDIA", "ANTANANARIVO": "JAKARTA", "DIRIYAH": "ARABIA", "REYKJAVIK": "NORWAY"}
    for name, like in rows:
        like = fix.get(name[16:], like)
        if not style.get(like, {}).get("Culture") or not style[like]["UnitCulture"]:
            raise SystemExit("no building style for %s (%s)" % (name, like))
        for kind in groups:
            for group in dict.fromkeys(style[like][kind]):
                groups[kind].setdefault(group, []).append(name)
    out = [HEAD % "Cultures"]
    for kind, members in groups.items():
        out.append('<Element><m_CollectionName text="%s"/><m_ReplaceMergedCollectionElements>false</m_ReplaceMergedCollectionElements>' % kind)
        for group, civs in sorted(members.items()):
            refs = "".join('<Element class="AssetObjects..ArtDefReferenceValue"><m_ElementName text="%s"/><m_RootCollectionName text="Civilization"/>'
                           '<m_ArtDefPath text="Civilizations.artdef"/><m_CollectionIsLocked>true</m_CollectionIsLocked><m_TemplateName text="Civilizations"/>'
                           '<m_ParamName text="Civilizations%03d"/></Element>' % (n, i + 1) for i, n in enumerate(civs))
            out.append('<Element><m_Fields><m_Values><Element class="AssetObjects..CollectionValue"><m_eObjectType>INVALID</m_eObjectType>'
                       '<m_eValueType>ARTDEF_REF</m_eValueType><m_Values>%s</m_Values><m_ParamName text="Civilizations"/></Element></m_Values></m_Fields>'
                       '<m_ChildCollections/><m_Name text="%s"/><m_AppendMergedParameterCollections>true</m_AppendMergedParameterCollections></Element>' % (refs, group))
        out.append("</Element>")
    out.append("</m_RootCollections></AssetObjects..ArtDefSet>\n")
    return "\n".join(out)


def dep():
    both = ["Civilizations", "Cultures"]
    consumers = [("Audio", both + ["Leaders"]), ("Leaders", ["Leaders"]), ("Civilizations", ["Civilizations"]), ("Cultures", both), ("Units", ["Cultures"])] + [
        (name, both) for name in ("Improvements", "Landmarks", "WorldView_Translate", "Features", "StrategicView_Translate", "Farms",
                                  "ScriptedArtSelector", "UnitSimulation", "StrategicView_Sprite", "Terrain")]
    body = "".join('\t\t<Element>\n\t\t\t<ConsumerName text="%s"/>\n\t\t\t<ArtDefDependencyPaths>%s</ArtDefDependencyPaths>\n\t\t\t<LibraryDependencies/>\n'
                   '\t\t\t<LoadsLibraries>false</LoadsLibraries>\n\t\t</Element>\n' % (c, "".join('<Element text="%s.artdef"/>' % f for f in files)) for c, files in consumers)
    return ('<?xml version="1.0" encoding="UTF-8" ?>\n<AssetObjects..GameDependencyData>\n\t<ID>\n\t\t<name text="MegaEarthCivs"/>\n\t\t<id text="%s"/>\n\t</ID>\n'
            "\t<RequiredGameArtIDs/>\n\t<SystemDependencies>\n%s\t</SystemDependencies>\n</AssetObjects..GameDependencyData>\n" % (ART_ID, body))


def modinfo():
    images = sorted("Images/" + os.path.basename(f) for f in glob.glob(os.path.join(MOD, "Images", "*.dds")))
    icons = [f for f in images if "Icons" in f]
    uniques = {kind: sorted(os.path.relpath(f, MOD).replace("\\", "/") for f in glob.glob(os.path.join(MOD, "Uniques", kind, "*")) if f.endswith((".sql", ".xml")))
               for kind in ("Data", "Text")}
    def files(paths):
        return "\n".join("      <File>%s</File>" % p for p in paths)
    extra = ""
    if uniques["Data"]:
        extra += '    <UpdateDatabase id="MegaEarthCivs_Uniques">\n      <Properties><LoadOrder>100</LoadOrder></Properties>\n%s\n    </UpdateDatabase>\n' % files(uniques["Data"])
    if uniques["Text"]:
        extra += '    <UpdateText id="MegaEarthCivs_UniqueText">\n%s\n    </UpdateText>\n' % files(uniques["Text"])
    everything = ["ArtDefs/Civilizations.artdef", "ArtDefs/Cultures.artdef", "ArtDefs/Leaders.artdef", "Colors/MegaEarthCivColors.xml", "Config/Config.sql", "Data/Civilizations.sql", "Icons/Icons.xml",
                  "MegaEarthCivs.dep", "Text/Text.sql", "UI/DiplomacyActionView_MegaEarth.lua", "UI/LeaderPainting.lua", "UI/LeaderPainting.xml", "UI/MegaEarthPaintings.lua"] + images + uniques["Data"] + uniques["Text"]
    return """<?xml version="1.0" encoding="utf-8"?>
<Mod id="%s" version="1">
  <Properties>
    <Name>Mega Earth Co-op: Civilizations</Name>
    <Teaser>%d civilizations and %d city-states of the years 1750 to 1890</Teaser>
    <Description>Plain civilizations of the age of steam and sail, with public domain paintings of their leaders. None of them has an ability or a unit of its own yet.</Description>
    <Authors>Mega Earth Co-op</Authors>
    <CompatibleVersions>2.0</CompatibleVersions>
    <AffectsSavedGames>1</AffectsSavedGames>
  </Properties>
  <Dependencies>
    <Mod id="%s" title="Expansion: Gathering Storm" />
  </Dependencies>
  <References>
    <Mod id="%s" title="Mega Earth Co-op: Map" />
  </References>
  <FrontEndActions>
    <UpdateDatabase id="MegaEarthCivs_Config">
      <File>Config/Config.sql</File>
    </UpdateDatabase>
    <UpdateText id="MegaEarthCivs_FrontEndText">
      <File>Text/Text.sql</File>
    </UpdateText>
    <UpdateColors id="MegaEarthCivs_FrontEndColors">
      <File>Colors/MegaEarthCivColors.xml</File>
    </UpdateColors>
    <ImportFiles id="MegaEarthCivs_FrontEndImages">
%s
    </ImportFiles>
    <UpdateIcons id="MegaEarthCivs_FrontEndIcons">
      <File>Icons/Icons.xml</File>
    </UpdateIcons>
  </FrontEndActions>
  <InGameActions>
    <UpdateArt id="MegaEarthCivs_Art">
      <File>MegaEarthCivs.dep</File>
    </UpdateArt>
    <UpdateDatabase id="MegaEarthCivs_Gameplay">
      <File>Data/Civilizations.sql</File>
    </UpdateDatabase>
    <UpdateText id="MegaEarthCivs_InGameText">
      <File>Text/Text.sql</File>
    </UpdateText>
    <UpdateColors id="MegaEarthCivs_Colors">
      <File>Colors/MegaEarthCivColors.xml</File>
    </UpdateColors>
    <ImportFiles id="MegaEarthCivs_Images">
%s
    </ImportFiles>
    <UpdateIcons id="MegaEarthCivs_Icons">
      <File>Icons/Icons.xml</File>
    </UpdateIcons>
    <ImportFiles id="MegaEarthCivs_DiplomacyScripts">
      <File>UI/DiplomacyActionView_MegaEarth.lua</File>
      <File>UI/MegaEarthPaintings.lua</File>
    </ImportFiles>
    <ReplaceUIScript id="MegaEarthCivs_Diplomacy">
      <Properties>
        <LoadOrder>1000</LoadOrder>
        <LuaContext>DiplomacyActionView</LuaContext>
        <LuaReplace>UI/DiplomacyActionView_MegaEarth.lua</LuaReplace>
      </Properties>
    </ReplaceUIScript>
    <AddUserInterfaces id="MegaEarthCivs_Painting">
      <Properties><Context>InGame</Context></Properties>
      <File>UI/LeaderPainting.xml</File>
    </AddUserInterfaces>
%s  </InGameActions>
  <Files>
%s
  </Files>
</Mod>
""" % (MOD_ID, len(roster.CIVS), len(roster.CITY_STATES), GATHERING_STORM, MAP_ID, files(f for f in images if "Painting_" not in f and "Frame_" not in f), files(images), extra, "\n".join("    <File>%s</File>" % p for p in everything))


def main():
    outputs = {"Config/Config.sql": config_sql(), "Data/Civilizations.sql": gameplay_sql(), "Text/Text.sql": text_sql(), "Colors/MegaEarthCivColors.xml": colors_xml(),
               "ArtDefs/Civilizations.artdef": civilizations_artdef(), "ArtDefs/Cultures.artdef": cultures_artdef(), "ArtDefs/Leaders.artdef": leaders_artdef(), "MegaEarthCivs.dep": dep(),
               "Icons/Icons.xml": art.icons_xml(), "UI/MegaEarthPaintings.lua": art.paintings_lua(), "MegaEarthCivs.modinfo": modinfo()}
    for name, text in outputs.items():
        path = os.path.join(MOD, *name.split("/"))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
    print("wrote", len(outputs), "files for", len(roster.CIVS), "civilizations and", len(roster.CITY_STATES), "city-states")


if __name__ == "__main__":
    main()
