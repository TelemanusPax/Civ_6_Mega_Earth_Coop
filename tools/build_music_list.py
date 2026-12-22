"""Finds how long each civilization's leader theme lasts in each of its four era versions, for the music
playlist (mods/MegaEarthControls/UI/MusicPlaylist.lua), and writes mods/MegaEarthControls/UI/MusicLengths.lua.

  python tools/build_music_list.py

The game plays a civilization's theme with the sound switches LEADER_SCREEN_CIVILIZATION (the civilization)
and Game_Location (Ancient_Era, Medieval_Era, Industrial_Era or Modern_Era, the last one being the Atomic
version). Switch values are Wwise ids: the 32-bit FNV-1 hash of the lower-case name. The playlist reads the
civilization ids from the game (UI.GetCivilizationSoundSwitchValueByLeader), so this table only adds the
lengths, keyed by the same id. The lengths come from the headers of the game's .wem files, found through the
lists of the music sound banks (*Music_Bank.txt). Themes whose file can't be told apart get no length; the
playlist then uses a default.
"""
import collections
import glob
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "mods", "MegaEarthControls", "UI", "MusicLengths.lua")
ERAS = {"Ancient": "Ancient", "Medieval": "Medieval", "Industrial": "Industrial", "Modern": "Modern", "Atomic": "Modern"}


def wwise_id(name):
    value = 2166136261
    for byte in name.lower().encode():
        value = (value * 16777619) & 0xFFFFFFFF
        value ^= byte
    return value - 2 ** 32 if value >= 2 ** 31 else value  # as the game's Lua gives it


def length(path):
    with open(path, "rb") as f:
        head = f.read(256)
    pos = 12
    while pos < len(head) - 8:
        chunk, size = head[pos:pos + 4], struct.unpack("<I", head[pos + 4:pos + 8])[0]
        if chunk == b"fmt ":
            rate = struct.unpack("<I", head[pos + 12:pos + 16])[0]
            samples = struct.unpack("<I", head[pos + 8 + 0x18:pos + 8 + 0x1C])[0]  # Wwise Vorbis header
            seconds = samples / rate if rate else 0
            return seconds if 20 < seconds < 900 else None
        pos += 8 + size + (size & 1)
    return None


def main():
    game = civenv.game_dir()
    wems = {}
    for path in glob.glob(os.path.join(game, "**", "Platforms", "Windows", "[Aa]udio", "*.wem"), recursive=True):
        wems.setdefault(os.path.basename(path)[:-4], path)
    found = collections.defaultdict(dict)  # civilization name -> era -> (priority, seconds)
    for bank in glob.glob(os.path.join(game, "**", "Platforms", "Windows", "[Aa]udio", "*Music_Bank.txt"), recursive=True):
        with open(bank, "rb") as f:
            text = f.read().decode("utf-16")
        for line in text.splitlines():
            cells = line.split("\t")
            paths = [c for c in cells if c.startswith("\\Interactive Music Hierarchy")]
            if len(cells) < 3 or not paths or cells[1] not in wems:
                continue
            parts = paths[0].split("\\")
            name = cells[2]
            for i, part in enumerate(parts):
                m = re.match(r"(\w+?)_Leader_Music_(\w+)$", part)
                if m:  # a leader theme folder: the best source
                    civ, era, priority = m.group(1), m.group(2), 3
                    break
            else:
                if "Game_Music_Playlist" not in parts:
                    continue
                civ = parts[parts.index("Game_Music_Playlist") + 1]
                era = next((e for e in ERAS if e.lower() in name.lower()), None)
                if not era or "theme" not in name.lower().replace("_", ""):
                    continue
                priority = 1
            era = ERAS.get(era)
            seconds = length(wems[cells[1]])
            if not era or not seconds:
                continue
            old = found[civ].get(era)
            if not old or priority > old[0] or (priority == old[0] and seconds > old[1]):
                found[civ][era] = (priority, seconds)
    lines = ["-- Made by tools/build_music_list.py: seconds of each leader theme, by civilization sound id and era.",
             "MegaEarthMusicLengths = {"]
    for civ in sorted(found):
        eras = ", ".join("%s = %d" % (era, round(found[civ][era][1])) for era in ("Ancient", "Medieval", "Industrial", "Modern") if era in found[civ])
        lines.append("\t[%d] = { %s }, -- %s" % (wwise_id(civ), eras, civ))
    lines.append("};")
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print("%d civilizations, %d lengths" % (len(found), sum(len(v) for v in found.values())))


if __name__ == "__main__":
    main()
