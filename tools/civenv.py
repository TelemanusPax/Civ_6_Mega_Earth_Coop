"""Locate the game, the Workshop folder and the user-data folder on this PC."""
import os
import re
import sqlite3
import urllib.parse

APP_ID = "289070"
GAME_DIR_NAME = "Sid Meier's Civilization VI"
LARGEST_EARTH_WORKSHOP_ID = "1319390557"


def _steam_root():
    try:
        import winreg
        for hive, key, value in (
            (winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath"),
        ):
            try:
                with winreg.OpenKey(hive, key) as k:
                    path = winreg.QueryValueEx(k, value)[0]
                    if os.path.isdir(path):
                        return os.path.normpath(path)
            except OSError:
                continue
    except ImportError:
        pass
    raise RuntimeError("Steam installation not found")


def steam_libraries():
    root = _steam_root()
    libs = [root]
    vdf = os.path.join(root, "steamapps", "libraryfolders.vdf")
    if os.path.exists(vdf):
        with open(vdf, encoding="utf-8") as f:
            for path in re.findall(r'"path"\s+"([^"]+)"', f.read()):
                path = os.path.normpath(path.replace("\\\\", "\\"))
                if path.lower() not in (p.lower() for p in libs):
                    libs.append(path)
    return libs


def game_dir():
    for lib in steam_libraries():
        path = os.path.join(lib, "steamapps", "common", GAME_DIR_NAME)
        if os.path.isdir(path):
            return path
    raise RuntimeError("Civilization VI is not installed in any Steam library")


def workshop_item(item_id):
    for lib in steam_libraries():
        path = os.path.join(lib, "steamapps", "workshop", "content", APP_ID, item_id)
        if os.path.isdir(path):
            return path
    raise RuntimeError("Workshop item %s is not downloaded" % item_id)


def open_sqlite_readonly(path):
    uri = "file:" + urllib.parse.quote(path.replace("\\", "/")) + "?mode=ro"
    return sqlite3.connect(uri, uri=True)
