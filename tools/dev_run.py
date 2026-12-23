"""Development test runner: installs the mods, starts the game and follows its logs.

  python tools/dev_run.py scenario.json [--minutes 20] [--until TEXT] [--keep]

A scenario is the launcher ticket (see mods/MegaEarthLobby/UI/Test.lua) plus:
  "Test"          settings for test/MegaEarthTest (leave out to run without the test mod)
  "AppOptions", "GraphicsOptions", "UserOptions", "SoundOpts"
                  lines to change in the game's option files for this run
  "UserOptionsFile"
                  a file that takes the place of UserOptions.txt for this run (as on a PC where the
                  game never ran: a missing file can be given as an empty one)
  "Exe"           "dx11" or "dx12"
  "Args"          command line switches for the game
  "Patch"         false to leave the engine limits alone (only DirectX 11 is patched)
  "PatchRunning"  false to leave out the shorter AI turns and the districts on strategic resources

Installing the mods and patching the engine is done by the launcher, so build it first:
  dotnet build launcher -c Release -o build/launcher
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import civenv

sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # city names have letters a Windows console may not know
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
USER_DIR = os.path.join(os.environ["LOCALAPPDATA"], "Firaxis Games", "Sid Meier's Civilization VI")
EXES = {"dx11": "CivilizationVI.exe", "dx12": "CivilizationVI_DX12.exe"}
# MEGAEARTH_BUILD: another folder with a launcher and mods, to measure an older version the same way.
BUILD = os.environ.get("MEGAEARTH_BUILD")
LAUNCHER = os.path.join(BUILD or os.path.join(ROOT, "build", "launcher"), "MegaEarthCoop.exe")
MODS = os.path.join(BUILD or ROOT, "mods")


def documents_dir():
    import winreg
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                        r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders") as key:
        return os.path.expandvars(winreg.QueryValueEx(key, "Personal")[0])


MODS_DIR = os.path.join(documents_dir(), "My Games", "Sid Meier's Civilization VI", "Mods")


FRONT_END_POLL = """
include("MegaEarthCommandPoll");
ContextPtr:SetUpdate(function( deltaTime )
	OnUpdate(deltaTime);
	PollCommand(deltaTime, "FrontEnd");
end);
"""


def lua_value(value):
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, list):
        return "{ " + ", ".join(lua_value(v) for v in value) + " }"
    if isinstance(value, dict):
        return "{ " + ", ".join("%s = %s" % (k, lua_value(v)) for k, v in value.items()) + " }"
    raise TypeError(type(value))


def launcher(*args):
    result = subprocess.run([LAUNCHER, *args], capture_output=True, text=True)
    print(result.stdout.strip(), flush=True)
    return result.returncode == 0


def install(scenario, test):
    if not launcher("--install", MODS, MODS_DIR):
        raise SystemExit("The mods could not be installed")
    lobby = os.path.join(MODS_DIR, "MegaEarthLobby", "UI")
    test_dir = os.path.join(MODS_DIR, "MegaEarthTest")
    shutil.rmtree(test_dir, ignore_errors=True)
    if test is not None:
        shutil.copytree(os.path.join(ROOT, "test", "MegaEarthTest"), test_dir)
        if test.get("ExtraGameplaySql"):
            # Experiments: extra rows for the gameplay database, loaded with the test mod.
            with open(test["ExtraGameplaySql"], encoding="utf-8") as f, \
                    open(os.path.join(test_dir, "Data", "Gameplay.sql"), "a", encoding="utf-8") as out:
                out.write("\n-- Experiment\n" + f.read())
        with open(os.path.join(test_dir, "UI", "MegaEarthTestConfig.lua"), "w", encoding="utf-8") as f:
            f.write("MegaEarthTestConfig = %s;\n" % lua_value(test))
        # Only this installed copy of the lobby script listens for test commands.
        with open(os.path.join(lobby, "Test.lua"), "a", encoding="utf-8") as f:
            f.write(FRONT_END_POLL)
    now = int(time.time())
    with open(os.path.join(lobby, "MegaEarthTicket.lua"), "w", encoding="utf-8") as f:
        f.write("MegaEarthTicket = %s;\n" % lua_value({**scenario, "Id": "dev-%d" % now, "Created": now}))


def set_options(filename, changes):
    path = os.path.join(USER_DIR, filename)
    with open(path, encoding="utf-8-sig", newline="") as f:
        text = f.read()
    for key, value in changes.items():
        text, n = re.subn(r"(?m)^%s\b[^\r\n]*" % re.escape(key), "%s %s" % (key, value), text)
        if n == 0:
            print("option not found:", key)
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


# The tests change the player's real option files, so the originals are kept here until the run is over.
BACKUP_DIR = os.path.join(ROOT, ".settings-backup")
OPTION_FILES = ["AppOptions.txt", "GraphicsOptions.txt", "UserOptions.txt", "SoundOpts.txt", "InputSettings.json"]


def backup_options():
    if os.path.isdir(BACKUP_DIR):
        restore_options()  # an earlier run was interrupted
    partial = BACKUP_DIR + ".tmp"
    shutil.rmtree(partial, ignore_errors=True)
    os.makedirs(partial)
    for name in OPTION_FILES:
        if os.path.exists(os.path.join(USER_DIR, name)):
            shutil.copy2(os.path.join(USER_DIR, name), partial)
    os.rename(partial, BACKUP_DIR)


# Only the player may accept the game's legal notice. If they did so during a test run, keep it.
NOTICE = re.compile(r"(?m)^CopyrightAccept [^\r\n]*")


def restore_options():
    accepted = NOTICE.search(read_text("UserOptions.txt"))
    for name in os.listdir(BACKUP_DIR):
        shutil.copy2(os.path.join(BACKUP_DIR, name), os.path.join(USER_DIR, name))
    if accepted:
        text = read_text("UserOptions.txt")
        with open(os.path.join(USER_DIR, "UserOptions.txt"), "w", encoding="utf-8", newline="") as f:
            f.write(NOTICE.sub(lambda m: accepted.group(0), text))
    shutil.rmtree(BACKUP_DIR)
    print("Restored the original option files")


def read_text(name):
    with open(os.path.join(USER_DIR, name), encoding="utf-8-sig", newline="") as f:
        return f.read()


def save_logs(label):
    """Keeps a copy of the logs, because the next start of the game overwrites them."""
    target = os.path.join(ROOT, "build", "test-logs", label)
    shutil.copytree(os.path.join(USER_DIR, "Logs"), target, dirs_exist_ok=True)
    print("Logs saved in " + target)


# Messages that every start of the game produces, also without mods.
GAME_NOISE = re.compile(r"UNIQUE constraint failed: LocalizedText|LocalizedText - |_China\.xml|activation order of mods")


class Follower:
    """Prints new lines of a log that match a pattern."""

    def __init__(self, name, pattern):
        self.path = os.path.join(USER_DIR, "Logs", name)
        self.started = time.time()
        self.pattern = re.compile(pattern)
        self.position = 0
        self.name = name

    def poll(self):
        lines = []
        try:
            if os.path.getmtime(self.path) < self.started - 1:
                return []  # still the log of an earlier run
            size = os.path.getsize(self.path)
            if size < self.position:
                self.position = 0
            with open(self.path, encoding="utf-8", errors="replace") as f:
                f.seek(self.position)
                chunk = f.read()
                self.position = f.tell()
            lines = [l for l in chunk.splitlines() if self.pattern.search(l) and not GAME_NOISE.search(l)]
        except OSError:
            pass
        return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scenario")
    parser.add_argument("--minutes", type=float, default=15)
    parser.add_argument("--until", default=None)
    parser.add_argument("--keep", action="store_true", help="leave the game running at the end")
    args = parser.parse_args()
    with open(args.scenario, encoding="utf-8") as f:
        scenario = json.load(f)

    options = {name + ".txt": scenario.pop(name, {}) for name in ("AppOptions", "GraphicsOptions", "UserOptions", "SoundOpts")}
    test = scenario.pop("Test", None)
    exe = EXES[scenario.pop("Exe", "dx11")]
    extra_args = scenario.pop("Args", [])
    patch = scenario.pop("Patch", exe == EXES["dx11"])
    patch_running = scenario.pop("PatchRunning", patch)
    user_options_file = scenario.pop("UserOptionsFile", None)

    install(scenario, test)
    backup_options()
    if user_options_file:
        shutil.copyfile(user_options_file, os.path.join(USER_DIR, "UserOptions.txt"))
    for filename, changes in options.items():
        if changes:
            set_options(filename, changes)

    binary = os.path.join(civenv.game_dir(), "Base", "Binaries", "Win64Steam", exe)
    env = dict(os.environ, SteamAppId=civenv.APP_ID, SteamGameId=civenv.APP_ID)
    try:
        run_game(binary, extra_args, env, args, patch, patch_running)
    finally:
        save_logs(time.strftime("%m%d-%H%M%S") + "-" + os.path.splitext(os.path.basename(args.scenario))[0])
        if not args.keep:
            restore_options()
            launcher("--remove", MODS_DIR)  # the game would switch them on in the player's other games


def run_game(binary, extra_args, env, args, patch, patch_running):
    start = time.time()
    game = subprocess.Popen([binary] + extra_args, cwd=os.path.dirname(binary), env=env)
    print("Started %s, process id %d" % (os.path.basename(binary), game.pid), flush=True)
    if patch and not launcher("--patch", str(game.pid)):
        game.terminate()
        raise SystemExit("The engine patch failed")
    if patch_running:
        # Goes on as long as the game runs, like the window of the launcher does for players.
        subprocess.Popen([LAUNCHER, "--patch-running", str(game.pid)])

    followers = [
        Follower("Lua.log", r"MegaEarth|Runtime Error|Syntax Error|ERROR|stack traceback"),
        Follower("Database.log", r"ERROR|WARNING"),
        Follower("Modding.log", r"ERROR|Error|Failed|failed|Warning"),
    ]
    found = False
    printed = 0
    while time.time() - start < args.minutes * 60:
        time.sleep(2)
        for follower in followers:
            for line in follower.poll():
                printed += 1
                if printed < 1500:
                    print("%5.0fs %s: %s" % (time.time() - start, follower.name, line[:300]), flush=True)
                if args.until and args.until in line:
                    found = True
        code = game.poll()
        if code is not None:
            print("Game ended after %.0fs with code %d (0x%08X)" % (time.time() - start, code, code & 0xFFFFFFFF))
            return
        if found:
            print("Reached: " + args.until)
            break
    else:
        print("Time limit reached")
    if not args.keep:
        game.terminate()
        game.wait(30)
        print("Stopped the game")


if __name__ == "__main__":
    main()
