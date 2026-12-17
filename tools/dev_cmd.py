"""Runs Lua code inside a game started by tools/dev_run.py with the test mod, and prints the output.

  python tools/dev_cmd.py InGame "return Game.GetCurrentGameTurn()"
  python tools/dev_cmd.py Gameplay "Players[0]:GetTreasury():ChangeGoldBalance(100)"   (only while a human has the turn)
  python tools/dev_cmd.py FrontEnd -f some_file.lua
"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import dev_run


def run(context, code, seconds=20):
    ident = str(int(time.time() * 1000) % 10 ** 9)
    log = os.path.join(dev_run.USER_DIR, "Logs", "Lua.log")
    start = os.path.getsize(log)
    path = os.path.join(dev_run.MODS_DIR, "MegaEarthTest", "UI", "MegaEarthCommand.lua")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write('MegaEarthCommand = { Id = "%s", Context = "%s", Code = [==[%s]==] };\n' % (ident, context, code))
    deadline = time.time() + seconds
    text = ""
    while time.time() < deadline:
        time.sleep(0.3)
        with open(log, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            text = f.read()
        if "[CMD %s] end" % ident in text:
            break
    else:
        return "No answer within %d seconds\n%s" % (seconds, text[-2000:])
    return text[text.index("[CMD %s] begin" % ident):]


if __name__ == "__main__":
    source = sys.argv[2]
    if source == "-f":
        with open(sys.argv[3], encoding="utf-8") as f:
            source = f.read()
    print(run(sys.argv[1], source))
