"""Checks design sheets: python design_check.py BRITAIN [ZULU ...] or all"""
import glob, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "units"))
from read_units import facts
UNITS = facts()
DROPPED = set("MG SO HE DD CR FI BM".split())                   # Atomic units: older sheets still describe them, nobody builds them
MOVES = set("musket line rifle hunter sniper pistol spear spear_shield pike sword sword_shield two_hand axe club_shield knife bow crossbow throw staff rocket mgun gun_crew rider".split())
GROUND = set("grass dry sand mud red stone beach snow ice jungle deck sea river air".split())
MEN = dict(SC=1, MM=1, M1=1, LI=1, RA=1, M2=1, IN=1, M3=1, SO=1, PS=2, AT=2, MG=2, CV=1, CU=1, BO=1, FC=1, AR=1)
MACHINE = "CA FR PR IR BB SU DD CR BI FI BM HE TK BO FC AR".split()
BUILD = set("average lean wiry strong heavy old boy woman".split())


def check(civ):
    f, bad = os.path.join(HERE, "design", civ + ".json"), []
    say = lambda s: bad.append(s)
    try:
        d = json.load(open(f, encoding="utf8"))
    except Exception as e:
        return ["cannot read %s: %r" % (f, e)]
    for k in ("colours", "emblems", "faces", "ground", "patterns", "avoid"):
        if not d.get("style", {}).get(k):
            say("style.%s is missing" % k)
    for v in d.get("style", {}).get("ground", {}).values():
        if v not in GROUND:
            say("unknown ground " + v)
    want = [u["slot"] for u in UNITS.values() if u["civ"] == civ and u["kind"] != "already in the game"]
    for s in want:
        u = d.get("units", {}).get(s)
        if not u:
            say(s + " is missing")
            continue
        for k in ("name", "year", "line", "basis", "known", "sources"):
            if not u.get(k):
                say("%s.%s is missing" % (s, k))
        if u.get("basis") not in ("documented", "texts", "extrapolated", "what-if"):
            say("%s.basis '%s'" % (s, u.get("basis")))
        if len(u.get("line", "")) > 220:
            say("%s.line is too long (%d)" % (s, len(u["line"])))
        n = len(u.get("figures", []))
        if n < MEN.get(s, 0):
            say("%s needs %d figures, has %d" % (s, MEN[s], n))
        for i, m in enumerate(u.get("figures", [])):
            for k in ("role", "people", "age", "build", "skin", "head", "upper", "lower", "feet", "weapon", "moves", "condition"):
                if m.get(k) in (None, "", []) and not (k in ("upper", "lower", "weapon", "head") and k in m):
                    say("%s.figures[%d].%s is missing" % (s, i, k))
            if m.get("moves") not in MOVES:
                say("%s.figures[%d].moves '%s'" % (s, i, m.get("moves")))
            if m.get("build") not in BUILD:
                say("%s.figures[%d].build '%s'" % (s, i, m.get("build")))
            if s in ("CV", "CU") and i == 0 and not m.get("mount"):
                say(s + ": the rider needs a mount")
            if len(re.findall(r"#[0-9a-fA-F]{6}", json.dumps(m))) < 5:
                say("%s.figures[%d]: fewer than five colours with #hex" % (s, i))
        if s in MACHINE:
            m = u.get("machine") or {}
            for k in ("type", "size_m", "shape", "colours", "weapons", "condition"):
                if not m.get(k) and k in ("type", "size_m", "shape", "colours", "condition"):
                    say("%s.machine.%s is missing" % (s, k))
            if len(m.get("shape", [])) < 5:
                say(s + ".machine.shape needs at least five features")
            if len(re.findall(r"#[0-9a-fA-F]{6}", json.dumps(m))) < 3:
                say(s + ".machine: fewer than three colours with #hex")
    for s in d.get("units", {}):
        if s not in want and s not in DROPPED:
            say(s + " is not wanted (the game's own model is used)")
    return bad


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["all"]:
        a = [os.path.basename(f)[:-5] for f in sorted(glob.glob(os.path.join(HERE, "design", "*.json")))]
    for c in a:
        b = check(c)
        print(c, "ok" if not b else "\n   " + "\n   ".join(b))
