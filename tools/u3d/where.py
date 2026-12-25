"""Where this PC keeps the programs and folders that the tools need. What is found wrongly or not at all can be set by hand with an environment variable:
  BLENDER  blender.exe               MPFB    the data folder of the MakeHuman add-on
  CIV6     the folder of the game    VCVARS  vcvars64.bat of Visual Studio's C++ tools
  python where.py            shows all of them         python where.py blender     only one, for scripts
Only Blender is needed to build units. The game is needed for its own models and animations, Visual Studio only after a change of real/craft.cpp, MPFB never (real/body.xz holds its data)."""
import functools, glob, os, re, shutil, sys

WANT = "5.2"                                                    # the tools were written with this version of Blender
APPS = [d for d in (os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")) if d]
GAME = "Sid Meier's Civilization VI"


def best(patterns, want=""):
    """the newest match; one with `want` in its path goes first"""
    F = [f for p in patterns for f in glob.glob(p)]
    return max(F, key=lambda f: (bool(want) and want in f, [int(n) for n in re.findall(r"\d+", f)]), default="")


@functools.lru_cache(None)
def steam():
    """all Steam libraries, found the way the launcher does it"""
    import winreg as r
    out = []
    for root, key, name in ((r.HKEY_CURRENT_USER, r"Software\Valve\Steam", "SteamPath"), (r.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Valve\Steam", "InstallPath")):
        try:
            with r.OpenKey(root, key) as k:
                out.append(os.path.normpath(r.QueryValueEx(k, name)[0]))
        except OSError:
            pass
    for d in list(out):
        f = os.path.join(d, "steamapps", "libraryfolders.vdf")
        if os.path.exists(f):
            out += [os.path.normpath(x.replace("\\\\", "\\")) for x in re.findall(r'"path"\s+"([^"]+)"', open(f, encoding="utf8", errors="replace").read())]
    return list(dict.fromkeys(out)) or [os.path.join(d, "Steam") for d in APPS[1:]]


def blender():
    return (os.environ.get("BLENDER") or best([os.path.join(d, "Blender Foundation", "Blender *", "blender.exe") for d in APPS], "Blender " + WANT)
            or best([os.path.join(d, "steamapps", "common", "Blender", "blender.exe") for d in steam()]) or shutil.which("blender") or "")


def mpfb():
    return os.environ.get("MPFB") or best([os.path.join(os.environ.get("APPDATA", ""), "Blender Foundation", "Blender", "*", "extensions", "*", "mpfb", "data")], os.sep + WANT + os.sep)


def game():
    """also gives the usual place when the game is not installed, so that an error names the folder"""
    P = [os.environ["CIV6"]] if os.environ.get("CIV6") else [os.path.join(d, "steamapps", "common", GAME) for d in steam()]
    return next((p for p in P if os.path.isdir(os.path.join(p, "Base"))), P[0])


def vcvars():
    return os.environ.get("VCVARS") or best([os.path.join(d, "Microsoft Visual Studio", "*", "*", "VC", "Auxiliary", "Build", "vcvars64.bat") for d in APPS])


if __name__ == "__main__":
    for f in (blender, mpfb, game, vcvars):
        if not sys.argv[1:]:
            print("%-8s %s" % (f.__name__, f() or "not found"))
        elif f.__name__ in sys.argv[1:]:
            print(f())
