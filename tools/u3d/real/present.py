"""Puts the page with the five finished men together: python present.py -> build/men-showcase/ (the page itself is tools/units/men.html).
Takes: look/fi_<name>_*.png (finals.sh), look/rt_<name>.png (rig tests), shots/men/<name>_<turn>.mp4 (film.py), look/before_*.png + look/now_*.png (before and after)"""
import json, os, shutil, sys
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "build", "men-showcase")
LOOK = os.path.join(ROOT, "build", "u3d", "look")
SHOTS = os.path.join(ROOT, "build", "u3d", "shots", "men")
UNITS = os.path.join(ROOT, "tools", "units")

MEN = [
    dict(key="usa", id="american", unit="UNITED_STATES_LI", name="The American", main="#1f3a5f", what="Union Infantry, United States. Replaces the line infantry",
         text="Dark blue frock coat with sky-blue piping, eagle buttons, brass shoulder scales, forage cap and the rifle-musket of 1861. The photograph shows the 4th United States Colored Infantry; belts, box and bayonet follow the uniform rules of the time."),
    dict(key="russia", id="russian", unit="RUSSIA_LI", name="The Russian", main="#1f4a35", what="Preobrazhensky Guard, Russia. Replaces the line infantry",
         text="Dark green tunic with a red front and bars of lace on the cuffs, tall cap with the star of the Guard, polished boots, rifle with a needle bayonet held upright in front of the sentry box."),
    dict(key="ottoman", id="ottoman", unit="OTTOMANS_LI", name="The Ottoman", main="#7a1b22", what="Nizam-ı Cedid, Ottomans. Replaces the line infantry",
         text="A soldier of the New Order that Selim III founded: tall red cap with a tail, red jacket, white belts with a brass plate, wide blue breeches, bare ankles in red slippers, flintlock with a curved bayonet and a curved sword."),
    dict(key="lakota", id="lakota", unit="LAKOTA_LI", name="The Lakota", main="#7a5a2a", what="Hunkpapa Rifleman, Lakota. Replaces the line infantry",
         text="Skin shirt with beaded strips and long fringes, kerchief round the brow, stripped quills, trade cloth leggings, beaded moccasins and a brass-framed Winchester. The clothes follow the photograph; the face is invented, not a likeness of the man in it."),
    dict(key="qing", id="qing", unit="QING_RA", name="The Qing guardsman", main="#2b5a4a", what="Solon Hunter, Qing. Replaces the ranger",
         text="Black hat with a red top and a peacock feather, figured silk robe, sand-colored riding chaps, belt with plaques, thick white soles, saber, bow, bow case and quiver, all after the court portrait."),
]
NEAR = [("face", "face"), ("hands", "hands"), ("waist", "waist from behind"), ("feet", "feet")]
TURNS = dict(usa=[("At ease", "turn"), ("Aiming", "turn-aim")], ottoman=[("At ease", "turn"), ("Aiming", "turn-aim")])
PAIRS = [
    dict(k="waist", title="The bump at the waist", text="Cause: the coats are cut with the arms held out, and when the arms came down the spare cloth rolled up above the belt. Now the coat is pulled down under the belt, as a soldier does it. A check measures it on every coat."),
    dict(k="rig", title="Twisted hands, popped shoulders", text="Cause: the skeleton of the game's soldiers has arms a sixth too long and shoulders too far out. The men now have joints where a real body has them, and hands that close round the weapon."),
    dict(k="feet", title="Twisted feet", text="Cause: the game's standing pose turns thigh, shin and foot against each other. The men now have a calm stance of their own, with knees over the toes and measured proportions from hip to sole."),
]
TESTS = [("Arms lifted", "arms"), ("A long step", "step"), ("Kneeling", "kneel"), ("Turned", "turn"), ("The bones", "bones")]
TEXT = [
    ("Measured, not guessed.", "Everything visible in the old picture is written down in centimeters first: height of belt and hem, width of straps, number of buttons, length of the weapon. Faces follow tables of real head measures."),
    ("Cloth falls.", "Every garment is cut a little wider than the body and dropped by a cloth simulator that I wrote for this. Then the man moves into his pose and the cloth goes with him. Only hems, sleeve ends and high boots are shaped directly."),
    ("Things are built like the real ones.", "A boot gets a last, a collar is sewn to the coat, a strap presses into the cloth below it, and a hand closes until the fingers touch the weapon."),
    ("Gray clay before color.", "Shape is judged in plain gray from every side, always also from behind and at waist, shoulders, hands and feet."),
    ("One recipe for each unit.", "The tools are shared. A new soldier is a new list of measures, garments and weapons, so horses, guns, ships and vehicles can follow the same way."),
    ("What was not made here.", "The bare body and head come from the free MakeHuman generator that was already installed in your Blender. I shaped both after body and face measures. Skin, eyes, hair, clothes, weapons and skeleton are made here."),
    ("What is still to come.", "These are master models with 1.3 to 2.4 million points each. Before a unit goes into the game it is reduced, its detail is baked into textures, and the game's animations are carried over."),
    ("What is still weak.", "Sharply bent elbows fold a little too hard, and most cloth is cleaner and smoother than a soldier's would be. I would work on these two first."),
]
LINKS = [
    ("Blender character skill (TimothyVang)", "https://github.com/TimothyVang/blender-character-skill"),
    ("Modeling after reference pictures (V1yn1)", "https://github.com/V1yn1/blender-reference-modeling"),
    ("Blender master skill (arteziss-cpu)", "https://github.com/arteziss-cpu/blender-master-skill"),
    ("Claude modeling skills (colinurbs)", "https://github.com/colinurbs/claude-modeling-skills"),
    ("Claude 3D character skill (droppedoutofcontext)", "https://github.com/droppedoutofcontext/claude-3d-character-skill"),
    ("Blender game skills (majidmanzarpour)", "https://github.com/majidmanzarpour/blender-game-skills"),
    ("Blender skill (RobLe3)", "https://github.com/RobLe3/cc-blender-skill"),
    ("Fitting faces to measures (VGCLUB)", "https://github.com/VGCLUB/facefit-mpfb"),
    ("Procedural heads (Sgodilla)", "https://github.com/Sgodilla/procedural-heads"),
    ("VIGA: a model that checks its own renders (paper)", "https://arxiv.org/abs/2601.11109"),
    ("SEIG (paper)", "https://arxiv.org/abs/2606.02580"),
    ("Own skeletons and animations in Civilization VI (CivFanatics)", "https://forums.civfanatics.com/threads/art-assets-in-civilization-6-a-modding-guide.612050/"),
]


def save(src, name, size=None, q=86, box=None):
    im = Image.open(src).convert("RGB")
    if box:
        im = im.crop(box)
    if size:
        im.thumbnail(size, Image.LANCZOS)
    p = os.path.join(OUT, "img", name)
    im.save(p, "JPEG", quality=q, optimize=True, progressive=True)
    return "img/" + name, im.size


def main():
    shutil.rmtree(OUT, ignore_errors=True)
    os.makedirs(os.path.join(OUT, "img"))
    os.makedirs(os.path.join(OUT, "mov"))
    picks = json.load(open(os.path.join(UNITS, "picks.json"), encoding="utf8"))
    credits = json.load(open(os.path.join(UNITS, "credits.json"), encoding="utf8"))
    missing = []

    def need(p):
        if not os.path.exists(p):
            missing.append(os.path.basename(p))
        return os.path.exists(p)
    men = []
    for m in MEN:
        k, m = m["key"], dict(m)
        c = credits[picks[m["unit"]]["title"]]
        by = c["by"].replace("Unknown authoror not provided", "Alex. Gardner, Washington (printed on the mount)").replace("Drawings by ", "").replace(", attribution", "")
        m.update(by=by, date=c["date"], lic=c["lic"], page=c["page"])
        big = os.path.join(UNITS, "ref", m.pop("unit") + ".jpg")
        m["ref"], (m["w"], m["h"]) = save(big, "ref_%s.jpg" % k, (1100, 1100), 88)
        f = os.path.join(SHOTS, k + "_turn", "000.jpg")          # the film's own first picture stands in until the film is there
        m["still"] = save(f, k + "_front.jpg", (800, 1200))[0] if need(f) else ""
        m["near"] = []
        for n, t in NEAR:
            f = os.path.join(LOOK, "fi_%s_%s.png" % (k, n))
            if need(f):
                m["near"].append([t, save(f, "%s_%s.jpg" % (k, n), (1000, 1000))[0]])
        m["films"] = []
        for t, n in TURNS.get(k, [("At ease", "turn")]):
            f = os.path.join(SHOTS, "%s_%s.mp4" % (k, n))
            if need(f):
                shutil.copy(f, os.path.join(OUT, "mov", os.path.basename(f)))
                m["films"].append([t, "mov/" + os.path.basename(f)])
        men.append(m)
    pairs = []
    for p in PAIRS:
        a, b = (os.path.join(LOOK, "%s_%s.png" % (n, p["k"])) for n in ("before", "now"))
        if need(a) and need(b):
            pairs.append(dict(a=save(a, "before_%s.jpg" % p["k"], (700, 900))[0], b=save(b, "now_%s.jpg" % p["k"], (700, 900))[0], title=p["title"], text=p["text"]))
    tests = []
    for t, n in TESTS:
        f = os.path.join(LOOK, "test_%s.png" % n)
        if need(f):
            tests.append([t, save(f, "test_%s.jpg" % n, (700, 1100))[0]])
    f = os.path.join(LOOK, "line.png")
    if need(f):
        save(f, "line.jpg", (2400, 1400), 88)
    for n in ("frame.webp", "frame-wide.webp"):
        shutil.copy(os.path.join(ROOT, "build", "unit-showcase", "art", n), os.path.join(OUT, "img", n))
    with open(os.path.join(OUT, "men.js"), "w", encoding="utf8") as o:
        for n, v in (("MEN", men), ("PAIRS", pairs), ("TESTS", tests), ("TEXT", TEXT), ("LINKS", LINKS)):
            o.write("const %s=[\n%s\n];\n" % (n, ",\n".join(json.dumps(x, ensure_ascii=False) for x in v)))
    shutil.copy(os.path.join(UNITS, "men.html"), os.path.join(OUT, "index.html"))
    F = [os.path.join(d, x) for d, _s, n in os.walk(OUT) for x in n]
    print(len(F), "files, %.1f MB" % (sum(map(os.path.getsize, F)) / 1e6), "| missing:", ", ".join(missing) or "nothing")


if __name__ == "__main__":
    main()
