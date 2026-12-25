"""Index of every unit model in the game: rig, meshes, attachment points, states and animations -> build/u3d/game/index.json"""
import collections, glob, json, os
from civ6_blp import GAME, Package
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "u3d", "game")


def packages():
    out = [GAME + r"\Base\Platforms\Windows\BLPs\units\units.blp"]
    for d in sorted(glob.glob(GAME + r"\DLC\*\Platforms\Windows\BLPs\units\*.blp")):
        out.append(d)
    return out


def nodes(root):
    """walk the state graph: first child / next sibling"""
    out, todo = [], []
    for f in ("FirstChild",):
        n = root[f]
        if n is not None:
            todo.append((n, None))
    seen = set()
    while todo:
        n, par = todo.pop()
        if n is None or n.a in seen:
            continue
        seen.add(n.a)
        out.append((n, par))
        names = n.names()
        if "NextSibling" in names:
            todo.append((n["NextSibling"], par))
        if "FirstChild" in names:
            todo.append((n["FirstChild"], n))
    return out


if __name__ == "__main__":
    idx = {}
    os.makedirs(OUT, exist_ok=True)
    for path in packages():
        short = path.split("\\")[-6] if "\\DLC\\" in path else "Base"
        try:
            p = Package(path)
        except Exception as e:
            print("FAILED", path, repr(e))
            continue
        r = p.root()
        anims = [a["m_Name"].replace("ANIMATION_", "", 1) for a in r["m_Animations"]]
        tex = [t["m_Name"] for t in r["m_Textures"]]
        for x in r["m_Entries"]:
            q = x["pEntry"]
            rec = dict(package=short, path=path, models=[], anims=[], prims=[], mats=[])
            data = q["m_kExtensibleCollection"]["m_Data"]
            base = next((u for u in data if u.ty.endswith("BaseModelData_Entry")), None)
            if base is None:
                print("no base", q["m_Name"], [u.ty for u in data])
                continue
            bd, md = base["m_BehaviorDesc"], base["m_ModelDesc"]
            for g in bd["m_GrannyModels"]:
                sk = g["m_ModelSkeleton"]
                rec["models"].append([g["m_ModelName"], sk["m_SkeletonName"], len(sk["m_Bones"])])
            rec["anims"] = [anims[a["nSourceIndex"]] if a["nSourceIndex"] < len(anims) else a["nSourceIndex"] for a in bd["m_Animations"]]
            rec["src"] = dict(collections.Counter(a["nSourceType"] for a in bd["m_Animations"]))
            for g in md["m_PrimGroups"]:
                for u in g["m_UserData"]["m_Data"]:
                    if u.ty == "ModelPrimGroupData":
                        rec["prims"].append([u["m_nIndexCount"] // 3, u["m_nVertCount"], g["m_nMaterialID"]])
            for m in md["m_Materials"]:
                for u in m["m_UserData"]["m_Data"]:
                    if u.ty == "ModelMaterialData":
                        rec["mats"].append({n: (tex[u["m_n" + n]] if u["m_n" + n] < len(tex) else None) for n in ("DiffuseTint", "LeanMap0", "LeanMap1", "Roughness", "Metalness", "Opacity", "AOMap", "EmissionMap")})
            idx.setdefault(q["m_Name"], rec) if short == "Base" else idx.update({q["m_Name"] if q["m_Name"] not in idx else short + ":" + q["m_Name"]: rec})
        print(short, len(r["m_Entries"]), "entries", len(anims), "animations", "slack", p.slack)
    json.dump(idx, open(os.path.join(OUT, "index.json"), "w"), indent=0)
    print(len(idx))
