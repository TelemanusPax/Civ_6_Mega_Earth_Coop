"""Reads .artdef files into plain dicts: {collection: {element: {"_f": {param: value}, collection: {...}}}}"""
import glob, os
import xml.etree.ElementTree as ET
from civ6_blp import GAME


def value(e):
    cls = e.get("class", "").split("..")[-1]
    def t(n):
        x = e.find(n)
        return None if x is None else (x.get("text") if x.get("text") is not None else x.text)
    if cls == "ArtDefReferenceValue":
        return (t("m_RootCollectionName"), t("m_ElementName"))
    if cls == "RGBValue":
        return tuple(float(t(n)) for n in ("m_r", "m_g", "m_b"))
    if cls == "BLPEntryValue":
        return ("BLP", t("m_EntryName"), t("m_XLPClass"), t("m_LibraryName"))
    for n in ("m_Value", "m_nValue", "m_fValue", "m_bValue"):
        if e.find(n) is not None:
            v = t(n)
            if n == "m_nValue":
                return int(v)
            if n == "m_fValue":
                return float(v)
            return v
    return cls


def element(e):
    out = {"_f": {}}
    f = e.find("m_Fields/m_Values")
    if f is not None:
        for v in f.findall("Element"):
            out["_f"][v.find("m_ParamName").get("text")] = value(v)
    for c in e.findall("m_ChildCollections/Element"):
        out[c.find("m_CollectionName").get("text")] = {x.find("m_Name").get("text"): element(x) for x in c.findall("Element")}
    return out


def read(path):
    r = ET.parse(path).getroot()
    out = {}
    for c in r.findall("m_RootCollections/Element"):
        out[c.find("m_CollectionName").get("text")] = {x.find("m_Name").get("text"): element(x) for x in c.findall("Element")}
    return out


def merge(a, b):
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(a.get(k), dict):
            merge(a[k], v)
        else:
            a[k] = v
    return a


def all_units():
    """base game and DLC merged: units, member types, attachment bins"""
    out = {}
    for f in [GAME + r"\Base\ArtDefs\Units.artdef", GAME + r"\Base\ArtDefs\Unit_Bins.artdef"] + sorted(glob.glob(GAME + r"\DLC\*\ArtDefs\Unit*.artdef")):
        merge(out, read(f))
    return out


if __name__ == "__main__":
    import json, sys
    a = all_units()
    print({k: len(v) for k, v in a.items()})
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "build", "u3d", "game")
    os.makedirs(out, exist_ok=True)
    json.dump(a, open(os.path.join(out, "artdefs.json"), "w"))
    m = a["UnitMemberTypes"]
    for n in sys.argv[1:] or ["Musketman"]:
        print(n, json.dumps(m.get(n), indent=1)[:5000])
