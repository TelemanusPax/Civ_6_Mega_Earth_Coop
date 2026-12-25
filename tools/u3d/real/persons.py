"""Gives every man a face of his own: the measures of his people (face.NORM) plus his own deviations in mm, then features by hand -> heads.json.
python persons.py           works out all faces again and draws them to build/u3d/look/faces.png
load()                      {name: settings for mh.shape under "shape"} for the recipes in men/"""
import json, os, sys
sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]
import numpy as np, mh, face

FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "heads.json")          # "start": where the search begins, "shape": what came out

# d: deviations in mm from the average of his people; f: features set by hand; fix: controls that the search must leave alone
D=dict(
  euro=dict(norm="european", d=dict(go=8,zy=5,n_gn=2,sn_gn=2,n_sn=-1.0,al=2.5,en=1.0,ch=1.5,ls_sto=-1.0,sn_prn=-2.0,ear=2),
       f=dict(age=44,**{"nose-hump":.12,"chin-bones":.75,"chin-prominent":.5,"cheek-bones":.65,"eyebrows-trans-down":.55,"eyebrows-angle-down":.15,"head-fat":-.05,"cheek-inner":-.1,"nose-point-width":.45}),
       fix={"nose-scale-depth":.15,"nose-point-up":.0,"nose-volume":.15,"nose-trans-up":.2}),
  afro=dict(norm="african", d=dict(al=1.0,ls_sto=.2,sto_li=.3,ch=.5,go=-3,zy=1,sn_prn=-.5,n_gn=-1,en=.4,eye=.4),
       f=dict(age=26,**{"nose-hump":-.10,"head-fat":-.05,"cheek-bones":.45,"chin-prominent":.15,"eyebrows-trans-forward":.10,"nose-point-width":.45}),
       fix={"nose-scale-depth":.30,"nose-point-up":.05,"nose-volume":.1,"nose-trans-up":-.1,"mouth-trans-forward":-.40}),
  turk=dict(norm="westasian", d=dict(go=-5,zy=-3,n_gn=5,n_sn=4,sn_prn=1.5,al=.5,en=-1.0,tr_n=2,ear=3),
       f=dict(age=45,**{"nose-hump":.75,"nose-point-down":.45,"cheek-bones":.65,"head-fat":-.40,"cheek-inner":-.35,"eyebrows-trans-down":.55,"nose-point-width":.55}),
       fix={"nose-scale-depth":.35,"nose-point-up":.0,"nose-trans-up":.3,"nose-volume":.15}),
  qing=dict(norm="eastasian", d=dict(go=3,zy=3,n_gn=-1,al=1,eye=-.5,ch=1,sn_prn=-1.0), f=dict(age=38,**{"head-fat":-.05,"cheek-bones":.55,"nose-point-width":.45}),
       fix={"nose-scale-depth":.15,"nose-point-up":.0}),
  lakota=dict(norm="american", d=dict(n_sn=4,sn_prn=1.5,zy=4,go=4,ch=4,eye=-.8,sn_gn=2,al=1.0,ear=2),
       f=dict(age=52,**{"nose-hump":.80,"nose-point-down":.45,"cheek-bones":.9,"cheek-inner":-.35,"head-fat":-.35,"mouth-angles-down":.4,"eyebrows-trans-down":.4,"chin-prominent":.35,"nose-point-width":.60,"vault":1.7}),
       fix={"nose-scale-depth":.40,"nose-point-up":.0,"nose-trans-up":.3,"nose-volume":.15}))


def load():
    return json.load(open(FILE))


def work(names=None):
    H = load()
    for k, v in D.items():
        if names and k not in names:
            continue
        S = H[k]["start"]
        p = {a: b for a, b in S.items() if a not in face.CONTROLS}
        p.update({a: b for a, b in v["f"].items() if a not in face.CONTROLS})
        want = {a: b + v["d"].get(a, 0) for a, b in face.NORM[v["norm"]].items()}
        r = face.fit(want, {**p, **v.get("fix", {})}, fixed=tuple(v.get("fix", {})), say=False)
        m = face.measures(face.points(mh.shape(**r)))
        print(k, "worst misses (mm):", sorted([(round(abs(m[a] - want[a]), 1), a, round(want[a], 1)) for a in want])[-5:])
        H[k]["shape"] = {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r.items()}
    json.dump(H, open(FILE, "w"), indent=1)


if __name__ == "__main__":
    work([a for a in sys.argv[1:] if a in D])
