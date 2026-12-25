"""Runs inside Blender: writes down how the bones stand in one frame of a game animation, exactly as the finished man is shown (weapon in his hands, feet on the floor).
  blender -b --factory-startup -P poses.py -- usa Musketman_IdleA:0 [more frames]     -> poses/<who>.npz: names, parent, rest and one matrix per bone and frame (cm)
worn.py lets the clothes fall in that pose"""
import os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, ".."), HERE]
import numpy as np
import bpy
import dress, mh, plant, stuff
from kit import studio


def write(who, shots):
    d = pickle.load(open(os.path.join(mh.OUT, "wardrobe", who + ".pkl"), "rb"))
    stuff.UNIT = dress.CM
    studio.clean()
    f = dress.figure_of(dict(d, pieces=[], props=[], bare=None), dict(nohead=True, shots=shots), True)
    plant.Planted(f, d["bones"], [p for p in d["pieces"] if p.get("W") is not None], d.get("floor", -.75))
    names = [b.name for b in f.arm.data.bones]
    S = np.diag([1 / stuff.UNIT] * 3 + [1.0])
    cm = lambda m: S @ np.array(m) @ np.linalg.inv(S)
    out = dict(names=np.array(names), parent=np.array([names.index(b.parent.name) if b.parent else -1 for b in f.arm.data.bones]), rest=np.stack([cm(b.matrix_local) for b in f.arm.data.bones]))
    for s in shots:
        a, n = s.rsplit(":", 1)
        length = f.play(a)[1]
        bpy.context.scene.frame_set(int(round(float(n[:-1]) / 100 * (length - 1))) if n.endswith("%") else int(n))
        bpy.context.view_layer.update()
        P = np.stack([cm(f.arm.pose.bones[b].matrix) for b in names])
        P[:, :2, 3] -= P[names.index("Pelvis"), :2, 3] - out["rest"][names.index("Pelvis"), :2, 3]       # he stands where he stood
        out[s] = P
    np.savez(os.path.join(mh.POSES, who + ".npz"), **out)
    print("POSES", who, list(out)[3:], flush=True)


if __name__ == "__main__":
    a = sys.argv[sys.argv.index("--") + 1:]
    write(a[0], a[1:])
