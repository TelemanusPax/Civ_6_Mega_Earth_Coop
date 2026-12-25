"""The skeleton of our men. Names, order, parents and directions of the bones are the game's own (its animations are turns of these bones), but every joint sits where the body has it.
The game's skeleton belongs to its stocky figures: measured on our men its upper arms are 19 % and its forearms 12 % too long, the shoulder joint lies 2-4 cm outside and above the real one,
the hip joint 5 cm too low and 4 cm too far in front, the ankle 7 cm too high. On it shoulders look dislocated, hands reach past the weapon and feet turn inside the shin.
Civ VI takes skeletons of one's own; its animations are brought onto this one by the turns of the bones, hands and feet by their places (posing.py).
human.json holds the finished skeleton (4x4 matrices of the bones in the game's unit of 13.46 cm, the attachment points and the names of the game's clips for foot soldiers), so nobody needs the game to build a man.
  make()                 human.json -> build/u3d/rigs/Human.pkl (fit.civ calls it by itself)
  python human.py        works human.json out again from the installed game, after a change of the joints below"""
import json, os, pickle, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE]
import numpy as np
import mh

FILE, RIG = os.path.join(HERE, "human.json"), os.path.join(mh.OUT, "rigs", "Human.pkl")
SOURCE, CM = "Musketman_ArmorA", 13.46
ARM, FOREARM = 28.0, 27.0                                       # cm. de Leva 1996 for a man of 176.5 cm: 28.6 and 27.3 between the joints
# joints of the left half in the rest pose, cm: the mean of our five bodies (persons.json) after fit.size and with the trunk as fit.pose sets it; legs as they stand in the rest pose
JOINTS = dict(Pelvis=(-.7, 0, 93.3), Spine1=(-2.9, 0, 103.3), Ribcage=(-3.5, 0, 115.8), Neck=(1.9, 0, 151.8), Head=(5.2, 0, 160.3), LShoulder=(3.0, 2.3, 144.0), LArm=(2.1, 19.8, 141.1),
              LLeg=(-.7, 11.2, 93.3), LShin=(3.3, 12.4, 51.4), LFoot=(1.2, 16.9, 7.2), LToe1=(15.3, 18.8, 2.8))


def make():
    """human.json -> the file that figure.rig reads"""
    d = json.load(open(FILE))
    W, par = np.array(d["bones"], float), np.array(d["parent"], int)
    sk = dict(names=np.array(d["names"]), parent=par, world=W, local=np.stack([W[i] if p < 0 else np.linalg.inv(W[p]) @ W[i] for i, p in enumerate(par)]), inverse=np.linalg.inv(W))
    os.makedirs(os.path.dirname(RIG), exist_ok=True)
    t = RIG + ".%d" % os.getpid()
    with open(t, "wb") as h:
        pickle.dump(dict(skeletons=[sk], points={k: (i, np.array(m, np.float32)) for k, (i, m) in d["points"].items()}, anims=d["anims"], source=d["source"]), h)
    os.replace(t, RIG)


def derive():
    """our skeleton from the one of the game's musketeer"""
    sys.path.insert(0, os.path.join(HERE, ".."))
    import extract
    d = extract.unit(SOURCE)
    sk = d["skeletons"][0]
    names, par = list(sk["names"]), list(sk["parent"])
    old = np.array(sk["world"], float)
    O = {n: old[i, :3, 3] * CM for i, n in enumerate(names)}
    J = {n: np.array(p, float) for n, p in JOINTS.items()}
    between = lambda a, b, old_a, old_b, old_c: a + (b - a) * np.linalg.norm(old_c - old_a) / np.linalg.norm(old_b - old_a)
    J["LForearm"] = J["LArm"] + ARM * (O["LForearm"] - O["LArm"]) / np.linalg.norm(O["LForearm"] - O["LArm"])
    J["LHand"] = J["LForearm"] + FOREARM * (O["LHand"] - O["LForearm"]) / np.linalg.norm(O["LHand"] - O["LForearm"])
    for t, a, b in (("LArmTwist01", "LArm", "LForearm"), ("LForearmTwist01", "LForearm", "LHand"), ("LForearmTwist02", "LForearm", "LHand"), ("LLegTwist01", "LLeg", "LShin")):
        J[t] = between(J[a], J[b], O[a], O[b], O[t])
    for n in list(J):
        if n[0] == "L":
            J["R" + n[1:]] = J[n] * (1, -1, 1)
    W = old.copy()
    for i, n in enumerate(names):                               # what has no place of its own goes with its parent
        W[i, :3, 3] = (J[n] if n in J else O[n] + (W[par[i], :3, 3] * CM - O[names[par[i]]] if par[i] >= 0 else 0)) / CM
    row = lambda v: "[" + ", ".join(json.dumps(x) for x in v) + "]"
    with open(FILE, "w", newline="\n") as h:                    # one bone per line
        h.write('{"source": %s,\n "unit": "13.46 cm",\n "names": %s,\n "parent": %s,\n "bones": [\n  %s],\n "points": {\n  %s},\n "anims": %s}\n' % (
            json.dumps(SOURCE), json.dumps(names), row(int(p) for p in par), ",\n  ".join(json.dumps(m.tolist()) for m in W),
            ",\n  ".join("%s: %s" % (json.dumps(k), json.dumps([int(i), np.asarray(m, float).tolist()])) for k, (i, m) in d["points"].items()), json.dumps(sorted(set(d["anims"])))))
    make()
    return names, W


if __name__ == "__main__":
    n, W = derive()
    for b in ("Pelvis", "Spine1", "Ribcage", "Neck", "Head", "LShoulder", "LArm", "LArmTwist01", "LForearm", "LForearmTwist01", "LForearmTwist02", "LHand", "LLeg", "LLegTwist01", "LShin", "LFoot", "LToe1", "CapeTop", "accessoryLHip"):
        print("%-16s" % b, (W[n.index(b), :3, 3] * CM).round(1))
