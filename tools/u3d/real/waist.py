"""Does cloth roll up above the belt? python waist.py [usa ...]
Outline of the coat from the belt to the chest in the default pose, without the arms: how far it stands out at the left, right, front and back. A coat drawn down under its belt runs in a nearly straight line from the belt to the chest;
what stands out beyond that line, more than the body itself does, is a bump. Good: under .5 cm (tailored), under 1.5 cm (loose shirts and robes)."""
import sys
sys.path[:0] = [".", ".."]
import numpy as np
import fit, mh, persons, relief, stand

MEN = dict(usa=(103, .5), russia=(110, .5), ottoman=(108, .5), lakota=(105, 1.5), qing=(107, 1.5))
COATS = ("coat", "tunic", "jacket", "shirt", "robe", "kurtka", "lancer")
ARMS = [s + b for s in "LR" for b in ("Arm", "ArmTwist01", "Forearm", "ForearmTwist01", "ForearmTwist02", "Hand")]


def outline(p, who, belt, pose=True, slab=.7):
    """(heights above the belt, reach to the left, right, front, back) of the trunk part"""
    q = relief.posed(p, who) if pose else p
    k = np.asarray(p.W)[:, [fit.BONES.index(b) for b in ARMS]].sum(1) < .2
    P = q.P[k]
    if pose:                                                    # upright again: seen from the pelvis
        M = np.linalg.inv(stand.moves(stand.load(who), "stand")["Ribcage"])
        P = P @ M[:3, :3].T + M[:3, 3]
    H, out = np.arange(-6, 23, 2), []
    for h in H:
        a = P[np.abs(P[:, 2] - belt - h) < slab]
        b = a[np.abs(a[:, 1]) < 6]
        out.append((a[:, 1].max(), -a[:, 1].min(), b[:, 0].max(), -b[:, 0].min()) if len(b) else (np.nan,) * 4)
    return H, np.array(out)


if __name__ == "__main__":
    for w in [a for a in sys.argv[1:] if a in MEN] or MEN:
        belt, most = MEN[w]
        c = max((p for p in relief.load(w) if any(k in p.name for k in COATS)), key=lambda p: len(p.P))
        X, Q, ix = mh.part(fit.pose(mh.shape(**persons.load()[stand.HEAD[w]]["shape"])), "body")
        skin = type("P", (), dict(P=X, W=fit.weights(fingers=False)[ix], F4=Q, F3=np.zeros((0, 3), int), name="skin", mat=None))()
        (H, R), (_, S) = outline(c, w, belt), outline(skin, w, belt, slab=1.8)
        i, j = list(H).index(2), list(H).index(16)
        over = lambda R: R[i:j + 1] - R[i] - (R[j] - R[i]) * ((H[i:j + 1] - H[i]) / (H[j] - H[i]))[:, None]
        bump = (over(R) - np.maximum(over(S), 0)).max(0)
        print("%-8s %-14s belt at %d | bump left %.1f right %.1f front %.1f back %.1f cm %s" % (w, c.name, belt, *bump, "ok" if bump.max() <= most else "<-- TOO MUCH, at most %.1f" % most))
        if "-v" in sys.argv:
            for h, r, s in zip(H, R, S):
                print("   %+3d cm: left %5.1f right %5.1f front %5.1f back %5.1f | skin %5.1f %5.1f %5.1f %5.1f" % (h, *r, *s))
