"""Stretches the 230x116 map region by region onto a 256x128 grid.

A thin-plate spline runs through points set by hand (source tile : new tile). Europe, Japan and Hawaii only move,
the other continents grow, and the empty Arctic and Antarctic rows make room for them.
"""
import numpy as np

W0, H0, W1, H1 = 230, 116, 256, 128

PTS="""
# Europe, moved but not scaled
3,101:7,118 7,92:11,109 15,90:19,107 5,73:9,90 13,66:17,83 18,83:22,100 28,94:32,111 28,104:32,121 36,107:40,124 33,84:37,101 26,73:30,90 29,66:33,83 36,68:40,85 41,73:45,90 49,73:53,90 47,93:51,110 24,85:28,102 40,84:44,101 47,103:51,120
# Africa
9,61:12,77 20,62:24,79 31,61:36,78 41,60:47,77 5,52:5,66 5,45:4,57 12,39:13,48 20,41:23,51 26,37:30,46 27,32:31,39 25,22:28,27 29,8:33,9 36,10:44,12 45,22:56,28 46,30:58,38 47,38:60,48 60,46:75,58 42,52:50,66 25,50:29,64 52,22:67,28 51,28:66,35
# Middle East, Central Asia
48,52:57,66 62,53:76,67 56,60:65,76 46,66:51,83 59,70:67,88 60,78:66,95 70,75:80,95 60,95:65,113 68,64:79,83
# India
80,43:96,54 78,48:93,61 72,57:85,73 80,65:94,84 89,58:106,75 91,66:107,86 81,42:98,52
# Southeast Asia
98,52:117,67 104,38:125,49 98,42:118,54 103,60:123,78 106,33:127,42 112,30:134,38 112,37:134,47 117,51:140,66 120,45:144,58 123,40:147,51 137,35:163,45 94,57:112,74
# Australia, New Zealand
114,13:136,17 111,20:132,26 122,29:145,37 130,31:155,39 138,18:164,23 131,9:156,12 132,4:157,6 124,20:148,26 149,15:176,19 145,4:171,6
# China, Korea, Japan (Japan not scaled)
117,69:138,89 110,81:129,103 118,76:138,97 107,74:126,95 95,72:112,93 119,60:142,78 131,73:152,94 122,69:143,90 133,79:154,100 133,88:154,109
# Siberia
80,95:91,117 100,90:117,113 80,105:90,129 110,105:127,129 125,95:144,118 143,95:163,118 150,104:171,128
# Pacific, islands not scaled
160,60:181,80 157,62:178,82 164,29:187,38 179,21:202,28 160,46:182,60 170,33:193,43 192,44:206,59
# North America
166,98:184,122 171,91:190,115 173,88:192,112 172,79:191,102 174,74:193,96 176,65:196,86 184,61:206,82 187,61:210,82 187,68:209,90 193,70:217,93 195,63:218,84 201,66:227,88 206,77:232,101 209,82:236,107 213,85:240,110 221,90:248,116 217,95:244,121 200,89:226,115 190,99:213,126 196,84:222,109 184,80:206,104 183,92:204,117 223,100:250,126 199,51:216,70 197,64:222,86 202,61:228,82 212,59:238,78 190,59:212,79
# South America
198,37:212,52 199,40:213,56 203,49:221,68 208,51:229,70 218,46:242,63 222,42:246,58 228,37:253,51 226,32:251,45 219,24:243,34 216,18:239,27 209,12:228,20 213,15:235,23 209,1:227,6 215,6:237,12 205,13:221,21 205,22:221,32 204,27:219,38 201,33:215,46 212,40:231,55
"""


def _points():
    pairs = [pair for line in PTS.splitlines() if line and line[0] != "#" for pair in line.split()]
    return np.array([[float(v) for half in pair.split(":") for v in half.split(",")] for pair in pairs])


def flat(tiles):
    """Tiles to plane positions: odd rows lie half a tile further east."""
    tiles = np.atleast_2d(np.asarray(tiles, float))
    return np.stack([tiles[:, 0] + .5 * (tiles[:, 1].astype(int) & 1), tiles[:, 1]], 1)


class Spline:
    def __init__(self, a, b, width_a, width_b, smoothing=8.0):
        # The world is round: every point is repeated one world further east and west.
        a = np.vstack([a + [k * width_a, 0] for k in (-1, 0, 1)])
        b = np.vstack([b + [k * width_b, 0] for k in (-1, 0, 1)])
        n = len(a)
        self.points = a
        system = np.zeros((n + 3, n + 3))
        system[:n, :n] = self._kernel(a) + smoothing * np.eye(n)
        side = np.hstack([np.ones((n, 1)), a])
        system[:n, n:], system[n:, :n] = side, side.T
        self.weights = np.linalg.solve(system, np.vstack([b, np.zeros((3, 2))]))

    def _kernel(self, a):
        r2 = ((a[:, None] - self.points[None]) ** 2).sum(-1)
        return .5 * r2 * np.log(np.maximum(r2, 1e-12))

    def __call__(self, positions):
        positions = np.atleast_2d(np.asarray(positions, float))
        return np.hstack([self._kernel(positions), np.ones((len(positions), 1)), positions]) @ self.weights


_P = _points()
_SOURCE, _NEW = flat(_P[:, :2]), flat(_P[:, 2:])
backward = Spline(_NEW, _SOURCE, W1, W0)
forward = Spline(_SOURCE, _NEW, W0, W1)


def tile_at(position, width, height):
    y = int(round(position[1]))
    return int(round(position[0] - .5 * (y & 1))) % width, y


def tile_at_clamped(position):
    y = min(H1 - 1, max(0, int(round(position[1]))))
    return int(round(position[0] - .5 * (y & 1))) % W1, y


def new_tile(x, y):
    """Where a tile of the old map lies on the new one."""
    return tile_at_clamped(forward(flat([(x, y)]))[0])


def old_tiles():
    """For every new tile the old tile under it, or None beyond the old map's edge."""
    tiles = [(x, y) for y in range(H1) for x in range(W1)]
    out = {}
    for tile, position in zip(tiles, backward(flat(tiles))):
        old = tile_at(position, W0, H0)
        out[tile] = old if 0 <= old[1] < H0 else None
    return out
