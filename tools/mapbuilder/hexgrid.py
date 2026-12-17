"""Civ VI hex geometry: odd rows are shifted half a tile east, row 0 is the south edge."""

NE, E, SE, SW, W, NW = range(6)
OPPOSITE = {NE: SW, E: W, SE: NW, SW: NE, W: E, NW: SE}


class Grid:
    def __init__(self, width, height, wrap_x=True):
        self.width = width
        self.height = height
        self.wrap_x = wrap_x

    def index(self, x, y):
        return y * self.width + x

    def coords(self, index):
        return index % self.width, index // self.width

    def neighbor(self, x, y, direction):
        odd = y & 1
        if direction == E:
            x += 1
        elif direction == W:
            x -= 1
        elif direction == NE:
            x, y = x + odd, y + 1
        elif direction == NW:
            x, y = x - 1 + odd, y + 1
        elif direction == SE:
            x, y = x + odd, y - 1
        elif direction == SW:
            x, y = x - 1 + odd, y - 1
        if not 0 <= y < self.height:
            return None
        if self.wrap_x:
            x %= self.width
        elif not 0 <= x < self.width:
            return None
        return x, y

    def neighbors(self, x, y):
        for direction in range(6):
            n = self.neighbor(x, y, direction)
            if n is not None:
                yield direction, n

    def distance(self, a, b):
        """Hex distance, going the short way around the world."""
        best = None
        for shift in ((0, self.width, -self.width) if self.wrap_x else (0,)):
            ax, ay = a
            bx, by = b[0] + shift, b[1]
            aq = ax - (ay - (ay & 1)) // 2
            bq = bx - (by - (by & 1)) // 2
            dq, dr = aq - bq, ay - by
            d = (abs(dq) + abs(dr) + abs(dq + dr)) // 2
            best = d if best is None else min(best, d)
        return best

    def within(self, x, y, radius):
        """All tiles within a hex radius, nearest first, in a stable order."""
        seen = {(x, y)}
        ring = [(x, y)]
        yield (x, y)
        for _ in range(radius):
            nxt = []
            for cx, cy in ring:
                for _, n in self.neighbors(cx, cy):
                    if n not in seen:
                        seen.add(n)
                        nxt.append(n)
            for n in nxt:
                yield n
            ring = nxt
