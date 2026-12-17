"""River graph: hex corners are vertices, river edges connect them in their flow direction.

The original map has some rivers that flow uphill or meet head-on. Gathering Storm floods, dams
and river names all work on whole river systems, so every river is re-oriented here to run from
its sources to the sea (or to a lake, or to its lowest inland end when it never reaches water).
"""
import collections

from .hexgrid import E, SE, SW

# Corner offsets on a lattice where a tile is 2 units wide and rows are 3 units apart.
_N, _NE, _SE, _S, _SW, _NW = (0, 2), (1, 1), (1, -1), (0, -2), (-1, -1), (-1, 1)
# edge -> (corner a, corner b, flow id for a->b, flow id for b->a)
_EDGE = {
    E: (_SE, _NE, 0, 3),
    SE: (_S, _SE, 1, 4),
    SW: (_SW, _S, 2, 5),
}
_ATTR = {E: "river_e", SE: "river_se", SW: "river_sw"}


def _corner(grid, x, y, offset):
    px, py = 2 * x + (y & 1) + offset[0], 3 * y + offset[1]
    return (px % (2 * grid.width) if grid.wrap_x else px), py


def edges(plots, grid):
    """Yields (tile, edge, upstream corner, downstream corner)."""
    for (x, y), p in plots.items():
        for edge, (a, b, ab, _ba) in _EDGE.items():
            flow = getattr(p, _ATTR[edge])
            if flow is None:
                continue
            ca, cb = _corner(grid, x, y, a), _corner(grid, x, y, b)
            yield ((x, y), edge, ca, cb) if flow == ab else ((x, y), edge, cb, ca)


def drop_water_edges(plots, grid):
    """Rivers may only run between two land tiles."""
    removed = 0
    for (x, y), p in plots.items():
        for edge, attr in _ATTR.items():
            if getattr(p, attr) is None:
                continue
            n = grid.neighbor(x, y, edge)
            if n is None or p.is_water or plots[n].is_water:
                setattr(p, attr, None)
                removed += 1
    return removed


def water_corners(plots, grid):
    out = set()
    for (x, y), p in plots.items():
        if p.is_water:
            for c in (_N, _NE, _SE, _S, _SW, _NW):
                out.add(_corner(grid, x, y, c))
    return out


def systems(plots, grid):
    """Connected river systems as lists of (tile, edge, corner, corner)."""
    by_corner = collections.defaultdict(list)
    all_edges = list(edges(plots, grid))
    for e in all_edges:
        by_corner[e[2]].append(e)
        by_corner[e[3]].append(e)
    seen, result = set(), []
    for start in all_edges:
        key = (start[0], start[1])
        if key in seen:
            continue
        seen.add(key)
        stack, group = [start], []
        while stack:
            e = stack.pop()
            group.append(e)
            for corner in (e[2], e[3]):
                for other in by_corner[corner]:
                    k = (other[0], other[1])
                    if k not in seen:
                        seen.add(k)
                        stack.append(other)
        result.append(group)
    return result


def check(plots, grid):
    """Counts flow problems: corners where water splits, and dead ends away from water."""
    water = water_corners(plots, grid)
    out_deg, in_deg = collections.Counter(), collections.Counter()
    for _tile, _edge, up, down in edges(plots, grid):
        out_deg[up] += 1
        in_deg[down] += 1
    splits = [c for c, n in out_deg.items() if n > 1]
    sinks = [c for c in in_deg if out_deg[c] == 0 and c not in water]
    through_water = [c for c in out_deg if c in water and in_deg[c] > 0]
    return {"splits": splits, "inland_sinks": sinks, "passes_water": through_water}


def orient(plots, grid):
    """Re-orients every faulty river system so it drains into its largest body of water.

    Systems that already flow correctly are left exactly as the original author drew them.
    Returns the number of edges that changed direction.
    """
    size_at = _water_size_by_corner(plots, grid)
    changed = 0
    for group in systems(plots, grid):
        out_deg = collections.Counter(e[2] for e in group)
        in_deg = collections.Counter(e[3] for e in group)
        corners = set(out_deg) | set(in_deg)
        mouths = [c for c in corners if c in size_at]
        bad_split = any(n > 1 for n in out_deg.values())
        bad_sink = any(out_deg[c] == 0 and c not in size_at for c in in_deg)
        if not (bad_split or (bad_sink and mouths)):
            continue
        if mouths:
            biggest = max(size_at[c] for c in mouths)
            # Anything large is sea; a delta may reach it through several arms.
            targets = [c for c in mouths if size_at[c] == biggest or size_at[c] >= 60]
        else:
            # A river that never reaches water keeps its busiest existing low point.
            targets = [max(sorted(c for c in in_deg if out_deg[c] == 0) or sorted(corners),
                           key=lambda c: in_deg[c])]
        dist = {c: 0 for c in targets}
        queue = collections.deque(sorted(targets))
        links = collections.defaultdict(list)
        for e in group:
            links[e[2]].append(e[3])
            links[e[3]].append(e[2])
        while queue:
            c = queue.popleft()
            for other in sorted(links[c]):
                if other not in dist:
                    dist[other] = dist[c] + 1
                    queue.append(other)
        for (x, y), edge, up, down in group:
            if dist[up] < dist[down] or (dist[up] == dist[down] and up < down):
                attr = _ATTR[edge]
                flow = getattr(plots[(x, y)], attr)
                setattr(plots[(x, y)], attr, (flow + 3) % 6)
                changed += 1
    return changed


def _water_size_by_corner(plots, grid):
    """For each corner touching water: the size of the largest water body it touches."""
    body, sizes = {}, {}
    for key, p in plots.items():
        if not p.is_water or key in body:
            continue
        stack, members = [key], []
        body[key] = key
        while stack:
            k = stack.pop()
            members.append(k)
            for _, n in grid.neighbors(*k):
                if plots[n].is_water and n not in body:
                    body[n] = key
                    stack.append(n)
        sizes[key] = len(members)
    out = {}
    for (x, y), root in body.items():
        for c in (_N, _NE, _SE, _S, _SW, _NW):
            corner = _corner(grid, x, y, c)
            out[corner] = max(out.get(corner, 0), sizes[root])
    return out
