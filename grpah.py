from collections import deque

Coord = tuple[int, int]


class HashiGraphChecker:
    def __init__(self, islands: dict[Coord, int], max_bridges: int = 2):
        self.islands = dict(islands)
        self.max_bridges = max_bridges
        self.candidates = self._get_candidates()
        self.crossings = self._get_crossings()

    def _get_candidates(self):
        by_row, by_col, bridges = {}, {}, []
        for r, c in self.islands:
            by_row.setdefault(r, []).append(c)
            by_col.setdefault(c, []).append(r)

        for r, cols in by_row.items():
            cols.sort()
            for c1, c2 in zip(cols, cols[1:]):
                bridges.append(("H", (r, c1), (r, c2), r, r, c1, c2))

        for c, rows in by_col.items():
            rows.sort()
            for r1, r2 in zip(rows, rows[1:]):
                bridges.append(("V", (r1, c), (r2, c), r1, r2, c, c))

        return bridges

    def _get_crossings(self):
        h = [(i, b) for i, b in enumerate(self.candidates) if b[0] == "H"]
        v = [(i, b) for i, b in enumerate(self.candidates) if b[0] == "V"]
        return [
            (i, j)
            for i, (_, _, _, hr1, hr2, hc1, hc2) in h
            for j, (_, _, _, vr1, vr2, vc1, vc2) in v
            if vr1 < hr1 < vr2 and hc1 < vc1 < hc2
        ]

    def count_crossings(self, counts: list[int]) -> int:
        return sum(1 for i, j in self.crossings if counts[i] > 0 and counts[j] > 0)

    def connected_components(self, counts: list[int]) -> list[set[Coord]]:
        adj: dict[Coord, list[Coord]] = {k: [] for k in self.islands}
        for cnt, (_, u, v, *_) in zip(counts, self.candidates):
            if cnt > 0:
                adj[u].append(v)
                adj[v].append(u)

        seen, comps = set(), []
        for start in self.islands:
            if start in seen:
                continue
            comp, q = set(), deque([start])
            seen.add(start)
            while q:
                cur = q.popleft()
                comp.add(cur)
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        q.append(nxt)
            comps.append(comp)
        return comps

    def fitness(self, counts: list[int]) -> float:
        deg = {k: 0 for k in self.islands}
        cap_err = 0
        for cnt, (_, u, v, *_) in zip(counts, self.candidates):
            if cnt < 0 or cnt > self.max_bridges:
                cap_err += abs(cnt - min(max(cnt, 0), self.max_bridges))
            if cnt > 0:
                deg[u] += cnt
                deg[v] += cnt

        deg_err = sum(abs(deg[k] - target) for k, target in self.islands.items())
        cross_err = self.count_crossings(counts)
        isolated_err = max(0, len(self.connected_components(counts)) - 1)

        penalty = 50 * cap_err + 10 * deg_err + 25 * cross_err + 40 * isolated_err
        return -penalty
