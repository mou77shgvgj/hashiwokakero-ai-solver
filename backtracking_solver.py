from collections import deque
from typing import Dict, List, Optional, Tuple


class HashiBacktrackingSolver:
    def __init__(self, rows: int, cols: int, grid: List[List[int]]):
        self.rows, self.cols, self.grid = rows, cols, grid
        self.islands: List[Tuple[int, int, int, int]] = []
        for r in range(rows):
            for c in range(cols):
                if grid[r][c] > 0:
                    self.islands.append((len(self.islands), r, c, grid[r][c]))

        self.candidates = self._find_candidates()
        self.crossings = self._precompute_crossings()
        self.incident: Dict[int, List[int]] = {i[0]: [] for i in self.islands}
        for idx, (u, v, _, _, _, _) in enumerate(self.candidates):
            self.incident[u].append(idx)
            self.incident[v].append(idx)
        self.nodes_visited = 0

    def _find_candidates(self):
        pos = {(r, c): iid for iid, r, c, _ in self.islands}
        cands = []
        for iid, r, c, _ in self.islands:
            for cc in range(c + 1, self.cols):
                if (r, cc) in pos:
                    oid = pos[(r, cc)]
                    u, v = (iid, oid) if iid < oid else (oid, iid)
                    cands.append((u, v, "H", r, c, cc))
                    break
            for rr in range(r + 1, self.rows):
                if (rr, c) in pos:
                    oid = pos[(rr, c)]
                    u, v = (iid, oid) if iid < oid else (oid, iid)
                    cands.append((u, v, "V", c, r, rr))
                    break
        return cands

    @staticmethod
    def _crosses(b1, b2) -> bool:
        _, _, o1, p1, a1, b1_end = b1
        _, _, o2, p2, a2, b2_end = b2
        if o1 == o2:
            return False
        h_r, h_min, h_max, v_c, v_min, v_max = (
            (p1, a1, b1_end, p2, a2, b2_end) if o1 == "H" else (p2, a2, b2_end, p1, a1, b1_end)
        )
        return (h_min < v_c < h_max) and (v_min < h_r < v_max)

    def _precompute_crossings(self) -> List[List[int]]:
        n = len(self.candidates)
        adj = [[] for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                if self._crosses(self.candidates[i], self.candidates[j]):
                    adj[i].append(j)
                    adj[j].append(i)
        return adj

    def _is_connected(self, counts: List[int]) -> bool:
        if not self.islands:
            return True
        graph: Dict[int, List[int]] = {i[0]: [] for i in self.islands}
        for idx, cnt in enumerate(counts):
            if cnt > 0:
                u, v = self.candidates[idx][0], self.candidates[idx][1]
                graph[u].append(v)
                graph[v].append(u)
        start = self.islands[0][0]
        seen, q = {start}, deque([start])
        while q:
            cur = q.popleft()
            for nxt in graph[cur]:
                if nxt not in seen:
                    seen.add(nxt)
                    q.append(nxt)
        return len(seen) == len(self.islands)

    def _has_crossing(self, idx: int, counts: List[int]) -> bool:
        return any(counts[o] > 0 for o in self.crossings[idx])

    def _can_place(self, idx: int, amt: int, counts: List[int], deg: List[int]) -> bool:
        if counts[idx] + amt > 2:
            return False
        u, v = self.candidates[idx][0], self.candidates[idx][1]
        if deg[u] + amt > self.islands[u][3] or deg[v] + amt > self.islands[v][3]:
            return False
        return not (amt > 0 and counts[idx] == 0 and self._has_crossing(idx, counts))

    def _dead_end(self, counts: List[int], deg: List[int], decided: List[bool]) -> bool:
        for iid, _, _, target in self.islands:
            need = target - deg[iid]
            if need < 0:
                return True
            extra = 0
            for c_idx in self.incident[iid]:
                if decided[c_idx] or (counts[c_idx] == 0 and self._has_crossing(c_idx, counts)):
                    continue
                u, v = self.candidates[c_idx][0], self.candidates[c_idx][1]
                other = v if u == iid else u
                other_rem = self.islands[other][3] - deg[other]
                extra += max(0, min(2 - counts[c_idx], other_rem))
            if extra < need:
                return True
        return False

    def _pick_next(self, deg: List[int], decided: List[bool]) -> Optional[int]:
        best_idx, best_score = None, None
        for idx, is_dec in enumerate(decided):
            if is_dec:
                continue
            u, v = self.candidates[idx][0], self.candidates[idx][1]
            ru, rv = self.islands[u][3] - deg[u], self.islands[v][3] - deg[v]
            score = (min(ru, rv), ru + rv)
            if best_score is None or score < best_score:
                best_score, best_idx = score, idx
        return best_idx

    def solve(self) -> Optional[Dict[Tuple[int, int], int]]:
        n = len(self.candidates)
        counts, decided = [0] * n, [False] * n
        deg = [0] * len(self.islands)
        self.nodes_visited = 0

        def bt() -> bool:
            self.nodes_visited += 1
            if all(decided):
                return all(deg[i[0]] == i[3] for i in self.islands) and self._is_connected(counts)
            if self._dead_end(counts, deg, decided):
                return False
            idx = self._pick_next(deg, decided)
            if idx is None:
                return False
            u, v = self.candidates[idx][0], self.candidates[idx][1]
            max_add = min(2, self.islands[u][3] - deg[u], self.islands[v][3] - deg[v])
            opts = [a for a in (2, 1) if a <= max_add and self._can_place(idx, a, counts, deg)] + [0]
            for amt in opts:
                counts[idx], decided[idx] = amt, True
                deg[u] += amt
                deg[v] += amt
                if bt():
                    return True
                deg[u] -= amt
                deg[v] -= amt
                counts[idx], decided[idx] = 0, False
            return False

        return (
            {(self.candidates[i][0], self.candidates[i][1]): counts[i] for i in range(n) if counts[i] > 0}
            if bt() else None
        )
