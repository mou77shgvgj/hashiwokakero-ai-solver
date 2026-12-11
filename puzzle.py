from dataclasses import dataclass, field
from typing import Dict, List, Tuple

Coord = Tuple[int, int]


@dataclass
class Island:
    id: int
    row: int
    col: int
    required: int

    @property
    def pos(self) -> Coord:
        return (self.row, self.col)


@dataclass(frozen=True)
class Bridge:
    u: int
    v: int
    count: int = 1

    def __post_init__(self):
        if not (1 <= self.count <= 2):
            raise ValueError("Bridge count between two islands must be 1 or 2.")


@dataclass
class HashiGrid:
    rows: int
    cols: int
    islands_input: List[Tuple[int, int, int]]
    islands: Dict[int, Island] = field(init=False)
    pos_to_id: Dict[Coord, int] = field(init=False)

    def __post_init__(self):
        if self.rows <= 0 or self.cols <= 0:
            raise ValueError("Grid dimensions must be positive.")
        self.islands = {}
        self.pos_to_id = {}
        for idx, (r, c, req) in enumerate(self.islands_input):
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"Island at {(r, c)} is out of grid bounds.")
            if req <= 0:
                raise ValueError(f"Island at {(r, c)} must have a positive number.")
            if (r, c) in self.pos_to_id:
                raise ValueError(f"Duplicate island at {(r, c)}.")
            isl = Island(id=idx, row=r, col=c, required=req)
            self.islands[idx] = isl
            self.pos_to_id[(r, c)] = idx

    def possible_bridges(self) -> List[Tuple[int, int, str]]:
        candidates: List[Tuple[int, int, str]] = []
        for u_id, u in self.islands.items():
            for c in range(u.col + 1, self.cols):
                if (u.row, c) in self.pos_to_id:
                    v_id = self.pos_to_id[(u.row, c)]
                    candidates.append((u_id, v_id, "H"))
                    break
            for r in range(u.row + 1, self.rows):
                if (r, u.col) in self.pos_to_id:
                    v_id = self.pos_to_id[(r, u.col)]
                    candidates.append((u_id, v_id, "V"))
                    break
        return candidates

    def _segment(self, b: Bridge) -> Tuple[str, int, int, int]:
        a = self.islands[b.u]
        c = self.islands[b.v]
        if a.row == c.row:
            return ("H", a.row, min(a.col, c.col), max(a.col, c.col))
        if a.col == c.col:
            return ("V", a.col, min(a.row, c.row), max(a.row, c.row))
        raise ValueError(f"Bridge {b} is neither horizontal nor vertical.")

    @staticmethod
    def _crosses(seg1: Tuple[str, int, int, int], seg2: Tuple[str, int, int, int]) -> bool:
        if seg1[0] == seg2[0]:
            return False
        h_seg = seg1 if seg1[0] == "H" else seg2
        v_seg = seg2 if seg1[0] == "H" else seg1
        _, r, c1, c2 = h_seg
        _, c, r1, r2 = v_seg
        return (c1 < c < c2) and (r1 < r < r2)

    def current_degrees(self, bridges: List[Bridge]) -> Dict[int, int]:
        deg = {isl_id: 0 for isl_id in self.islands}
        for b in bridges:
            deg[b.u] += b.count
            deg[b.v] += b.count
        return deg

    def validate_bridges(self, bridges: List[Bridge], require_exact: bool = False) -> Tuple[bool, List[str]]:
        errors: List[str] = []
        pair_counts: Dict[Tuple[int, int], int] = {}
        segments: List[Tuple[Bridge, Tuple[str, int, int, int]]] = []

        for b in bridges:
            if b.u not in self.islands or b.v not in self.islands or b.u == b.v:
                errors.append(f"Invalid island endpoints in bridge {b}.")
                continue
            if not (1 <= b.count <= 2):
                errors.append(f"Bridge count must be 1 or 2: {b}.")
                continue

            pair = tuple(sorted((b.u, b.v)))
            pair_counts[pair] = pair_counts.get(pair, 0) + b.count
            if pair_counts[pair] > 2:
                errors.append(f"More than 2 bridges between islands {pair}.")

            try:
                seg = self._segment(b)
                if seg[0] == "H":
                    _, r, c1, c2 = seg
                    if not (0 <= r < self.rows and 0 <= c1 < c2 < self.cols):
                        errors.append(f"Horizontal bridge {b} out of bounds.")
                else:
                    _, c, r1, r2 = seg
                    if not (0 <= c < self.cols and 0 <= r1 < r2 < self.rows):
                        errors.append(f"Vertical bridge {b} out of bounds.")
                segments.append((b, seg))
            except ValueError as exc:
                errors.append(str(exc))

        for i in range(len(segments)):
            b1, s1 = segments[i]
            for j in range(i + 1, len(segments)):
                b2, s2 = segments[j]
                if self._crosses(s1, s2):
                    errors.append(f"Crossing between bridge {b1} and bridge {b2}.")

        deg = self.current_degrees(bridges)
        for isl_id, isl in self.islands.items():
            if deg[isl_id] > isl.required:
                errors.append(f"Island {isl_id} {isl.pos} exceeded capacity ({deg[isl_id]} > {isl.required}).")
            elif require_exact and deg[isl_id] != isl.required:
                errors.append(f"Island {isl_id} {isl.pos} mismatch ({deg[isl_id]} != {isl.required}).")

        if require_exact and len(self.islands) > 1:
            adj = {isl_id: [] for isl_id in self.islands}
            for b in bridges:
                if b.count > 0 and b.u in adj and b.v in adj:
                    adj[b.u].append(b.v)
                    adj[b.v].append(b.u)
            start = next(iter(self.islands))
            seen = {start}
            stack = [start]
            while stack:
                cur = stack.pop()
                for nxt in adj[cur]:
                    if nxt not in seen:
                        seen.add(nxt)
                        stack.append(nxt)
            if len(seen) != len(self.islands):
                errors.append("Islands do not form a single connected component.")

        return (len(errors) == 0, errors)

    def render(self, bridges: List[Bridge] | None = None) -> str:
        bridges = bridges or []
        cells = [["." for _ in range(self.cols)] for _ in range(self.rows)]

        for b in bridges:
            seg = self._segment(b)
            if seg[0] == "H":
                _, r, c1, c2 = seg
                ch = "=" if b.count == 2 else "-"
                for c in range(c1 + 1, c2):
                    cells[r][c] = "X" if cells[r][c] in ("|", "H") else ch
            else:
                _, c, r1, r2 = seg
                ch = "H" if b.count == 2 else "|"
                for r in range(r1 + 1, r2):
                    cells[r][c] = "X" if cells[r][c] in ("-", "=") else ch

        for isl in self.islands.values():
            cells[isl.row][isl.col] = str(isl.required)

        return "\n".join(" ".join(row) for row in cells)
