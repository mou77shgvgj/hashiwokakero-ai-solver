import importlib.util
from pathlib import Path
import random
import sys
import time
import tkinter as tk
from tkinter import messagebox, ttk


def _load_mod(names: list[str]):
    base = Path(__file__).resolve().parent
    for name in names:
        path = base / name
        if path.exists():
            spec = importlib.util.spec_from_file_location(path.stem.replace(".", "_"), path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not find any of: {names}")


puzzle_mod = _load_mod(["puzzle.py", "puzzile.py"])
sys.modules.setdefault("puzzle", puzzle_mod)

bt_mod = _load_mod(["backtracking_solver.py", "backtracking_solver.py.py"])
ga_mod = _load_mod(["genetic_algorithm.py"])
ma_mod = _load_mod(["memetic.py"])

HashiGrid = puzzle_mod.HashiGrid
Bridge = puzzle_mod.Bridge
HashiBacktrackingSolver = bt_mod.HashiBacktrackingSolver
solve_genetic = ga_mod.solve_genetic
solve_memetic = ma_mod.solve_memetic

SAMPLES = {
    "4x4 Valid Grid": (
        4, 4,
        {
            (0, 0): 2, (0, 3): 2,
            (2, 0): 3, (2, 3): 3,
            (3, 0): 1, (3, 3): 1,
        },
    ),
    "5x5 Valid Grid": (
        5, 5,
        {
            (0, 0): 2, (0, 2): 4, (0, 4): 2,
            (2, 0): 3, (2, 2): 5, (2, 4): 2,
            (4, 0): 1, (4, 2): 3, (4, 4): 1,
        },
    ),
    "6x6 Valid Grid": (
        6, 6,
        {
            (0, 0): 2, (0, 2): 4, (0, 5): 2,
            (1, 3): 2,
            (2, 0): 3, (2, 2): 4, (2, 4): 3, (2, 5): 2,
            (3, 1): 2, (3, 4): 2,
            (4, 0): 2, (4, 2): 3, (4, 5): 3,
            (5, 0): 1, (5, 2): 2, (5, 5): 2,
        },
    ),
    "7x7 Project Sample": (
        7, 7,
        {
            (0, 0): 2, (0, 1): 3, (0, 3): 4, (0, 5): 2,
            (1, 6): 2,
            (2, 0): 1, (2, 1): 1, (2, 4): 1, (2, 5): 3, (2, 6): 3,
            (3, 0): 2, (3, 3): 8, (3, 5): 5, (3, 6): 2,
            (4, 0): 3, (4, 2): 3, (4, 6): 1,
            (5, 2): 2, (5, 5): 3, (5, 6): 4,
            (6, 0): 3, (6, 3): 3, (6, 4): 1, (6, 6): 2,
        },
    ),
}


def generate_random_hashi(rows: int, cols: int) -> dict[tuple[int, int], int]:
    for _ in range(80):
        target = max(4, min((rows * cols) // 2, int(rows * cols * 0.42)))
        coords = [(random.randrange(rows), random.randrange(cols))]
        used = set(coords)
        edges: list[tuple[tuple[int, int], tuple[int, int], int]] = []

        for _ in range(target * 6):
            if len(coords) >= target:
                break
            u = random.choice(coords)
            dirs = [(0, 1), (0, -1), (1, 0), (-1, 0)]
            random.shuffle(dirs)
            for dr, dc in dirs:
                dist = random.randint(1, max(rows, cols) - 1)
                v = (u[0] + dr * dist, u[1] + dc * dist)
                if not (0 <= v[0] < rows and 0 <= v[1] < cols) or v in used:
                    continue
                if any(abs(v[0] - x[0]) + abs(v[1] - x[1]) == 1 for x in used):
                    continue
                r1, r2 = min(u[0], v[0]), max(u[0], v[0])
                c1, c2 = min(u[1], v[1]), max(u[1], v[1])
                blocked = False
                for ir, ic in used:
                    if r1 == r2 == ir and c1 < ic < c2:
                        blocked = True
                        break
                    if c1 == c2 == ic and r1 < ir < r2:
                        blocked = True
                        break
                if blocked:
                    continue
                for a, b, _ in edges:
                    ar1, ar2 = min(a[0], b[0]), max(a[0], b[0])
                    ac1, ac2 = min(a[1], b[1]), max(a[1], b[1])
                    if r1 == r2 and ac1 == ac2 and ac1 in range(c1 + 1, c2) and r1 in range(ar1 + 1, ar2):
                        blocked = True
                        break
                    if c1 == c2 and ar1 == ar2 and ar1 in range(r1 + 1, r2) and c1 in range(ac1 + 1, ac2):
                        blocked = True
                        break
                if blocked:
                    continue
                used.add(v)
                coords.append(v)
                edges.append((u, v, random.choice([1, 2])))
                break

        if len(coords) < 3:
            continue

        grid = HashiGrid(rows, cols, [(r, c, 1) for r, c in coords])
        cands = grid.possible_bridges()
        cand_map = {(min(u, v), max(u, v)): idx for idx, (u, v, _) in enumerate(cands)}
        counts = [0] * len(cands)
        valid_edges = True
        for u_pos, v_pos, cnt in edges:
            uid, vid = grid.pos_to_id[u_pos], grid.pos_to_id[v_pos]
            key = (min(uid, vid), max(uid, vid))
            if key not in cand_map:
                valid_edges = False
                break
            counts[cand_map[key]] = cnt
        if not valid_edges:
            continue

        bridges = [Bridge(u, v, cnt) for (u, v, _), cnt in zip(cands, counts) if cnt > 0]
        deg = grid.current_degrees(bridges)
        if any(deg[i] == 0 or deg[i] > 8 for i in deg):
            continue
        islands = {grid.islands[i].pos: deg[i] for i in deg}
        check_grid = HashiGrid(rows, cols, [(r, c, v) for (r, c), v in islands.items()])
        ok, _ = check_grid.validate_bridges(bridges, require_exact=True)
        if ok:
            return islands

    return dict(SAMPLES["4x4 Valid Grid"][2])


class HashiApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Hashiwokakero Solver - AI Project")
        self.root.geometry("1040x650")
        self.root.configure(bg="#f4f6f9")

        self.rows = 4
        self.cols = 4
        self.islands: dict[tuple[int, int], int] = dict(SAMPLES["4x4 Valid Grid"][2])
        self.bridges: list[Bridge] = []
        self._geom_cache = (0.0, 0.0, 1.0)

        self._make_widgets()
        self._sync_dims()
        self._redraw()

    def _lock_text(self, widget):
        widget.bind("<Key>", lambda _e: "break")
        widget.bind("<<Paste>>", lambda _e: "break")
        widget.bind("<<Cut>>", lambda _e: "break")

    def _make_widgets(self):
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TLabelframe", background="#ffffff", padding=7)
        style.configure("TLabelframe.Label", background="#ffffff", font=("Arial", 9, "bold"))
        style.configure("TFrame", background="#f4f6f9")
        style.configure("TLabel", background="#ffffff", font=("Arial", 9))
        style.configure("TRadiobutton", background="#ffffff", font=("Arial", 9))

        side = ttk.Frame(self.root, width=305)
        side.pack(side=tk.LEFT, fill=tk.Y, padx=(10, 5), pady=10)

        g_box = ttk.LabelFrame(side, text="1. Grid Dimensions & Islands")
        g_box.pack(fill="x", pady=(0, 6))

        self.sample_var = tk.StringVar(value="4x4 Valid Grid")
        sample_cb = ttk.Combobox(
            g_box, textvariable=self.sample_var, values=list(SAMPLES.keys()), state="readonly"
        )
        sample_cb.pack(fill="x", pady=(0, 5))
        sample_cb.bind("<<ComboboxSelected>>", lambda _e: self._load_sample())

        dim_row = tk.Frame(g_box, bg="#ffffff")
        dim_row.pack(fill="x", pady=(0, 5))
        ttk.Label(dim_row, text="Rows:").pack(side=tk.LEFT)
        self.rows_ent = tk.Entry(dim_row, width=4)
        self.rows_ent.pack(side=tk.LEFT, padx=(2, 8))
        ttk.Label(dim_row, text="Cols:").pack(side=tk.LEFT)
        self.cols_ent = tk.Entry(dim_row, width=4)
        self.cols_ent.pack(side=tk.LEFT, padx=(2, 8))
        tk.Button(dim_row, text="Set Size", bg="#e9ecef", relief="flat", padx=6, command=self._set_size).pack(side=tk.RIGHT)

        isl_row = tk.Frame(g_box, bg="#ffffff")
        isl_row.pack(fill="x", pady=(0, 5))
        ttk.Label(isl_row, text="R:").pack(side=tk.LEFT)
        self.r_ent = tk.Entry(isl_row, width=3)
        self.r_ent.pack(side=tk.LEFT, padx=(2, 4))
        ttk.Label(isl_row, text="C:").pack(side=tk.LEFT)
        self.c_ent = tk.Entry(isl_row, width=3)
        self.c_ent.pack(side=tk.LEFT, padx=(2, 4))
        ttk.Label(isl_row, text="Val:").pack(side=tk.LEFT)
        self.v_ent = tk.Entry(isl_row, width=3)
        self.v_ent.pack(side=tk.LEFT, padx=(2, 6))
        tk.Button(isl_row, text="Set Island", bg="#198754", fg="white", relief="flat", padx=6, command=self._set_island).pack(side=tk.RIGHT)

        btn_row = tk.Frame(g_box, bg="#ffffff")
        btn_row.pack(fill="x", pady=(0, 4))
        tk.Button(btn_row, text="Reload Preset", bg="#e9ecef", relief="flat", command=self._load_sample).pack(side=tk.LEFT, fill="x", expand=True, padx=(0, 3))
        tk.Button(btn_row, text="Clear Islands", bg="#f8d7da", relief="flat", command=self._clear_islands).pack(side=tk.RIGHT, fill="x", expand=True, padx=(3, 0))

        tk.Button(
            g_box, text="Random Grid (Solvable)", bg="#6f42c1", fg="white", font=("Arial", 9, "bold"),
            relief="flat", pady=3, command=self._generate_random_grid
        ).pack(fill="x")

        a_box = ttk.LabelFrame(side, text="2. Algorithm & Parameters")
        a_box.pack(fill="x", pady=(0, 6))

        self.algo = tk.StringVar(value="Backtracking")
        for opt in ("Backtracking", "Genetic Algorithm (GA)", "Memetic Algorithm (MA)"):
            ttk.Radiobutton(a_box, text=opt, variable=self.algo, value=opt, command=self._toggle_params).pack(anchor="w")

        params = tk.Frame(a_box, bg="#ffffff")
        params.pack(fill="x", pady=(5, 5))

        self.pop_var = tk.StringVar(value="60")
        self.gen_var = tk.StringVar(value="300")
        self.mut_var = tk.StringVar(value="0.05")
        self.ls_var = tk.StringVar(value="20")

        self.pop_cb = self._add_dropdown(params, "Pop Size:", self.pop_var, ["30", "60", "100", "150"], 0)
        self.gen_cb = self._add_dropdown(params, "Generations:", self.gen_var, ["150", "300", "500", "800"], 1)
        self.mut_cb = self._add_dropdown(params, "Mutation Rate:", self.mut_var, ["0.02", "0.05", "0.10", "0.15"], 2)
        self.ls_cb = self._add_dropdown(params, "Local Steps (MA):", self.ls_var, ["10", "20", "30", "50"], 3)

        tk.Button(
            a_box, text="Solve Puzzle", bg="#0d6efd", fg="white", font=("Arial", 9, "bold"),
            relief="flat", pady=5, command=self._solve
        ).pack(fill="x", pady=(2, 4))
        tk.Button(a_box, text="Clear Bridges", bg="#e9ecef", relief="flat", pady=3, command=self._clear_bridges).pack(fill="x")

        r_box = ttk.LabelFrame(side, text="3. Execution Result")
        r_box.pack(fill="both", expand=True)

        self.info = tk.Text(
            r_box, width=32, height=7, font=("Consolas", 9), bg="#f8f9fa", relief="flat", state="disabled"
        )
        self._lock_text(self.info)
        self.info.pack(fill="both", expand=True)

        right = tk.Frame(self.root, bg="#ffffff", highlightbackground="#dee2e6", highlightthickness=1)
        right.pack(side=tk.RIGHT, fill="both", expand=True, padx=(5, 10), pady=10)

        top_bar = tk.Frame(right, bg="#f8f9fa", padx=10, pady=6)
        top_bar.pack(fill="x")
        self.header_lbl = tk.Label(top_bar, text="", bg="#f8f9fa", fg="#212529", font=("Arial", 10, "bold"))
        self.header_lbl.pack(side=tk.LEFT)

        leg_lbl = tk.Label(
            top_bar,
            text="Click cell: +1 (Right: -1) | Green = Exact | Red = Over",
            bg="#f8f9fa", fg="#555", font=("Arial", 8),
        )
        leg_lbl.pack(side=tk.RIGHT)

        self.canvas = tk.Canvas(right, bg="#ffffff", highlightthickness=0)
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<Configure>", lambda _e: self._redraw())
        self.canvas.bind("<Button-1>", self._on_left_click)
        self.canvas.bind("<Button-3>", self._on_right_click)
        self.canvas.bind("<Button-2>", self._on_right_click)

        self._update_header()
        self._toggle_params()

    def _sync_dims(self):
        self.rows_ent.delete(0, tk.END)
        self.rows_ent.insert(0, str(self.rows))
        self.cols_ent.delete(0, tk.END)
        self.cols_ent.insert(0, str(self.cols))

    def _add_dropdown(self, parent, label, var, values, row):
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", pady=2)
        cb = ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=7)
        cb.grid(row=row, column=1, sticky="e", padx=4, pady=2)
        return cb

    def _toggle_params(self):
        choice = self.algo.get()
        evo_state = "readonly" if choice != "Backtracking" else "disabled"
        for cb in (self.pop_cb, self.gen_cb, self.mut_cb):
            cb.configure(state=evo_state)
        self.ls_cb.configure(state="readonly" if choice == "Memetic Algorithm (MA)" else "disabled")

    def _write_info(self, text: str):
        self.info.configure(state="normal")
        self.info.delete("1.0", tk.END)
        self.info.insert(tk.END, text)
        self.info.configure(state="disabled")

    def _update_header(self, extra: str = ""):
        base = f"Grid: {self.rows}x{self.cols} | Islands: {len(self.islands)}"
        self.header_lbl.configure(text=f"{base} | {extra}" if extra else base)

    def _set_size(self):
        try:
            r = int(self.rows_ent.get().strip())
            c = int(self.cols_ent.get().strip())
            if not (1 <= r <= 20 and 1 <= c <= 20):
                raise ValueError("Rows and Cols must be between 1 and 20.")
        except ValueError as exc:
            messagebox.showerror("Invalid Size", str(exc))
            return
        self.rows, self.cols = r, c
        self.islands = {(ir, ic): v for (ir, ic), v in self.islands.items() if ir < r and ic < c}
        self.bridges = []
        self._write_info("")
        self._update_header("Size updated")
        self._redraw()

    def _generate_random_grid(self):
        try:
            r = int(self.rows_ent.get().strip())
            c = int(self.cols_ent.get().strip())
            if not (3 <= r <= 15 and 3 <= c <= 15):
                raise ValueError("For random grid, Rows and Cols must be between 3 and 15.")
        except ValueError as exc:
            messagebox.showerror("Invalid Size", str(exc))
            return
        self.rows, self.cols = r, c
        self.islands = generate_random_hashi(r, c)
        self.bridges = []
        self._write_info("")
        self._update_header("Random solvable grid")
        self._redraw()

    def _set_island(self):
        try:
            r = int(self.r_ent.get().strip())
            c = int(self.c_ent.get().strip())
            v = int(self.v_ent.get().strip())
            if not (0 <= r < self.rows and 0 <= c < self.cols):
                raise ValueError(f"Row must be 0..{self.rows-1} and Col 0..{self.cols-1}.")
            if not (0 <= v <= 8):
                raise ValueError("Value must be between 0 and 8.")
        except ValueError as exc:
            messagebox.showerror("Invalid Island", str(exc))
            return
        if v == 0:
            self.islands.pop((r, c), None)
        else:
            self.islands[(r, c)] = v
        self.bridges = []
        self._update_header(f"({r},{c}) = {v}")
        self._redraw()

    def _clear_islands(self):
        self.islands = {}
        self.bridges = []
        self._write_info("")
        self._update_header("Islands cleared")
        self._redraw()

    def _load_sample(self):
        name = self.sample_var.get()
        r, c, isl = SAMPLES[name]
        self.rows, self.cols = r, c
        self.islands = dict(isl)
        self.bridges = []
        self._sync_dims()
        self._write_info("")
        self._update_header(name)
        self._redraw()

    def _clear_bridges(self):
        self.bridges = []
        self._write_info("")
        self._update_header("Bridges cleared")
        self._redraw()

    def _geom(self):
        w = max(self.canvas.winfo_width(), 220)
        h = max(self.canvas.winfo_height(), 220)
        pad = 42
        cell = min((w - 2 * pad) / max(self.cols, 1), (h - 2 * pad) / max(self.rows, 1))
        ox = (w - cell * self.cols) / 2
        oy = (h - cell * self.rows) / 2
        self._geom_cache = (ox, oy, cell)
        return ox, oy, cell

    def _cell_at(self, x: float, y: float):
        ox, oy, cell = self._geom_cache
        if cell <= 0:
            return None
        c = int((x - ox) // cell)
        r = int((y - oy) // cell)
        return (r, c) if (0 <= r < self.rows and 0 <= c < self.cols) else None

    def _on_left_click(self, event):
        cell = self._cell_at(event.x, event.y)
        if cell is None:
            return
        cur = self.islands.get(cell, 0)
        nxt = 0 if cur >= 8 else cur + 1
        if nxt == 0:
            self.islands.pop(cell, None)
        else:
            self.islands[cell] = nxt
        self.bridges = []
        self._update_header(f"Cell {cell} = {nxt}")
        self._redraw()

    def _on_right_click(self, event):
        cell = self._cell_at(event.x, event.y)
        if cell is None:
            return
        cur = self.islands.get(cell, 0)
        if cur <= 1:
            self.islands.pop(cell, None)
            nxt = 0
        else:
            nxt = cur - 1
            self.islands[cell] = nxt
        self.bridges = []
        self._update_header(f"Cell {cell} = {nxt}")
        self._redraw()

    def _solve(self):
        items = [(r, c, v) for (r, c), v in sorted(self.islands.items()) if v > 0]
        if not items:
            messagebox.showwarning("Empty Grid", "Add at least one island first.")
            return
        grid = HashiGrid(self.rows, self.cols, items)
        choice = self.algo.get()
        t0 = time.perf_counter()

        try:
            if choice == "Backtracking":
                mat = [[0] * self.cols for _ in range(self.rows)]
                for (r, c), v in self.islands.items():
                    if v > 0:
                        mat[r][c] = v
                solver = HashiBacktrackingSolver(self.rows, self.cols, mat)
                sol = solver.solve()
                dt = time.perf_counter() - t0
                if sol:
                    self.bridges = [Bridge(u, v, cnt) for (u, v), cnt in sol.items()]
                    ok, _ = grid.validate_bridges(self.bridges, require_exact=True)
                    text = (
                        f"Algorithm : Backtracking\n"
                        f"Solved    : {ok}\n"
                        f"Steps     : {solver.nodes_visited}\n"
                        f"Bridges   : {len(self.bridges)}\n"
                        f"Time      : {dt:.4f} s"
                    )
                    self._update_header(f"Solved={ok} ({dt:.3f}s)")
                else:
                    self.bridges = []
                    text = (
                        f"Algorithm : Backtracking\n"
                        f"Solved    : False\n"
                        f"Steps     : {solver.nodes_visited}\n"
                        f"Time      : {dt:.4f} s"
                    )
                    self._update_header("Solved=False")
            else:
                pop = int(self.pop_var.get())
                gens = int(self.gen_var.get())
                mut = float(self.mut_var.get())
                if choice == "Genetic Algorithm (GA)":
                    res = solve_genetic(grid, population_size=pop, generations=gens, mutation_rate=mut, seed=42)
                else:
                    ls = int(self.ls_var.get())
                    res = solve_memetic(
                        grid, population_size=pop, generations=gens, mutation_rate=mut, local_search_steps=ls, seed=42
                    )
                dt = time.perf_counter() - t0
                self.bridges = res.bridges
                text = (
                    f"Algorithm   : {choice}\n"
                    f"Solved      : {res.solved}\n"
                    f"Generations : {res.generations}\n"
                    f"Cost        : {res.cost}\n"
                    f"Fitness     : {res.fitness}\n"
                    f"Time        : {dt:.4f} s"
                )
                self._update_header(f"Solved={res.solved} | Cost={res.cost} ({dt:.3f}s)")
        except Exception as exc:
            messagebox.showerror("Solver Error", str(exc))
            return

        self._write_info(text)
        self._redraw()

    def _redraw(self):
        self.canvas.delete("all")
        ox, oy, cell = self._geom()

        for c in range(self.cols):
            self.canvas.create_text(ox + (c + 0.5) * cell, oy - 14, text=str(c), fill="#6c757d", font=("Arial", 9, "bold"))

        for r in range(self.rows):
            self.canvas.create_text(ox - 14, oy + (r + 0.5) * cell, text=str(r), fill="#6c757d", font=("Arial", 9, "bold"))
            for c in range(self.cols):
                x0, y0 = ox + c * cell, oy + r * cell
                self.canvas.create_rectangle(x0, y0, x0 + cell, y0 + cell, outline="#dee2e6", fill="#ffffff")

        ordered = [(r, c, v) for (r, c), v in sorted(self.islands.items()) if v > 0]
        pos = {i: (r, c) for i, (r, c, _) in enumerate(ordered)}
        deg = {i: 0 for i in pos}
        gap = max(3.5, cell * 0.08)

        for b in self.bridges:
            if b.u not in pos or b.v not in pos:
                continue
            deg[b.u] += b.count
            deg[b.v] += b.count
            r1, c1 = pos[b.u]
            r2, c2 = pos[b.v]
            x1, y1 = ox + (c1 + 0.5) * cell, oy + (r1 + 0.5) * cell
            x2, y2 = ox + (c2 + 0.5) * cell, oy + (r2 + 0.5) * cell

            if b.count == 1:
                self.canvas.create_line(x1, y1, x2, y2, width=2.5, fill="#0d6efd")
            elif r1 == r2:
                self.canvas.create_line(x1, y1 - gap, x2, y2 - gap, width=2, fill="#0d6efd")
                self.canvas.create_line(x1, y1 + gap, x2, y2 + gap, width=2, fill="#0d6efd")
            else:
                self.canvas.create_line(x1 - gap, y1, x2 - gap, y2, width=2, fill="#0d6efd")
                self.canvas.create_line(x1 + gap, y1, x2 + gap, y2, width=2, fill="#0d6efd")

        rad = max(11.0, cell * 0.32)
        for i, (r, c, req) in enumerate(ordered):
            cx, cy = ox + (c + 0.5) * cell, oy + (r + 0.5) * cell
            color = "#d1e7dd" if deg[i] == req else ("#f8d7da" if deg[i] > req else "#ffffff")
            border = "#198754" if deg[i] == req else ("#dc3545" if deg[i] > req else "#212529")
            self.canvas.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, fill=color, outline=border, width=2)
            self.canvas.create_text(cx, cy, text=str(req), font=("Arial", max(9, int(rad * 0.8)), "bold"), fill="#212529")


if __name__ == "__main__":
    root = tk.Tk()
    HashiApp(root)
    root.mainloop()