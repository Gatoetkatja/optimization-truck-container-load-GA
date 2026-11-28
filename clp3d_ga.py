"""
3D Container Loading Problem (3D-CLP) berbasis voxel grid + Algoritma Genetika.

Struktur modul:
  1. Dataset        : generate_dummy_dataset()
  2. Decoding       : decode()  (cepat, tervektorisasi)  /  decode_reference()  (kerangka asli)
  3. Evaluasi       : evaluate(), decode_and_evaluate()
  4. GA             : GAConfig, GeneticAlgorithm3DCLP
  5. Pelaporan      : print_solution(), validate_solution()
  6. Visualisasi    : plot_container_3d(), plot_convergence(),
                      animate_loading(), animate_evolution()
  7. CLI            : main()

Contoh:
    python clp3d_ga.py                      # jalankan GA + tampilkan plot
    python clp3d_ga.py --no-show            # simpan PNG saja (tanpa jendela)
    python clp3d_ga.py --generations 150 --pop-size 80 --seed 7
    python clp3d_ga.py --animate            # + GIF proses muat & evolusi GA
    python clp3d_ga.py --selftest           # uji decoder cepat vs kerangka referensi
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import numpy as np

# ============================================================================
# 1. DATASET
# ============================================================================

def generate_dummy_dataset(n_items: int = 22, seed: int = 42):
    """Bangkitkan kargo dummy + kontainer yang proporsional.

    Mengembalikan (items, container_dims, max_weight).
    Total volume kargo sengaja dibuat > volume kontainer dan total berat >
    W_max, sehingga GA memang harus memilih barang mana yang dimuat.
    """
    rng = np.random.default_rng(seed)

    # Dua barang contoh dari spesifikasi selalu disertakan.
    fixed = [
        dict(p=8, l=4, t=9, w=28, v=37),
        dict(p=12, l=13, t=17, w=50, v=7),
    ]
    items = []
    for i in range(n_items):
        if i < len(fixed):
            it = dict(fixed[i])
        else:
            p = int(rng.integers(4, 15))
            l = int(rng.integers(4, 14))
            t = int(rng.integers(4, 18))
            vol = p * l * t
            # Berat kira-kira sebanding volume (massa jenis bervariasi),
            # nilai sengaja tidak berkorelasi kuat dengan ukuran.
            w = int(np.clip(round(vol * rng.uniform(0.02, 0.09)), 3, 60))
            v = int(rng.integers(5, 61))
            it = dict(p=p, l=l, t=t, w=w, v=v)
        it["id"] = i
        items.append(it)

    container_dims = (36, 18, 20)  # (P, L, T) dalam satuan grid
    total_w = sum(it["w"] for it in items)
    max_weight = int(round(0.6 * total_w))
    return items, container_dims, max_weight


def effective_dims(item, r):
    """Dimensi efektif (p', l', t') setelah rotasi horizontal 90 derajat."""
    if r == 1:
        return item["l"], item["p"], item["t"]
    return item["p"], item["l"], item["t"]


# ============================================================================
# 2. DECODING (Bottom-Left-Back pada voxel grid)
# ============================================================================

def _first_feasible_position(M, p, l, t, support_ratio):
    """Cari (x, y, z) pertama dalam urutan z -> x -> y yang lolos hard constraint.

    Hasilnya identik dengan triple-loop pada kerangka referensi, tetapi
    seluruh kandidat posisi dicek sekaligus memakai summed-area table:
      - non-overlap : jumlah M pada balok (p, l, t) harus 0
      - support     : jumlah M pada alas (p, l) di lapis z-1 >= eta * p * l
    In-bounds otomatis terpenuhi karena hanya posisi valid yang dibangkitkan.
    """
    P, L, T = M.shape
    if p > P or l > L or t > T:
        return None

    # A[x, y, z] = jumlah M[:x, :y, z]  (integral 2D per lapis)
    A = np.zeros((P + 1, L + 1, T), dtype=np.int32)
    A[1:, 1:, :] = M.cumsum(0, dtype=np.int32).cumsum(1)
    # area[x, y, z] = jumlah sel terisi pada alas (p x l) di lapis z
    area = A[p:, l:, :] - A[:-p, l:, :] - A[p:, :-l, :] + A[:-p, :-l, :]

    # Integral sepanjang z -> jumlah sel terisi pada balok (p x l x t)
    C = np.zeros((area.shape[0], area.shape[1], T + 1), dtype=np.int32)
    C[:, :, 1:] = area.cumsum(2)
    ok = (C[:, :, t:] - C[:, :, :-t]) == 0          # shape (P-p+1, L-l+1, T-t+1)

    if T - t >= 1:                                   # z > 0 butuh penopang
        ok[:, :, 1:] &= area[:, :, : T - t] >= support_ratio * (p * l)

    flat = ok.transpose(2, 0, 1).ravel()             # urutan prioritas z, x, y
    k = int(flat.argmax())
    if not flat[k]:
        return None
    z, x, y = np.unravel_index(k, (ok.shape[2], ok.shape[0], ok.shape[1]))
    return int(x), int(y), int(z)


def decode(chromosome, items, container_dims, support_ratio=0.75):
    """Decode kromosom -> tata letak. Mengembalikan (s, placed_coords, M, rho_grid)."""
    P, L, T = container_dims
    N = len(items)
    M = np.zeros((P, L, T), dtype=np.int8)
    rho_grid = np.zeros((P, L, T), dtype=np.float32)
    s = np.zeros(N, dtype=np.int8)
    placed_coords = {}

    for idx in chromosome["order"]:
        idx = int(idx)
        item = items[idx]
        p_eff, l_eff, t_eff = effective_dims(item, chromosome["rot"][idx])
        pos = _first_feasible_position(M, p_eff, l_eff, t_eff, support_ratio)
        if pos is None:
            continue
        x, y, z = pos
        M[x:x + p_eff, y:y + l_eff, z:z + t_eff] = 1
        rho_grid[x:x + p_eff, y:y + l_eff, z:z + t_eff] = item["w"] / (p_eff * l_eff * t_eff)
        s[idx] = 1
        placed_coords[idx] = (x, y, z, p_eff, l_eff, t_eff)

    return s, placed_coords, M, rho_grid


def decode_reference(chromosome, items, container_dims, support_ratio=0.75):
    """Decoder triple-loop persis seperti kerangka pada spesifikasi (lambat).

    Disimpan sebagai acuan kebenaran untuk decode(); lihat run_selftest().
    """
    P, L, T = container_dims
    N = len(items)
    M = np.zeros((P, L, T), dtype=np.int8)
    rho_grid = np.zeros((P, L, T), dtype=np.float32)
    s = np.zeros(N, dtype=np.int8)
    placed_coords = {}

    for idx in chromosome["order"]:
        idx = int(idx)
        item = items[idx]
        p_eff, l_eff, t_eff = effective_dims(item, chromosome["rot"][idx])
        density = item["w"] / (p_eff * l_eff * t_eff)
        placed = False

        for z in range(T - t_eff + 1):
            if placed:
                break
            for x in range(P - p_eff + 1):
                if placed:
                    break
                for y in range(L - l_eff + 1):
                    if np.sum(M[x:x + p_eff, y:y + l_eff, z:z + t_eff]) == 0:
                        if z > 0:
                            support_area = np.sum(M[x:x + p_eff, y:y + l_eff, z - 1])
                            if support_area < support_ratio * (p_eff * l_eff):
                                continue
                        M[x:x + p_eff, y:y + l_eff, z:z + t_eff] = 1
                        rho_grid[x:x + p_eff, y:y + l_eff, z:z + t_eff] = density
                        s[idx] = 1
                        placed_coords[idx] = (x, y, z, p_eff, l_eff, t_eff)
                        placed = True
                        break

    return s, placed_coords, M, rho_grid


# ============================================================================
# 3. EVALUASI FITNESS
# ============================================================================

def evaluate(s, placed_coords, M, rho_grid, items, container_dims, max_weight,
             alpha=10.0, beta=5.0, epsilon=2.0):
    """Fitness = Value - P_weight - P_balance - P_vertical (beserta rinciannya)."""
    P, L, T = container_dims
    total_value = total_weight = moment_x = moment_y = 0.0

    for idx, (x, y, z, p_eff, l_eff, t_eff) in placed_coords.items():
        item = items[idx]
        total_value += item["v"]
        total_weight += item["w"]
        moment_x += item["w"] * ((x + p_eff / 2.0) - P / 2.0)
        moment_y += item["w"] * ((y + l_eff / 2.0) - L / 2.0)

    p_weight = alpha * max(0.0, total_weight - max_weight)

    if total_weight > 0:
        cog_dx = moment_x / total_weight
        cog_dy = moment_y / total_weight
    else:
        cog_dx = cog_dy = 0.0
    p_balance = beta * (abs(cog_dx) + abs(cog_dy))

    # Penalti hanya untuk sel lapis atas yang TERISI dan lebih padat dari sel di bawahnya.
    diff_rho = rho_grid[:, :, 1:] - rho_grid[:, :, :-1]
    valid_diff = np.where((M[:, :, 1:] == 1) & (diff_rho > 0), diff_rho, 0.0)
    p_vertical = epsilon * float(np.sum(valid_diff))

    return dict(
        fitness=total_value - p_weight - p_balance - p_vertical,
        value=total_value,
        weight=total_weight,
        p_weight=p_weight,
        p_balance=p_balance,
        p_vertical=p_vertical,
        cog_offset=(cog_dx, cog_dy),
        utilization=float(M.sum()) / (P * L * T),
        n_loaded=int(s.sum()),
    )


def decode_and_evaluate(chromosome, items, container_dims, max_weight,
                        alpha=10.0, beta=5.0, epsilon=2.0, support_ratio=0.75,
                        return_details=False):
    """Antarmuka sesuai kerangka spesifikasi: -> (fitness, s, placed_coords, M).

    Dengan return_details=True, elemen kelima berisi dict rincian penalti.
    """
    s, placed_coords, M, rho_grid = decode(chromosome, items, container_dims, support_ratio)
    info = evaluate(s, placed_coords, M, rho_grid, items, container_dims, max_weight,
                    alpha, beta, epsilon)
    if return_details:
        return info["fitness"], s, placed_coords, M, info
    return info["fitness"], s, placed_coords, M


# ============================================================================
# 4. ALGORITMA GENETIKA
# ============================================================================

@dataclass
class GAConfig:
    pop_size: int = 60
    generations: int = 100
    tournament_size: int = 3
    crossover_rate: float = 0.9
    swap_mutation_rate: float = 0.3      # peluang swap per individu (gen order)
    bitflip_mutation_rate: float = 0.05  # peluang flip per bit (gen rot)
    elitism: int = 2
    alpha: float = 10.0
    beta: float = 5.0
    epsilon: float = 2.0
    support_ratio: float = 0.75
    seed: int | None = 42
    log_every: int = 1


class GeneticAlgorithm3DCLP:
    """GA dengan kromosom dua bagian: order (permutasi) + rot (biner)."""

    def __init__(self, items, container_dims, max_weight, config: GAConfig | None = None):
        self.items = items
        self.container_dims = tuple(container_dims)
        self.max_weight = max_weight
        self.cfg = config or GAConfig()
        self.N = len(items)
        self.rng = np.random.default_rng(self.cfg.seed)
        self._cache = {}          # kromosom -> hasil evaluasi (decoder deterministik)
        self.history = []         # rincian individu terbaik per generasi
        self.n_evaluations = 0

    # ---------- kromosom ----------
    def _random_individual(self):
        return dict(order=self.rng.permutation(self.N),
                    rot=self.rng.integers(0, 2, size=self.N))

    def init_population(self):
        return [self._random_individual() for _ in range(self.cfg.pop_size)]

    # ---------- evaluasi ----------
    def evaluate(self, ind):
        key = (ind["order"].tobytes(), ind["rot"].tobytes())
        if key not in self._cache:
            c = self.cfg
            self._cache[key] = decode_and_evaluate(
                ind, self.items, self.container_dims, self.max_weight,
                c.alpha, c.beta, c.epsilon, c.support_ratio, return_details=True)
            self.n_evaluations += 1
        return self._cache[key]

    def fitness(self, ind):
        return self.evaluate(ind)[0]

    # ---------- seleksi ----------
    def tournament_select(self, population, fitnesses):
        contenders = self.rng.choice(len(population), size=self.cfg.tournament_size, replace=False)
        return population[max(contenders, key=lambda i: fitnesses[i])]

    # ---------- crossover ----------
    def order_crossover(self, p1, p2):
        """OX1: salin segmen p1, isi sisanya menurut urutan p2 mulai setelah segmen."""
        n = self.N
        a, b = sorted(self.rng.choice(n + 1, size=2, replace=False))
        child = np.full(n, -1, dtype=p1.dtype)
        child[a:b] = p1[a:b]
        used = np.zeros(n, dtype=bool)
        used[p1[a:b]] = True
        fill = [g for g in np.roll(p2, -b) if not used[g]]
        slots = [(b + k) % n for k in range(n) if not (a <= (b + k) % n < b)]
        child[slots] = fill
        return child

    def uniform_crossover(self, r1, r2):
        mask = self.rng.random(self.N) < 0.5
        return np.where(mask, r1, r2)

    def crossover(self, pa, pb):
        if self.rng.random() >= self.cfg.crossover_rate:
            return (dict(order=pa["order"].copy(), rot=pa["rot"].copy()),
                    dict(order=pb["order"].copy(), rot=pb["rot"].copy()))
        c1 = dict(order=self.order_crossover(pa["order"], pb["order"]),
                  rot=self.uniform_crossover(pa["rot"], pb["rot"]))
        c2 = dict(order=self.order_crossover(pb["order"], pa["order"]),
                  rot=self.uniform_crossover(pb["rot"], pa["rot"]))
        return c1, c2

    # ---------- mutasi ----------
    def mutate(self, ind):
        if self.rng.random() < self.cfg.swap_mutation_rate:          # swap mutation
            i, j = self.rng.choice(self.N, size=2, replace=False)
            ind["order"][[i, j]] = ind["order"][[j, i]]
        flips = self.rng.random(self.N) < self.cfg.bitflip_mutation_rate  # bit-flip
        ind["rot"] = np.where(flips, 1 - ind["rot"], ind["rot"])
        return ind

    # ---------- loop utama ----------
    def run(self, verbose=True):
        cfg = self.cfg
        population = self.init_population()
        best_ind, best_fit = None, -np.inf

        if verbose:
            print(f"{'Gen':>4} | {'BestFit':>9} | {'MeanFit':>9} | {'Value':>6} | {'Weight':>7} | "
                  f"{'P_weight':>8} | {'P_balance':>9} | {'P_vert':>7} | {'Util%':>6} | {'Muat':>5}")
            print("-" * 96)

        for gen in range(cfg.generations + 1):
            fitnesses = [self.fitness(ind) for ind in population]
            ranking = np.argsort(fitnesses)[::-1]
            if fitnesses[ranking[0]] > best_fit:
                best_fit = fitnesses[ranking[0]]
                best_ind = dict(order=population[ranking[0]]["order"].copy(),
                                rot=population[ranking[0]]["rot"].copy())

            best_eval = self.evaluate(population[ranking[0]])
            info = dict(best_eval[4])
            info.update(gen=gen, mean_fitness=float(np.mean(fitnesses)), placed=best_eval[2])
            self.history.append(info)

            if verbose and (gen % cfg.log_every == 0 or gen == cfg.generations):
                print(f"{gen:>4} | {info['fitness']:>9.3f} | {info['mean_fitness']:>9.3f} | "
                      f"{info['value']:>6.0f} | {info['weight']:>4.0f}/{self.max_weight:<3d}| "
                      f"{info['p_weight']:>8.2f} | {info['p_balance']:>9.3f} | "
                      f"{info['p_vertical']:>7.3f} | {100 * info['utilization']:>6.2f} | "
                      f"{info['n_loaded']:>2d}/{self.N}")

            if gen == cfg.generations:
                break

            # Elitism: individu terbaik disalin tanpa perubahan.
            next_pop = [dict(order=population[i]["order"].copy(), rot=population[i]["rot"].copy())
                        for i in ranking[:cfg.elitism]]
            while len(next_pop) < cfg.pop_size:
                pa = self.tournament_select(population, fitnesses)
                pb = self.tournament_select(population, fitnesses)
                for child in self.crossover(pa, pb):
                    if len(next_pop) < cfg.pop_size:
                        next_pop.append(self.mutate(child))
            population = next_pop

        return best_ind, self.evaluate(best_ind)


# ============================================================================
# 5. PELAPORAN & VALIDASI
# ============================================================================

def print_solution(items, container_dims, max_weight, result):
    fitness, s, placed, M, info = result
    P, L, T = container_dims
    print("\n" + "=" * 78)
    print("SOLUSI TERBAIK")
    print("=" * 78)
    print(f"Fitness            : {fitness:.3f}")
    print(f"Total nilai        : {info['value']:.0f}  (dari {sum(i['v'] for i in items)} tersedia)")
    print(f"Total berat        : {info['weight']:.0f} / {max_weight}"
          + ("   <-- MELEBIHI KAPASITAS" if info["weight"] > max_weight else ""))
    print(f"Penalti berat      : {info['p_weight']:.3f}")
    print(f"Penalti seimbang   : {info['p_balance']:.3f}   "
          f"(offset CoG x={info['cog_offset'][0]:+.2f}, y={info['cog_offset'][1]:+.2f} grid)")
    print(f"Penalti vertikal   : {info['p_vertical']:.3f}")
    print(f"Utilisasi ruang    : {100 * info['utilization']:.2f}%  ({int(M.sum())} / {P * L * T} voxel)")
    print(f"Barang dimuat      : {info['n_loaded']} / {len(items)}")

    print("\nBarang yang berhasil dimuat (urut z, x, y):")
    print(f"{'ID':>3} | {'(x, y, z)':^14} | {'p x l x t efektif':^18} | {'Rot':^3} | {'w':>3} | {'v':>3}")
    print("-" * 60)
    for idx in sorted(placed, key=lambda i: (placed[i][2], placed[i][0], placed[i][1])):
        x, y, z, pe, le, te = placed[idx]
        it = items[idx]
        rot = "Ya" if (pe, le) != (it["p"], it["l"]) else "-"
        print(f"{idx:>3} | ({x:>2}, {y:>2}, {z:>2})   | {pe:>4} x {le:>2} x {te:>2}      | {rot:^3} | "
              f"{it['w']:>3} | {it['v']:>3}")

    left = [i for i in range(len(items)) if s[i] == 0]
    if left:
        print("\nTidak termuat: " + ", ".join(
            f"#{i} ({items[i]['p']}x{items[i]['l']}x{items[i]['t']}, w={items[i]['w']}, v={items[i]['v']})"
            for i in left))


def validate_solution(placed, container_dims, support_ratio=0.75):
    """Periksa ulang hard constraint secara independen dari decoder.

    Mengembalikan daftar pelanggaran (kosong = solusi sah).
    """
    P, L, T = container_dims
    errors = []
    M = np.zeros((P, L, T), dtype=np.int32)
    for idx, (x, y, z, pe, le, te) in placed.items():
        if min(x, y, z) < 0 or x + pe > P or y + le > L or z + te > T:
            errors.append(f"#{idx} keluar batas kontainer")
        M[x:x + pe, y:y + le, z:z + te] += 1
    if M.max() > 1:
        errors.append(f"{int((M > 1).sum())} voxel ditempati lebih dari satu barang")
    for idx, (x, y, z, pe, le, te) in placed.items():
        if z > 0:
            support = int((M[x:x + pe, y:y + le, z - 1] > 0).sum())
            if support < support_ratio * pe * le:
                errors.append(f"#{idx} hanya ditopang {support}/{pe * le} sel")
    return errors


def run_selftest(n_trials=40, seed=0):
    """Bandingkan decode() (cepat) dengan decode_reference() (kerangka asli)."""
    rng = np.random.default_rng(seed)
    for trial in range(n_trials):
        items, _, _ = generate_dummy_dataset(n_items=int(rng.integers(10, 20)),
                                             seed=int(rng.integers(1e9)))
        dims = (int(rng.integers(14, 26)), int(rng.integers(13, 20)), int(rng.integers(17, 24)))
        ratio = float(rng.choice([0.5, 0.75, 1.0]))
        chrom = dict(order=rng.permutation(len(items)), rot=rng.integers(0, 2, len(items)))
        s1, c1, M1, r1 = decode(chrom, items, dims, ratio)
        s2, c2, M2, r2 = decode_reference(chrom, items, dims, ratio)
        assert c1 == c2 and np.array_equal(s1, s2), f"trial {trial}: penempatan berbeda"
        assert np.array_equal(M1, M2) and np.array_equal(r1, r2), f"trial {trial}: grid berbeda"
        assert not validate_solution(c1, dims, ratio), f"trial {trial}: constraint dilanggar"
    print(f"Selftest lolos: {n_trials} kromosom acak, decode() identik dengan kerangka referensi.")


# ============================================================================
# 6. VISUALISASI
# ============================================================================

# Warna mengikuti ID barang (bukan urutan muat), jadi barang yang sama selalu
# berwarna sama antar-run. Identitas juga dibawa label ID pada balok + legenda.
_LINE_COLORS = ["#2a78d6", "#eb6834"]


def _item_color(idx):
    import matplotlib
    cmap = matplotlib.colormaps["tab20" if idx % 40 < 20 else "tab20b"]
    return cmap((idx % 20) / 19.0)


_INK = "#1f1f1e"
_MUTED = "#6b6a63"
_GRID = "#e1e0d9"


def _box_faces(x, y, z, dx, dy, dz):
    v = np.array([[x, y, z], [x + dx, y, z], [x + dx, y + dy, z], [x, y + dy, z],
                  [x, y, z + dz], [x + dx, y, z + dz], [x + dx, y + dy, z + dz], [x, y + dy, z + dz]])
    return [v[[0, 1, 2, 3]], v[[4, 5, 6, 7]], v[[0, 1, 5, 4]],
            v[[2, 3, 7, 6]], v[[1, 2, 6, 5]], v[[0, 3, 7, 4]]]


def _painter_order(placed, cam):
    """Urutan gambar balok dari yang terjauh ke terdekat terhadap arah kamera.

    Balok B harus digambar sebelum A bila pada suatu sumbu B sepenuhnya berada di
    sisi jauh A (dan tidak di sisi dekat pada sumbu lain). Relasi ini diurutkan
    topologis; seri diputus dengan kedalaman titik pusat.
    """
    ids = list(placed)
    lo = {i: np.array(placed[i][:3], dtype=float) for i in ids}
    hi = {i: lo[i] + np.array(placed[i][3:], dtype=float) for i in ids}
    depth = {i: float(np.dot(cam, (lo[i] + hi[i]) / 2)) for i in ids}

    def behind(b, a):
        far = near = False
        for k in range(3):
            if cam[k] >= 0:
                far |= hi[b][k] <= lo[a][k]
                near |= lo[b][k] >= hi[a][k]
            else:
                far |= lo[b][k] >= hi[a][k]
                near |= hi[b][k] <= lo[a][k]
        return far and not near

    blockers = {a: {b for b in ids if b != a and behind(b, a)} for a in ids}
    order, remaining = [], set(ids)
    while remaining:
        ready = [i for i in remaining if not (blockers[i] & remaining)] or list(remaining)
        nxt = min(ready, key=lambda i: depth[i])
        order.append(nxt)
        remaining.remove(nxt)
    return order


_VIEW = (22, -58)   # (elev, azim) kamera


def _draw_scene(ax, container_dims, placed, highlight=None):
    """Gambar kerangka kontainer + balok pada `ax` (dipakai plot statis & animasi).

    highlight: ID barang yang baru ditempatkan (digaris tebal). Mengembalikan
    dict {id: Patch} untuk legenda.
    """
    from matplotlib.patches import Patch
    from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

    P, L, T = container_dims
    elev, azim = _VIEW
    ax.view_init(elev=elev, azim=azim)

    frame = _box_faces(0, 0, 0, P, L, T)
    edges = [[f[i], f[(i + 1) % 4]] for f in frame for i in range(4)]
    ax.add_collection3d(Line3DCollection(edges, colors=_INK, linewidths=1.2, zorder=0))

    # mplot3d tidak punya z-buffer, jadi urutan gambar diatur sendiri (painter's
    # algorithm): balok yang lebih jauh dari kamera digambar lebih dulu.
    ax.computed_zorder = False
    a, e = np.radians(azim), np.radians(elev)
    cam = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])

    handles = {}
    for rank, idx in enumerate(_painter_order(placed, cam)):
        x, y, z, pe, le, te = placed[idx]
        color = _item_color(idx)
        box = Poly3DCollection(_box_faces(x, y, z, pe, le, te), facecolors=color,
                               edgecolors=_INK, linewidths=2.4 if idx == highlight else 0.9)
        box.set_zorder(rank + 1)
        ax.add_collection3d(box)
        # Label di tengah sisi atas; tertutup otomatis oleh balok yang lebih dekat.
        ax.text(x + pe / 2, y + le / 2, z + te, str(idx), color=_INK, fontsize=8,
                ha="center", va="center", zorder=rank + 1.5,
                fontweight="bold" if idx == highlight else "normal",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
        handles[idx] = Patch(facecolor=color, edgecolor=_INK, linewidth=0.6,
                             label=f"#{idx}  {pe}x{le}x{te}  @({x},{y},{z})")

    ax.set_xlim(0, P), ax.set_ylim(0, L), ax.set_zlim(0, T)
    ax.set_box_aspect((P, L, T))
    ax.set_xlabel("x (panjang)", color=_MUTED)
    ax.set_ylabel("y (lebar)", color=_MUTED)
    ax.set_zlabel("z (tinggi)", color=_MUTED)
    ax.tick_params(colors=_MUTED, labelsize=8)
    for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
        axis.set_pane_color((1, 1, 1, 0))
        axis._axinfo["grid"]["color"] = _GRID
    return handles


def plot_container_3d(items, container_dims, placed, info=None, save_path=None, show=True):
    """Gambar kerangka kontainer + balok kargo (Poly3DCollection)."""
    import matplotlib.pyplot as plt

    P, L, T = container_dims
    fig = plt.figure(figsize=(13, 7.5))
    ax = fig.add_subplot(111, projection="3d")
    handles = _draw_scene(ax, container_dims, placed)

    fig.legend(handles=[handles[i] for i in sorted(handles)], title="ID  p'x l'x t'  @(x,y,z)",
               loc="center right", bbox_to_anchor=(0.995, 0.5), frameon=False,
               fontsize=8, title_fontsize=8)

    title = f"Muatan kontainer {P}x{L}x{T}: {len(placed)} dari {len(items)} barang"
    if info:
        title += (f"\nnilai {info['value']:.0f}, berat {info['weight']:.0f}, "
                  f"utilisasi {100 * info['utilization']:.1f}%, fitness {info['fitness']:.2f}")
    ax.set_title(title, color=_INK, fontsize=11)
    fig.subplots_adjust(left=0.0, right=0.84, bottom=0.02, top=0.93)
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


def _style_2d(ax):
    ax.grid(color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_MUTED, labelsize=8)


def animate_loading(items, container_dims, max_weight, chromosome, placed,
                    save_path="clp3d_proses_muat.gif", fps=1.25):
    """Animasi proses decoding: barang diproses satu per satu menurut gen `order`.

    Tiap frame = satu langkah decoder. Barang yang baru masuk digaris tebal;
    barang yang tidak muat dilewati dan dicatat pada judul.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    P, L, T = container_dims
    order = [int(i) for i in chromosome["order"]]
    fig = plt.figure(figsize=(9.5, 6.4), dpi=80)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.0, right=1.0, bottom=0.0, top=0.9)

    def draw(step):
        ax.cla()
        if step == 0:
            _draw_scene(ax, container_dims, {})
            ax.set_title(f"Kontainer kosong {P}x{L}x{T}\n{len(order)} barang menunggu",
                         color=_INK, fontsize=11)
            return
        k = min(step, len(order))
        current = order[k - 1]
        shown = {i: placed[i] for i in order[:k] if i in placed}
        skipped = [i for i in order[:k] if i not in placed]
        done = step > len(order)
        _draw_scene(ax, container_dims, shown, highlight=None if done else current)

        it = items[current]
        value = sum(items[i]["v"] for i in shown)
        weight = sum(items[i]["w"] for i in shown)
        util = 100 * sum(c[3] * c[4] * c[5] for c in shown.values()) / (P * L * T)
        if done:
            line1 = f"Selesai: {len(shown)} dari {len(order)} barang dimuat"
        elif current in placed:
            x, y, z, pe, le, te = placed[current]
            rot = ", dirotasi" if (pe, le) != (it["p"], it["l"]) else ""
            line1 = f"Langkah {k}/{len(order)}: barang #{current} ({pe}x{le}x{te}{rot}) masuk di ({x}, {y}, {z})"
        else:
            line1 = (f"Langkah {k}/{len(order)}: barang #{current} "
                     f"({it['p']}x{it['l']}x{it['t']}) tidak muat, dilewati")
        line2 = (f"nilai {value}, berat {weight}/{max_weight}, utilisasi {util:.1f}%, "
                 f"dilewati {len(skipped)}")
        ax.set_title(line1 + "\n" + line2, color=_INK, fontsize=11)

    n_frames = len(order) + 1 + 4        # + kontainer kosong + tahan frame akhir
    anim = FuncAnimation(fig, draw, frames=n_frames, interval=1000 / fps)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return save_path


def animate_evolution(items, container_dims, history,
                      save_path="clp3d_evolusi.gif", fps=1.0):
    """Animasi evolusi GA: tata letak individu terbaik + kurva fitness.

    Satu frame untuk setiap generasi yang memperbaiki fitness terbaik.
    """
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    P, L, T = container_dims
    gens = np.array([h["gen"] for h in history])
    best = np.array([h["fitness"] for h in history])
    mean = np.array([h["mean_fitness"] for h in history])
    keys = [0] + [g for g in range(1, len(history)) if best[g] > best[g - 1] + 1e-9]
    frames = keys + [keys[-1]] * 3       # tahan solusi akhir

    fig = plt.figure(figsize=(13, 6), dpi=80)
    ax3d = fig.add_axes([0.0, 0.0, 0.6, 0.9], projection="3d")
    axc = fig.add_axes([0.66, 0.16, 0.31, 0.62])
    pad = 0.05 * (best.max() - mean.min())

    def draw(g):
        h = history[g]
        ax3d.cla()
        _draw_scene(ax3d, container_dims, h["placed"])
        ax3d.set_title(
            f"Generasi {h['gen']}: individu terbaik, {h['n_loaded']} dari {len(items)} barang\n"
            f"nilai {h['value']:.0f}, berat {h['weight']:.0f}, utilisasi {100 * h['utilization']:.1f}%",
            color=_INK, fontsize=11)

        axc.cla()
        axc.plot(gens[:g + 1], best[:g + 1], color=_LINE_COLORS[0], linewidth=2, label="Terbaik")
        axc.plot(gens[:g + 1], mean[:g + 1], color=_LINE_COLORS[1], linewidth=2,
                 label="Rata-rata populasi")
        axc.plot([gens[g]], [best[g]], "o", color=_LINE_COLORS[0], markersize=7,
                 markeredgecolor="white", markeredgewidth=1.5)
        axc.set_xlim(0, gens[-1])
        axc.set_ylim(mean.min() - pad, best.max() + pad)
        axc.set_xlabel("Generasi", color=_MUTED)
        axc.set_title(f"Fitness terbaik {best[g]:.2f}\n"
                      f"penalti: berat {h['p_weight']:.1f}, seimbang {h['p_balance']:.1f}, "
                      f"vertikal {h['p_vertical']:.1f}", color=_INK, fontsize=10, loc="left")
        _style_2d(axc)
        axc.legend(frameon=False, loc="lower right", fontsize=8)

    anim = FuncAnimation(fig, draw, frames=frames, interval=1000 / fps)
    anim.save(save_path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return save_path


def plot_convergence(history, save_path=None, show=True):
    """Kurva fitness terbaik dan rata-rata populasi per generasi."""
    import matplotlib.pyplot as plt

    gens = [h["gen"] for h in history]
    best = [h["fitness"] for h in history]
    mean = [h["mean_fitness"] for h in history]

    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(gens, best, color=_LINE_COLORS[0], linewidth=2, label="Terbaik")
    ax.plot(gens, mean, color=_LINE_COLORS[1], linewidth=2, label="Rata-rata populasi")
    ax.annotate(f"{best[-1]:.1f}", (gens[-1], best[-1]), xytext=(6, 0),
                textcoords="offset points", va="center", color=_INK, fontsize=9)
    ax.set_xlabel("Generasi", color=_MUTED)
    ax.set_ylabel("Fitness", color=_MUTED)
    ax.set_title("Konvergensi Algoritma Genetika", color=_INK, fontsize=11, loc="left")
    ax.grid(color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_GRID)
    ax.tick_params(colors=_MUTED)
    ax.margins(x=0.06)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=150)
    if show:
        plt.show()
    return fig


# ============================================================================
# 7. CLI
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description="3D-CLP voxel grid + Algoritma Genetika")
    ap.add_argument("--n-items", type=int, default=22)
    ap.add_argument("--pop-size", type=int, default=60)
    ap.add_argument("--generations", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42, help="seed GA")
    ap.add_argument("--data-seed", type=int, default=42, help="seed dataset dummy")
    ap.add_argument("--alpha", type=float, default=10.0)
    ap.add_argument("--beta", type=float, default=5.0)
    ap.add_argument("--epsilon", type=float, default=2.0)
    ap.add_argument("--support-ratio", type=float, default=0.75)
    ap.add_argument("--log-every", type=int, default=1)
    ap.add_argument("--no-show", action="store_true", help="jangan buka jendela plot")
    ap.add_argument("--out-prefix", default="clp3d", help="awalan nama file PNG")
    ap.add_argument("--animate", action="store_true",
                    help="buat GIF proses muat dan evolusi GA")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        run_selftest()
        return

    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    items, dims, w_max = generate_dummy_dataset(args.n_items, args.data_seed)
    P, L, T = dims
    print(f"Kontainer (P, L, T) = {dims}, volume {P * L * T} voxel, W_max = {w_max}")
    print(f"Kargo: {len(items)} barang, total volume {sum(i['p'] * i['l'] * i['t'] for i in items)}, "
          f"total berat {sum(i['w'] for i in items)}, total nilai {sum(i['v'] for i in items)}")
    print(f"{'ID':>3} | {'p':>3} {'l':>3} {'t':>3} | {'w':>3} | {'v':>3}")
    for it in items:
        print(f"{it['id']:>3} | {it['p']:>3} {it['l']:>3} {it['t']:>3} | {it['w']:>3} | {it['v']:>3}")
    print()

    cfg = GAConfig(pop_size=args.pop_size, generations=args.generations, seed=args.seed,
                   alpha=args.alpha, beta=args.beta, epsilon=args.epsilon,
                   support_ratio=args.support_ratio, log_every=args.log_every)
    ga = GeneticAlgorithm3DCLP(items, dims, w_max, cfg)

    t0 = time.perf_counter()
    best, result = ga.run(verbose=True)
    elapsed = time.perf_counter() - t0

    print_solution(items, dims, w_max, result)
    print(f"\nKromosom terbaik  order = {best['order'].tolist()}")
    print(f"                  rot   = {best['rot'].tolist()}")
    print(f"Waktu: {elapsed:.1f} s, {ga.n_evaluations} evaluasi unik")

    errors = validate_solution(result[2], dims, cfg.support_ratio)
    print("Validasi hard constraint: " + ("LOLOS" if not errors else "GAGAL -> " + "; ".join(errors)))

    plot_convergence(ga.history, f"{args.out_prefix}_konvergensi.png", show=not args.no_show)
    plot_container_3d(items, dims, result[2], result[4], f"{args.out_prefix}_muatan.png",
                      show=not args.no_show)
    print(f"Gambar disimpan: {args.out_prefix}_muatan.png, {args.out_prefix}_konvergensi.png")

    if args.animate:
        f1 = animate_loading(items, dims, w_max, best, result[2], f"{args.out_prefix}_proses_muat.gif")
        f2 = animate_evolution(items, dims, ga.history, f"{args.out_prefix}_evolusi.gif")
        print(f"Animasi disimpan: {f1}, {f2}")


if __name__ == "__main__":
    main()
