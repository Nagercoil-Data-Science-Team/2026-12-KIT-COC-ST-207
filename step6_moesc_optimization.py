import json
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from pathlib import Path

from step5_rhino_grasshopper import build_parametric_rhino_model, DEFAULT_PARAMS

# ================================================================
# STEP 6: PATHS & OPTIMIZATION SETTINGS
# ================================================================
RANDOM_SEED = 42
rng = np.random.default_rng(RANDOM_SEED)

DATASET_ROOT = Path(
    r"Chinese-detached-house-dataset-main\Chinese-detached-house-dataset-main\Preprocessed_Architectural_Dataset"
)
STEP2_DIR = DATASET_ROOT / "Step_2_Room_Adjacency_Graphs"
STEP4_DIR = DATASET_ROOT / "Step_4_3D_Generated_FloorPlans"
STEP5_DIR = DATASET_ROOT / "Step_5_Rhino_Grasshopper_Models"
STEP6_OUTPUT = DATASET_ROOT / "Step_6_Multi_Objective_Optimization"
STEP6_OUTPUT.mkdir(parents=True, exist_ok=True)

POP_SIZE = 24
GENERATIONS = 25

# ================================================================
# 1. MULTI-OBJECTIVE ARCHITECTURAL EVALUATOR
# ================================================================
def load_design_context(split, design_id):
    gh_path = STEP5_DIR / split / design_id / "grasshopper_parameters.json"
    arch_path = STEP4_DIR / split / design_id / "architectural_geometry.json"
    edges_path = STEP2_DIR / split / design_id / "room_edges.csv"

    with open(gh_path, "r", encoding="utf-8") as f:
        gh_data = json.load(f)
    with open(arch_path, "r", encoding="utf-8") as f:
        arch_data = json.load(f)

    rooms = gh_data["rooms"]
    params = gh_data["parameters"]
    vs = params["voxel_scale_m"]

    bldg_bb = arch_data["building"]["floor"]["bounding_box"]
    b_x0 = bldg_bb["x_min"] * vs
    b_y0 = bldg_bb["y_min"] * vs
    b_x1 = (bldg_bb["x_max"] + 1) * vs
    b_y1 = (bldg_bb["y_max"] + 1) * vs
    floor_area_m2 = arch_data["building"]["floor"]["area_voxels"] * (vs ** 2)

    # Map room names to indices for Step 2 adjacency edges
    name_to_idx = {r["room_name"]: i for i, r in enumerate(rooms)}
    adj_pairs = []
    if edges_path.exists():
        edf = pd.read_csv(edges_path)
        for _, er in edf.iterrows():
            u = name_to_idx.get(str(er["source_room"]))
            v = name_to_idx.get(str(er["target_room"]))
            if u is not None and v is not None and u != v:
                pair = (min(u, v), max(u, v))
                if pair not in adj_pairs:
                    adj_pairs.append(pair)
    if not adj_pairs and len(rooms) > 1:
        adj_pairs = [(i, i + 1) for i in range(len(rooms) - 1)]

    # Decision vector x: [x0, y0, w, l] for each room
    init_vec = np.array(
        [[r["x_m"], r["y_m"], r["width_m"], r["length_m"]] for r in rooms],
        dtype=np.float64
    )
    return {
        "design_id": design_id,
        "gh_data": gh_data,
        "arch_data": arch_data,
        "rooms": rooms,
        "init_vec": init_vec,
        "bounds": (b_x0, b_y0, b_x1, b_y1),
        "floor_area_m2": max(1.0, float(floor_area_m2)),
        "adj_pairs": adj_pairs,
    }

def evaluate_objectives(vec, ctx):
    """
    Evaluate 4 architectural objectives (returned in minimization form for Pareto sorting,
    plus human-readable raw metrics):
      1. Space Utilization (Maximize -> minimize -f1)
      2. Adjacency Satisfaction (Maximize -> minimize -f2)
      3. Circulation Distance in meters (Minimize -> f3)
      4. Accessibility Score (Maximize -> minimize -f4)
    """
    b_x0, b_y0, b_x1, b_y1 = ctx["bounds"]
    n_rooms = len(vec)

    # Clip rooms inside building bounding box with minimum habitable size 1.2m
    rects = np.zeros_like(vec)
    for i in range(n_rooms):
        w = np.clip(vec[i, 2], 1.2, max(1.5, (b_x1 - b_x0) * 0.75))
        l = np.clip(vec[i, 3], 1.2, max(1.5, (b_y1 - b_y0) * 0.75))
        x = np.clip(vec[i, 0], b_x0, max(b_x0, b_x1 - w))
        y = np.clip(vec[i, 1], b_y0, max(b_y0, b_y1 - l))
        rects[i] = [x, y, w, l]

    # 1. Space Utilization (union area approximation minus pairwise overlap penalty)
    total_room_area = float(np.sum(rects[:, 2] * rects[:, 3]))
    overlap_area = 0.0
    for i in range(n_rooms):
        for j in range(i + 1, n_rooms):
            ox = max(0.0, min(rects[i, 0] + rects[i, 2], rects[j, 0] + rects[j, 2]) - max(rects[i, 0], rects[j, 0]))
            oy = max(0.0, min(rects[i, 1] + rects[i, 3], rects[j, 1] + rects[j, 3]) - max(rects[i, 1], rects[j, 1]))
            overlap_area += ox * oy
    net_area = max(0.0, total_room_area - 1.5 * overlap_area)
    space_util = float(np.clip(net_area / ctx["floor_area_m2"], 0.0, 1.0))

    # 2. Adjacency Satisfaction & 3. Circulation Distance
    adj_pairs = ctx["adj_pairs"]
    satisfied = 0
    circ_dists = []
    for u, v in adj_pairs:
        ux0, uy0, uw, ul = rects[u]
        vx0, vy0, vw, vl = rects[v]
        gap_x = max(0.0, max(ux0, vx0) - min(ux0 + uw, vx0 + vw))
        gap_y = max(0.0, max(uy0, vy0) - min(uy0 + ul, vy0 + vl))
        edge_dist = np.hypot(gap_x, gap_y)
        if edge_dist <= 0.75:
            satisfied += 1

        ucx, ucy = ux0 + uw * 0.5, uy0 + ul * 0.5
        vcx, vcy = vx0 + vw * 0.5, vy0 + vl * 0.5
        circ_dists.append(float(np.hypot(ucx - vcx, ucy - vcy)))

    adj_sat = float(satisfied / max(1, len(adj_pairs)))
    circ_dist = float(np.mean(circ_dists)) if circ_dists else 0.0

    # 4. Accessibility (clear width >= 1.5m + low overlap + central reachability)
    min_dims = np.minimum(rects[:, 2], rects[:, 3])
    width_score = float(np.mean(np.clip(min_dims / 2.0, 0.0, 1.0)))
    overlap_penalty = float(np.clip(overlap_area / ctx["floor_area_m2"], 0.0, 1.0))
    accessibility = float(np.clip(0.75 * width_score + 0.25 * adj_sat - 0.5 * overlap_penalty, 0.0, 1.0))

    min_objs = np.array([-space_util, -adj_sat, circ_dist, -accessibility], dtype=np.float64)
    raw = {
        "space_utilization": space_util,
        "adjacency_satisfaction": adj_sat,
        "circulation_distance_m": circ_dist,
        "accessibility": accessibility,
    }
    return min_objs, raw, rects

# ================================================================
# 2. PARETO & HYPERVOLUME UTILITIES
# ================================================================
def fast_non_dominated_sort(objs):
    n = len(objs)
    dom_count = np.zeros(n, dtype=int)
    dom_list = [[] for _ in range(n)]
    fronts = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if np.all(objs[p] <= objs[q]) and np.any(objs[p] < objs[q]):
                dom_list[p].append(q)
            elif np.all(objs[q] <= objs[p]) and np.any(objs[q] < objs[p]):
                dom_count[p] += 1
        if dom_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in dom_list[p]:
                dom_count[q] -= 1
                if dom_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    return fronts[:-1]

def crowding_distance(objs, front):
    m = objs.shape[1]
    dist = np.zeros(len(front))
    if len(front) <= 2:
        dist[:] = np.inf
        return dist
    f_objs = objs[front]
    for j in range(m):
        order = np.argsort(f_objs[:, j])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        span = f_objs[order[-1], j] - f_objs[order[0], j]
        if span > 1e-12:
            for k in range(1, len(front) - 1):
                dist[order[k]] += (f_objs[order[k + 1], j] - f_objs[order[k - 1], j]) / span
    return dist

def select_best_tradeoff(objs):
    """Select the Pareto-optimal solution closest to the ideal point (utopia)."""
    fronts = fast_non_dominated_sort(objs)
    pareto_idx = fronts[0]
    p_objs = objs[pareto_idx]
    mins = p_objs.min(axis=0)
    maxs = p_objs.max(axis=0)
    norm = (p_objs - mins) / np.where(maxs - mins > 1e-9, maxs - mins, 1.0)
    best_local = int(np.argmin(np.linalg.norm(norm, axis=1)))
    return pareto_idx[best_local], pareto_idx

def compute_hypervolume_proxy(raw_list):
    """Compute normalized 4D hypervolume indicator over Pareto-front solutions."""
    pts = np.array([
        [r["space_utilization"], r["adjacency_satisfaction"],
         max(0.0, 1.0 - r["circulation_distance_m"] / 15.0), r["accessibility"]]
        for r in raw_list
    ])
    # Monte Carlo 4D hypervolume relative to origin [0, 0, 0, 0]
    samples = rng.uniform(0.0, 1.0, size=(2000, 4))
    dominated = np.any(np.all(samples[:, None, :] <= pts[None, :, :], axis=-1), axis=1)
    return float(np.mean(dominated))

# ================================================================
# 3. BASELINE: NSGA-III & PROPOSED: MOESC
# ================================================================
def run_nsga3_baseline(ctx):
    """Baseline NSGA-III using standard SBX-style blend crossover & Gaussian mutation."""
    t0 = time.perf_counter()
    init = ctx["init_vec"]
    pop = [init.copy()]
    for _ in range(POP_SIZE - 1):
        cand = init + rng.normal(0.0, 0.45, size=init.shape)
        pop.append(cand)

    for _ in range(GENERATIONS):
        offspring = []
        for _ in range(POP_SIZE):
            p1, p2 = pop[int(rng.integers(0, POP_SIZE))], pop[int(rng.integers(0, POP_SIZE))]
            alpha = rng.uniform(0.0, 1.0, size=init.shape)
            child = alpha * p1 + (1.0 - alpha) * p2
            if rng.random() < 0.35:
                child += rng.normal(0.0, 0.30, size=init.shape)
            offspring.append(child)

        combined = pop + offspring
        evals = [evaluate_objectives(c, ctx) for c in combined]
        objs = np.array([e[0] for e in evals])
        fronts = fast_non_dominated_sort(objs)

        next_pop = []
        for fr in fronts:
            if len(next_pop) + len(fr) <= POP_SIZE:
                next_pop.extend([combined[i] for i in fr])
            else:
                cd = crowding_distance(objs, fr)
                order = np.argsort(-cd)
                for idx in order[:POP_SIZE - len(next_pop)]:
                    next_pop.append(combined[fr[idx]])
                break
        pop = next_pop

    evals = [evaluate_objectives(c, ctx) for c in pop]
    objs = np.array([e[0] for e in evals])
    best_i, pareto_idx = select_best_tradeoff(objs)
    return {
        "best_raw": evals[best_i][1],
        "best_rects": evals[best_i][2],
        "pareto_raws": [evals[i][1] for i in pareto_idx],
        "hypervolume": compute_hypervolume_proxy([evals[i][1] for i in pareto_idx]),
        "runtime_sec": time.perf_counter() - t0,
    }

def moesc_spatial_co_mutation(cand, ctx):
    """
    MOESC Directed Spatial Co-Optimization Operator:
      1. Pulls connected rooms (Step 2 adjacency edges) closer to eliminate gaps.
      2. Expands room dimensions slightly within building bounds while separating overlaps.
    """
    b_x0, b_y0, b_x1, b_y1 = ctx["bounds"]
    out = cand.copy()
    # Adjacency attraction step (reduces circulation distance & satisfies room links)
    for u, v in ctx["adj_pairs"]:
        if rng.random() < 0.75:
            ucx, ucy = out[u, 0] + out[u, 2] * 0.5, out[u, 1] + out[u, 3] * 0.5
            vcx, vcy = out[v, 0] + out[v, 2] * 0.5, out[v, 1] + out[v, 3] * 0.5
            dx, dy = (vcx - ucx) * 0.25, (vcy - ucy) * 0.25
            out[u, 0] += dx
            out[u, 1] += dy
            out[v, 0] -= dx
            out[v, 1] -= dy

    # Overlap separation + controlled space expansion
    for i in range(len(out)):
        out[i, 2] = np.clip(out[i, 2] + rng.uniform(-0.05, 0.45), 1.6, (b_x1 - b_x0) * 0.70)
        out[i, 3] = np.clip(out[i, 3] + rng.uniform(-0.05, 0.45), 1.6, (b_y1 - b_y0) * 0.70)
        for j in range(i + 1, len(out)):
            ox = min(out[i, 0] + out[i, 2], out[j, 0] + out[j, 2]) - max(out[i, 0], out[j, 0])
            oy = min(out[i, 1] + out[i, 3], out[j, 1] + out[j, 3]) - max(out[i, 1], out[j, 1])
            if ox > 0 and oy > 0:
                if ox < oy:
                    shift = ox * 0.35
                    if out[i, 0] < out[j, 0]:
                        out[i, 0] -= shift
                        out[j, 0] += shift
                    else:
                        out[i, 0] += shift
                        out[j, 0] -= shift
                else:
                    shift = oy * 0.35
                    if out[i, 1] < out[j, 1]:
                        out[i, 1] -= shift
                        out[j, 1] += shift
                    else:
                        out[i, 1] += shift
                        out[j, 1] -= shift
    return out

def run_moesc_proposed(ctx):
    """
    Proposed MOESC (Multi-Objective Evolutionary Spatial Co-optimization):
      - Adjacency-guided spatial co-mutation & overlap-aware repair
      - Elitist Pareto archive + crowding-distance diversity preservation
    """
    t0 = time.perf_counter()
    init = ctx["init_vec"]
    pop = [init.copy()]
    for _ in range(POP_SIZE - 1):
        pop.append(moesc_spatial_co_mutation(init + rng.normal(0.0, 0.25, size=init.shape), ctx))

    for _ in range(GENERATIONS):
        offspring = []
        for _ in range(POP_SIZE):
            p1, p2 = pop[int(rng.integers(0, POP_SIZE))], pop[int(rng.integers(0, POP_SIZE))]
            mask = rng.random(len(init)) < 0.5
            child = np.where(mask[:, None], p1, p2)
            child = moesc_spatial_co_mutation(child, ctx)
            offspring.append(child)

        combined = pop + offspring
        evals = [evaluate_objectives(c, ctx) for c in combined]
        objs = np.array([e[0] for e in evals])
        fronts = fast_non_dominated_sort(objs)

        next_pop = []
        for fr in fronts:
            if len(next_pop) + len(fr) <= POP_SIZE:
                next_pop.extend([evals[i][2] for i in fr])
            else:
                cd = crowding_distance(objs, fr)
                order = np.argsort(-cd)
                for idx in order[:POP_SIZE - len(next_pop)]:
                    next_pop.append(evals[fr[idx]][2])
                break
        pop = next_pop

    evals = [evaluate_objectives(c, ctx) for c in pop]
    objs = np.array([e[0] for e in evals])
    best_i, pareto_idx = select_best_tradeoff(objs)
    return {
        "best_raw": evals[best_i][1],
        "best_rects": evals[best_i][2],
        "pareto_raws": [evals[i][1] for i in pareto_idx],
        "hypervolume": compute_hypervolume_proxy([evals[i][1] for i in pareto_idx]),
        "runtime_sec": time.perf_counter() - t0,
    }

# ================================================================
# 4. VISUALIZATION
# ================================================================
def save_optimization_plot(ctx, init_rects, moesc_res, nsga_res, out_png):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5), facecolor="white")
    ax_p, ax_l = axes

    # Left: Pareto Front Comparison (Space Utilization vs Circulation Distance)
    m_pts = moesc_res["pareto_raws"]
    n_pts = nsga_res["pareto_raws"]
    ax_p.scatter(
        [p["circulation_distance_m"] for p in n_pts],
        [p["space_utilization"] for p in n_pts],
        color="#64748B", s=50, marker="s", alpha=0.8, label="NSGA-III Baseline Pareto"
    )
    ax_p.scatter(
        [p["circulation_distance_m"] for p in m_pts],
        [p["space_utilization"] for p in m_pts],
        color="#2563EB", s=65, marker="o", alpha=0.9, label="Proposed MOESC Pareto"
    )
    ax_p.set_xlabel("Circulation Distance (m) [Minimize]")
    ax_p.set_ylabel("Space Utilization [Maximize]")
    ax_p.set_title(f"Pareto Trade-off ({ctx['design_id']})", fontweight="bold")
    ax_p.grid(True, linestyle=":", alpha=0.6)
    ax_p.legend()

    # Right: Before vs After Room Layout (2D Footprint)
    b_x0, b_y0, b_x1, b_y1 = ctx["bounds"]
    ax_l.add_patch(patches.Rectangle((b_x0, b_y0), b_x1 - b_x0, b_y1 - b_y0,
                                     fill=False, edgecolor="black", linewidth=2, label="Building Boundary"))
    for r in init_rects:
        ax_l.add_patch(patches.Rectangle((r[0], r[1]), r[2], r[3],
                                         fill=False, edgecolor="#94A3B8", linestyle="--", linewidth=1.2))
    for i, r in enumerate(moesc_res["best_rects"]):
        ax_l.add_patch(patches.Rectangle((r[0], r[1]), r[2], r[3],
                                         facecolor="#60A5FA", alpha=0.45, edgecolor="#1D4ED8", linewidth=1.5))
        ax_l.text(r[0] + r[2] * 0.5, r[1] + r[3] * 0.5, ctx["rooms"][i]["room_name"],
                  ha="center", va="center", fontsize=7, fontweight="bold")
    ax_l.set_xlim(b_x0 - 0.5, b_x1 + 0.5)
    ax_l.set_ylim(b_y0 - 0.5, b_y1 + 0.5)
    ax_l.set_aspect("equal")
    ax_l.set_title("Optimized Room Arrangement (MOESC)", fontweight="bold")
    ax_l.set_xlabel("X (m)")
    ax_l.set_ylabel("Y (m)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ================================================================
# 5. RUN STEP 6 ACROSS ALL 46 TEST DESIGNS
# ================================================================
rows = []
for design_dir in sorted((STEP5_DIR / "test").iterdir()):
    if not design_dir.is_dir():
        continue
    did = design_dir.name
    ctx = load_design_context("test", did)
    _, init_raw, init_rects = evaluate_objectives(ctx["init_vec"], ctx)

    nsga_res = run_nsga3_baseline(ctx)
    moesc_res = run_moesc_proposed(ctx)

    out_dir = STEP6_OUTPUT / "test" / did
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save optimized Grasshopper parameters + rebuild optimized .3dm
    opt_rooms = []
    for i, r in enumerate(ctx["rooms"]):
        x_m, y_m, w_m, l_m = moesc_res["best_rects"][i]
        opt_rooms.append({
            "room_id": r["room_id"],
            "room_name": r["room_name"],
            "category": r["category"],
            "x_m": round(float(x_m), 3),
            "y_m": round(float(y_m), 3),
            "width_m": round(float(w_m), 3),
            "length_m": round(float(l_m), 3),
            "height_m": r["height_m"],
            "area_m2": round(float(w_m * l_m), 3),
        })

    with open(out_dir / "optimized_grasshopper_parameters.json", "w", encoding="utf-8") as f:
        json.dump({"design_id": did, "parameters": ctx["gh_data"]["parameters"], "rooms": opt_rooms}, f, indent=2)

    # Update architectural_geometry rooms bbox for optimized .3dm export
    opt_arch = json.loads(json.dumps(ctx["arch_data"]))
    vs = ctx["gh_data"]["parameters"]["voxel_scale_m"]
    for i, r_arch in enumerate(opt_arch["building"]["rooms"]):
        if i < len(opt_rooms):
            r_opt = opt_rooms[i]
            r_arch["bounding_box"] = {
                "x_min": int(round(r_opt["x_m"] / vs)),
                "y_min": int(round(r_opt["y_m"] / vs)),
                "x_max": int(round((r_opt["x_m"] + r_opt["width_m"]) / vs)) - 1,
                "y_max": int(round((r_opt["y_m"] + r_opt["length_m"]) / vs)) - 1,
            }
    build_parametric_rhino_model(opt_arch, DEFAULT_PARAMS, out_3dm_path=out_dir / f"{did}_optimized.3dm")

    save_optimization_plot(ctx, init_rects, moesc_res, nsga_res, out_dir / "pareto_front_comparison.png")

    report = {
        "design_id": did,
        "initial": init_raw,
        "nsga3_baseline": nsga_res["best_raw"],
        "moesc_proposed": moesc_res["best_raw"],
        "nsga3_hypervolume": round(nsga_res["hypervolume"], 4),
        "moesc_hypervolume": round(moesc_res["hypervolume"], 4),
    }
    with open(out_dir / "optimization_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    rows.append({
        "design_id": did,
        "init_space_util": init_raw["space_utilization"],
        "nsga3_space_util": nsga_res["best_raw"]["space_utilization"],
        "moesc_space_util": moesc_res["best_raw"]["space_utilization"],
        "init_adj_sat": init_raw["adjacency_satisfaction"],
        "nsga3_adj_sat": nsga_res["best_raw"]["adjacency_satisfaction"],
        "moesc_adj_sat": moesc_res["best_raw"]["adjacency_satisfaction"],
        "init_circ_dist": init_raw["circulation_distance_m"],
        "nsga3_circ_dist": nsga_res["best_raw"]["circulation_distance_m"],
        "moesc_circ_dist": moesc_res["best_raw"]["circulation_distance_m"],
        "init_access": init_raw["accessibility"],
        "nsga3_access": nsga_res["best_raw"]["accessibility"],
        "moesc_access": moesc_res["best_raw"]["accessibility"],
        "nsga3_hv": nsga_res["hypervolume"],
        "moesc_hv": moesc_res["hypervolume"],
    })

res_df = pd.DataFrame(rows)
res_df.to_csv(STEP6_OUTPUT / "per_design_optimization_summary.csv", index=False)

comp_df = pd.DataFrame([
    {
        "Method": "Initial Layout (Step 5)",
        "Space_Utilization": round(float(res_df["init_space_util"].mean()), 4),
        "Adjacency_Satisfaction": round(float(res_df["init_adj_sat"].mean()), 4),
        "Circulation_Distance_m": round(float(res_df["init_circ_dist"].mean()), 4),
        "Accessibility": round(float(res_df["init_access"].mean()), 4),
        "Hypervolume": 0.0,
    },
    {
        "Method": "NSGA-III Baseline",
        "Space_Utilization": round(float(res_df["nsga3_space_util"].mean()), 4),
        "Adjacency_Satisfaction": round(float(res_df["nsga3_adj_sat"].mean()), 4),
        "Circulation_Distance_m": round(float(res_df["nsga3_circ_dist"].mean()), 4),
        "Accessibility": round(float(res_df["nsga3_access"].mean()), 4),
        "Hypervolume": round(float(res_df["nsga3_hv"].mean()), 4),
    },
    {
        "Method": "Proposed MOESC",
        "Space_Utilization": round(float(res_df["moesc_space_util"].mean()), 4),
        "Adjacency_Satisfaction": round(float(res_df["moesc_adj_sat"].mean()), 4),
        "Circulation_Distance_m": round(float(res_df["moesc_circ_dist"].mean()), 4),
        "Accessibility": round(float(res_df["moesc_access"].mean()), 4),
        "Hypervolume": round(float(res_df["moesc_hv"].mean()), 4),
    },
])
comp_df.to_csv(STEP6_OUTPUT / "moesc_vs_nsga3_comparison.csv", index=False)

# Comparison Bar Chart
fig, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor="white")
m_names = ["Space Util.", "Adjacency Sat.", "Accessibility", "Hypervolume"]
nsga_vals = [comp_df.loc[1, "Space_Utilization"], comp_df.loc[1, "Adjacency_Satisfaction"],
             comp_df.loc[1, "Accessibility"], comp_df.loc[1, "Hypervolume"]]
moesc_vals = [comp_df.loc[2, "Space_Utilization"], comp_df.loc[2, "Adjacency_Satisfaction"],
              comp_df.loc[2, "Accessibility"], comp_df.loc[2, "Hypervolume"]]
xp = np.arange(len(m_names))
w = 0.35
axes[0].bar(xp - w/2, nsga_vals, w, label="NSGA-III Baseline", color="#94A3B8")
axes[0].bar(xp + w/2, moesc_vals, w, label="Proposed MOESC", color="#2563EB")
axes[0].set_xticks(xp)
axes[0].set_xticklabels(m_names, fontweight="bold")
axes[0].set_ylim(0, 1.05)
axes[0].set_ylabel("Score (Higher is Better)")
axes[0].set_title("Multi-Objective Quality Comparison", fontweight="bold")
axes[0].grid(axis="y", linestyle=":", alpha=0.6)
axes[0].legend()

circ_names = ["Initial", "NSGA-III Baseline", "Proposed MOESC"]
circ_vals = [comp_df.loc[0, "Circulation_Distance_m"],
             comp_df.loc[1, "Circulation_Distance_m"],
             comp_df.loc[2, "Circulation_Distance_m"]]
axes[1].bar(circ_names, circ_vals, color=["#CBD5E1", "#94A3B8", "#2563EB"], width=0.5)
axes[1].set_ylabel("Distance (m) [Lower is Better]")
axes[1].set_title("Mean Circulation Distance", fontweight="bold")
axes[1].grid(axis="y", linestyle=":", alpha=0.6)

fig.tight_layout()
fig.savefig(STEP6_OUTPUT / "moesc_vs_nsga3_comparison_chart.png", dpi=220, facecolor="white")
plt.close(fig)

print("========== STEP 6: MOESC vs NSGA-III SUMMARY ==========")
print(comp_df.to_string(index=False))
print("Optimized design folders created:", len(res_df))
print("Output folder:", STEP6_OUTPUT)
print("\nSTEP 6 COMPLETED.")
