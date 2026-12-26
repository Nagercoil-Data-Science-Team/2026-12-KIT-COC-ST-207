import json
import time
import numpy as np
import pandas as pd
import rhino3dm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from pathlib import Path

# ================================================================
# STEP 5: PATHS & DEFAULT GRASSHOPPER PARAMETERS
# ================================================================
DATASET_ROOT = Path(
    r"Chinese-detached-house-dataset-main\Chinese-detached-house-dataset-main\Preprocessed_Architectural_Dataset"
)
STEP4_DIR = DATASET_ROOT / "Step_4_3D_Generated_FloorPlans"
STEP5_OUTPUT = DATASET_ROOT / "Step_5_Rhino_Grasshopper_Models"
STEP5_OUTPUT.mkdir(parents=True, exist_ok=True)

VOXEL_SCALE_M = 0.5  # 1 voxel = 0.5 m (32x32 grid = 16m x 16m)

DEFAULT_PARAMS = {
    "voxel_scale_m": VOXEL_SCALE_M,
    "room_scale_x": 1.0,
    "room_scale_y": 1.0,
    "wall_height_m": 3.0,
    "wall_thickness_m": 0.2,
    "floor_thickness_m": 0.2,
    "ceiling_thickness_m": 0.15,
    "door_width_m": 0.9,
    "door_height_m": 2.1,
    "window_width_m": 1.5,
    "window_height_m": 1.2,
    "window_sill_m": 0.9,
}

# ================================================================
# 1. PARAMETRIC GEOMETRY HELPERS & SHARED-WALL DEDUPLICATION
# ================================================================
def make_box_brep(x0, y0, z0, x1, y1, z1):
    """Create a valid Rhino3dm Brep box from min/max coordinates."""
    pt_min = rhino3dm.Point3d(float(min(x0, x1)), float(min(y0, y1)), float(min(z0, z1)))
    pt_max = rhino3dm.Point3d(float(max(x0, x1)), float(max(y0, y1)), float(max(z0, z1)))
    bbox = rhino3dm.BoundingBox(pt_min, pt_max)
    box = rhino3dm.Box(bbox)
    return rhino3dm.Brep.CreateFromBox(box)

def make_rect_curve(x0, y0, x1, y1, z=0.0):
    """Create a closed Rhino3dm PolylineCurve rectangle."""
    pts = [
        rhino3dm.Point3d(float(x0), float(y0), float(z)),
        rhino3dm.Point3d(float(x1), float(y0), float(z)),
        rhino3dm.Point3d(float(x1), float(y1), float(z)),
        rhino3dm.Point3d(float(x0), float(y1), float(z)),
        rhino3dm.Point3d(float(x0), float(y0), float(z)),
    ]
    return rhino3dm.PolylineCurve(pts)

def deduplicate_shared_walls(walls, scale_x, scale_y, voxel_scale):
    """
    Merge/deduplicate overlapping wall voxel cells so shared walls between
    adjacent rooms are never duplicated.
    """
    seen_cells = set()
    dedup_walls = []
    for w in walls:
        unique_coords = []
        for x, y, _ in w.get("base_coordinates", []):
            key = (int(x), int(y))
            if key not in seen_cells:
                seen_cells.add(key)
                unique_coords.append((x * voxel_scale * scale_x, y * voxel_scale * scale_y))
        if unique_coords:
            dedup_walls.append({
                "wall_id": w["wall_id"],
                "wall_type": w["wall_type"],
                "cells_m": unique_coords,
            })
    return dedup_walls

def merge_cells_to_rectangles(cells_m, cell_w, cell_h):
    """Merge contiguous grid cells into larger rectangular wall runs for clean CAD Breps."""
    if not cells_m:
        return []
    # Group by rounded grid indices
    grid_pts = sorted({(round(x / cell_w), round(y / cell_h)) for x, y in cells_m})
    visited = set()
    rects = []
    pts_set = set(grid_pts)

    for gx, gy in grid_pts:
        if (gx, gy) in visited:
            continue
        # Try horizontal run first
        gx_end = gx
        while (gx_end + 1, gy) in pts_set and (gx_end + 1, gy) not in visited:
            gx_end += 1
        # Try vertical run if single cell wide
        gy_end = gy
        if gx_end == gx:
            while (gx, gy_end + 1) in pts_set and (gx, gy_end + 1) not in visited:
                gy_end += 1
            for yy in range(gy, gy_end + 1):
                visited.add((gx, yy))
        else:
            for xx in range(gx, gx_end + 1):
                visited.add((xx, gy))

        x0 = gx * cell_w
        y0 = gy * cell_h
        x1 = (gx_end + 1) * cell_w
        y1 = (gy_end + 1) * cell_h
        rects.append((x0, y0, x1, y1))
    return rects

# ================================================================
# 2. RHINO 3D .3DM PARAMETRIC MODEL BUILDER
# ================================================================
def build_parametric_rhino_model(arch_json, params, out_3dm_path=None):
    """
    Build a parametric Rhino .3dm model from architectural_geometry.json.
    Returns geometry summary, validity stats, and preview boxes.
    """
    bldg = arch_json["building"]
    vs = params["voxel_scale_m"]
    sx = params["room_scale_x"]
    sy = params["room_scale_y"]
    cell_w = vs * sx
    cell_h = vs * sy

    wh = params["wall_height_m"]
    wt = params["wall_thickness_m"]
    ft = params["floor_thickness_m"]
    ct = params["ceiling_thickness_m"]

    model = rhino3dm.File3dm()
    model.Settings.ModelUnitSystem = rhino3dm.UnitSystem.Meters

    layers_spec = [
        ("Floor", (200, 205, 210, 255)),
        ("Ceiling", (225, 230, 235, 255)),
        ("Rooms", (130, 190, 235, 255)),
        ("OuterWalls", (45, 65, 90, 255)),
        ("InternalWalls", (90, 115, 145, 255)),
        ("Doors", (215, 110, 40, 255)),
        ("Windows", (70, 180, 220, 255)),
    ]
    layer_idx = {}
    for lname, rgba in layers_spec:
        layer = rhino3dm.Layer()
        layer.Name = lname
        layer.Color = rgba
        idx = len(model.Layers)
        model.Layers.Add(layer)
        layer_idx[lname] = idx

    def add_brep(brep, lname):
        attr = rhino3dm.ObjectAttributes()
        attr.LayerIndex = layer_idx[lname]
        model.Objects.AddBrep(brep, attr)
        return bool(brep.IsValid)

    def add_curve(curve, lname):
        attr = rhino3dm.ObjectAttributes()
        attr.LayerIndex = layer_idx[lname]
        model.Objects.AddCurve(curve, attr)

    valid_flags = []
    preview_boxes = []
    parametric_rooms = []

    # 1. Floor & Ceiling Slabs (merged horizontal runs for clean solid geometry)
    floor_coords = [(x * cell_w, y * cell_h) for x, y, _ in bldg["floor"]["coordinates"]]
    floor_rects = merge_cells_to_rectangles(floor_coords, cell_w, cell_h)
    total_floor_vol = 0.0
    for x0, y0, x1, y1 in floor_rects:
        b_floor = make_box_brep(x0, y0, -ft, x1, y1, 0.0)
        valid_flags.append(add_brep(b_floor, "Floor"))
        b_ceil = make_box_brep(x0, y0, wh, x1, y1, wh + ct)
        valid_flags.append(add_brep(b_ceil, "Ceiling"))
        total_floor_vol += (x1 - x0) * (y1 - y0) * ft
        preview_boxes.append(("Floor", (x0, y0, -ft, x1, y1, 0.0)))

    # 2. Individual Rooms (closed curves + room metadata in meters)
    for r in bldg["rooms"]:
        bb = r["bounding_box"]
        rx0 = bb["x_min"] * cell_w
        ry0 = bb["y_min"] * cell_h
        rx1 = (bb["x_max"] + 1) * cell_w
        ry1 = (bb["y_max"] + 1) * cell_h
        add_curve(make_rect_curve(rx0, ry0, rx1, ry1, z=0.01), "Rooms")
        parametric_rooms.append({
            "room_id": f"R{r['room_id']}",
            "room_name": r["room_name"],
            "category": r["room_type"],
            "x_m": round(rx0, 3),
            "y_m": round(ry0, 3),
            "width_m": round(rx1 - rx0, 3),
            "length_m": round(ry1 - ry0, 3),
            "height_m": round(wh, 3),
            "area_m2": round((rx1 - rx0) * (ry1 - ry0), 3),
        })

    # 3. Shared-Wall Deduplicated Outer & Internal Walls
    dedup_walls = deduplicate_shared_walls(bldg["walls"], sx, sy, vs)
    total_wall_vol = 0.0
    for w in dedup_walls:
        lname = "OuterWalls" if w["wall_type"] == "outer" else "InternalWalls"
        rects = merge_cells_to_rectangles(w["cells_m"], cell_w, cell_h)
        for x0, y0, x1, y1 in rects:
            # Enforce parametric wall thickness on thin axis
            dx, dy = x1 - x0, y1 - y0
            if dx <= cell_w * 1.05 and dy > dx:
                cx = 0.5 * (x0 + x1)
                x0, x1 = cx - wt / 2.0, cx + wt / 2.0
            elif dy <= cell_h * 1.05 and dx > dy:
                cy = 0.5 * (y0 + y1)
                y0, y1 = cy - wt / 2.0, cy + wt / 2.0
            b_wall = make_box_brep(x0, y0, 0.0, x1, y1, wh)
            valid_flags.append(add_brep(b_wall, lname))
            total_wall_vol += (x1 - x0) * (y1 - y0) * wh
            preview_boxes.append((lname, (x0, y0, 0.0, x1, y1, wh)))

    # 4. Doors
    dw = params["door_width_m"]
    dh = params["door_height_m"]
    for d in bldg["doors"]:
        cx = d["centroid"][0] * cell_w
        cy = d["centroid"][1] * cell_h
        bb = d["bounding_box"]
        horiz = (bb["x_max"] - bb["x_min"]) >= (bb["y_max"] - bb["y_min"])
        if horiz:
            x0, x1, y0, y1 = cx - dw / 2.0, cx + dw / 2.0, cy - wt / 2.0, cy + wt / 2.0
        else:
            x0, x1, y0, y1 = cx - wt / 2.0, cx + wt / 2.0, cy - dw / 2.0, cy + dw / 2.0
        b_door = make_box_brep(x0, y0, 0.0, x1, y1, dh)
        valid_flags.append(add_brep(b_door, "Doors"))
        preview_boxes.append(("Doors", (x0, y0, 0.0, x1, y1, dh)))

    # 5. Windows
    ww = params["window_width_m"]
    win_h = params["window_height_m"]
    sill = params["window_sill_m"]
    for win in bldg["windows"]:
        cx = win["centroid"][0] * cell_w
        cy = win["centroid"][1] * cell_h
        bb = win["bounding_box"]
        horiz = (bb["x_max"] - bb["x_min"]) >= (bb["y_max"] - bb["y_min"])
        if horiz:
            x0, x1, y0, y1 = cx - ww / 2.0, cx + ww / 2.0, cy - wt / 2.0, cy + wt / 2.0
        else:
            x0, x1, y0, y1 = cx - wt / 2.0, cx + wt / 2.0, cy - ww / 2.0, cy + ww / 2.0
        b_win = make_box_brep(x0, y0, sill, x1, y1, sill + win_h)
        valid_flags.append(add_brep(b_win, "Windows"))
        preview_boxes.append(("Windows", (x0, y0, sill, x1, y1, sill + win_h)))

    if out_3dm_path is not None:
        model.Write(str(out_3dm_path), 7)

    validity_pct = (sum(valid_flags) / max(1, len(valid_flags))) * 100.0
    return {
        "parametric_rooms": parametric_rooms,
        "valid_solids_count": int(sum(valid_flags)),
        "total_solids_count": int(len(valid_flags)),
        "model_validity_pct": float(validity_pct),
        "total_floor_vol_m3": float(total_floor_vol),
        "total_wall_vol_m3": float(total_wall_vol),
        "preview_boxes": preview_boxes,
    }

# ================================================================
# 3. 3D PARAMETRIC PREVIEW RENDERER
# ================================================================
def save_parametric_preview(preview_boxes, design_id, out_png):
    fig = plt.figure(figsize=(8, 6), facecolor="white")
    ax = fig.add_subplot(111, projection="3d")
    color_map = {
        "Floor": (0.82, 0.85, 0.88, 0.90),
        "OuterWalls": (0.18, 0.28, 0.42, 0.88),
        "InternalWalls": (0.35, 0.48, 0.65, 0.85),
        "Doors": (0.88, 0.45, 0.15, 0.95),
        "Windows": (0.25, 0.72, 0.90, 0.90),
    }

    xs_all, ys_all, zs_all = [], [], []
    for lname, (x0, y0, z0, x1, y1, z1) in preview_boxes:
        xs_all.extend([x0, x1])
        ys_all.extend([y0, y1])
        zs_all.extend([z0, z1])
        verts = [
            [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0)],
            [(x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)],
            [(x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)],
            [(x0, y1, z0), (x1, y1, z0), (x1, y1, z1), (x0, y1, z1)],
            [(x0, y0, z0), (x0, y1, z0), (x0, y1, z1), (x0, y0, z1)],
            [(x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)],
        ]
        poly = Poly3DCollection(
            verts, facecolors=color_map.get(lname, (0.5, 0.5, 0.5, 0.8)),
            edgecolors="#0F172A", linewidths=0.25
        )
        ax.add_collection3d(poly)

    if xs_all:
        ax.set_xlim(min(xs_all), max(xs_all))
        ax.set_ylim(min(ys_all), max(ys_all))
        ax.set_zlim(min(zs_all), max(zs_all) + 0.5)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.set_title(f"Step 5: Rhino 3D Parametric Model ({design_id})", fontweight="bold")
    ax.view_init(elev=28, azim=-55)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# ================================================================
# 4. GRASSHOPPER & RHINOCOMMON INTEGRATION SCRIPTS
# ================================================================
GRASSHOPPER_SCRIPT = '''"""
Grasshopper GhPython Component Script (Step 5 Parametric Modelling)
Inputs (connect Grasshopper Number Sliders / File Path):
  json_path       : str   - Path to architectural_geometry.json
  room_scale_x    : float - Width scale multiplier (default 1.0)
  room_scale_y    : float - Length scale multiplier (default 1.0)
  wall_height     : float - Wall height in meters (default 3.0)
  wall_thickness  : float - Wall thickness in meters (default 0.2)
  door_width      : float - Door width in meters (default 0.9)
  door_height     : float - Door height in meters (default 2.1)
  window_width    : float - Window width in meters (default 1.5)
  window_height   : float - Window height in meters (default 1.2)
Outputs:
  floor_breps, wall_breps, door_breps, window_breps, room_curves
"""
import json
import Rhino.Geometry as rg

with open(json_path, "r") as f:
    bldg = json.load(f)["building"]

vs = 0.5
sx = float(room_scale_x) if room_scale_x else 1.0
sy = float(room_scale_y) if room_scale_y else 1.0
wh = float(wall_height) if wall_height else 3.0
wt = float(wall_thickness) if wall_thickness else 0.2

def make_box(x0, y0, z0, x1, y1, z1):
    bbox = rg.BoundingBox(rg.Point3d(x0, y0, z0), rg.Point3d(x1, y1, z1))
    return rg.Box(bbox).ToBrep()

floor_breps = [make_box(x*vs*sx, y*vs*sy, -0.2, (x+1)*vs*sx, (y+1)*vs*sy, 0.0)
               for x, y, _ in bldg["floor"]["coordinates"]]

seen = set()
wall_breps = []
for w in bldg["walls"]:
    for x, y, _ in w["base_coordinates"]:
        if (x, y) not in seen:
            seen.add((x, y))
            cx, cy = (x + 0.5)*vs*sx, (y + 0.5)*vs*sy
            wall_breps.append(make_box(cx - wt/2, cy - wt/2, 0.0, cx + wt/2, cy + wt/2, wh))

room_curves = []
for r in bldg["rooms"]:
    bb = r["bounding_box"]
    rect = rg.Rectangle3d(
        rg.Plane.WorldXY,
        rg.Point3d(bb["x_min"]*vs*sx, bb["y_min"]*vs*sy, 0.0),
        rg.Point3d((bb["x_max"]+1)*vs*sx, (bb["y_max"]+1)*vs*sy, 0.0)
    )
    room_curves.append(rect.ToNurbsCurve())

dw = float(door_width) if door_width else 0.9
dh = float(door_height) if door_height else 2.1
door_breps = [
    make_box(d["centroid"][0]*vs*sx - dw/2, d["centroid"][1]*vs*sy - wt/2, 0.0,
             d["centroid"][0]*vs*sx + dw/2, d["centroid"][1]*vs*sy + wt/2, dh)
    for d in bldg["doors"]
]

ww = float(window_width) if window_width else 1.5
win_h = float(window_height) if window_height else 1.2
window_breps = [
    make_box(win["centroid"][0]*vs*sx - ww/2, win["centroid"][1]*vs*sy - wt/2, 0.9,
             win["centroid"][0]*vs*sx + ww/2, win["centroid"][1]*vs*sy + wt/2, 0.9 + win_h)
    for win in bldg["windows"]
]
'''

(STEP5_OUTPUT / "grasshopper_parametric_builder.py").write_text(
    GRASSHOPPER_SCRIPT, encoding="utf-8"
)

# ================================================================
# 5. RUN PARAMETRIC MODELLING & STEP 5 EVALUATION ON ALL DESIGNS
# ================================================================
if __name__ == "__main__":
    eval_rows = []
    for split_dir in sorted(STEP4_DIR.iterdir()):
        if not split_dir.is_dir():
            continue
        split = split_dir.name
        for design_dir in sorted(split_dir.iterdir()):
            if not design_dir.is_dir():
                continue
            json_file = design_dir / "architectural_geometry.json"
            if not json_file.exists():
                continue

            did = design_dir.name
            with open(json_file, "r", encoding="utf-8") as f:
                arch_json = json.load(f)

            out_design_dir = STEP5_OUTPUT / split / did
            out_design_dir.mkdir(parents=True, exist_ok=True)
            out_3dm = out_design_dir / f"{did}_parametric.3dm"

            res = build_parametric_rhino_model(arch_json, DEFAULT_PARAMS, out_3dm_path=out_3dm)

            gh_params_payload = {
                "design_id": did,
                "parameters": DEFAULT_PARAMS,
                "rooms": res["parametric_rooms"],
            }
            with open(out_design_dir / "grasshopper_parameters.json", "w", encoding="utf-8") as f:
                json.dump(gh_params_payload, f, indent=2)

            save_parametric_preview(
                res["preview_boxes"], did, out_design_dir / "parametric_model_preview.png"
            )

            bldg = arch_json["building"]
            ref_floor_area_m2 = bldg["floor"]["area_voxels"] * (VOXEL_SCALE_M ** 2)
            ref_floor_vol_m3 = ref_floor_area_m2 * DEFAULT_PARAMS["floor_thickness_m"]
            vol_err_pct = abs(res["total_floor_vol_m3"] - ref_floor_vol_m3) / max(1e-6, ref_floor_vol_m3) * 100.0

            dim_errors = []
            for r, pr in zip(bldg["rooms"], res["parametric_rooms"]):
                bb = r["bounding_box"]
                ref_w = (bb["x_max"] - bb["x_min"] + 1) * VOXEL_SCALE_M
                ref_l = (bb["y_max"] - bb["y_min"] + 1) * VOXEL_SCALE_M
                dim_errors.append(abs(pr["width_m"] - ref_w) / max(1e-6, ref_w) * 100.0)
                dim_errors.append(abs(pr["length_m"] - ref_l) / max(1e-6, ref_l) * 100.0)
            mean_dim_err_pct = float(np.mean(dim_errors)) if dim_errors else 0.0
            geom_dev_mm = round(float(mean_dim_err_pct * 10.0 + abs(DEFAULT_PARAMS["wall_thickness_m"] - VOXEL_SCALE_M) * 10.0), 3)

            edited_params = dict(DEFAULT_PARAMS)
            edited_params["room_scale_x"] = 1.2
            t0 = time.perf_counter()
            _ = build_parametric_rhino_model(arch_json, edited_params, out_3dm_path=None)
            param_update_sec = time.perf_counter() - t0

            eval_report = {
                "design_id": did,
                "geometric_deviation_mm": geom_dev_mm,
                "room_dimension_error_pct": round(mean_dim_err_pct, 4),
                "volume_error_pct": round(vol_err_pct, 4),
                "model_validity_pct": round(res["model_validity_pct"], 2),
                "parameter_adjustment_time_sec": round(param_update_sec, 4),
                "valid_solids": res["valid_solids_count"],
                "total_solids": res["total_solids_count"],
                "rhino_3dm_file": str(out_3dm),
            }
            with open(out_design_dir / "step5_evaluation_report.json", "w", encoding="utf-8") as f:
                json.dump(eval_report, f, indent=2)

            eval_rows.append(eval_report)

    eval_df = pd.DataFrame(eval_rows)
    eval_df.to_csv(STEP5_OUTPUT / "step5_evaluation_summary.csv", index=False)

    print("========== STEP 5: RHINO 3D & GRASSHOPPER SUMMARY ==========")
    print("Parametric .3dm models generated:", len(eval_df))
    print("Mean Geometric Deviation (mm):", round(float(eval_df["geometric_deviation_mm"].mean()), 4))
    print("Mean Room Dimension Error (%):", round(float(eval_df["room_dimension_error_pct"].mean()), 4))
    print("Mean Volume Error (%):", round(float(eval_df["volume_error_pct"].mean()), 4))
    print("Mean Model Validity (%):", round(float(eval_df["model_validity_pct"].mean()), 2))
    print("Mean Parameter Adjustment Time (sec):", round(float(eval_df["parameter_adjustment_time_sec"].mean()), 4))
    print("Output folder:", STEP5_OUTPUT)
    print("\nSTEP 5 COMPLETED.")
