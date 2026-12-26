import json
import cv2
import numpy as np
import pandas as pd
from pathlib import Path

# ================================================================
# PATHS
# ================================================================
DATASET_ROOT = Path(
    r"Chinese-detached-house-dataset-main\Chinese-detached-house-dataset-main\Preprocessed_Architectural_Dataset"
)
STEP2_DIR = DATASET_ROOT / "Step_2_Room_Adjacency_Graphs"
STEP4_DIR = DATASET_ROOT / "Step_4_3D_Generated_FloorPlans"

GRID_SIZE = 32
STEP2_SCALE = 256.0 / GRID_SIZE  # Map 256x256 centroids -> 32x32 voxel coordinates

# ================================================================
# GEOMETRY EXTRACTION HELPERS
# ================================================================
def extract_coords_2d(mask, z_val=0):
    ys, xs = np.where(mask)
    return [[int(x), int(y), int(z_val)] for y, x in zip(ys, xs)]

def extract_wall_segments(wall_mask, wall_type):
    """Group connected wall voxels into structured wall segment dictionaries."""
    segments = []
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        wall_mask.astype(np.uint8), connectivity=8
    )
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        comp_mask = (labels == cid)
        segments.append({
            "wall_id": f"{wall_type}_wall_{cid}",
            "wall_type": wall_type,
            "voxel_count": area,
            "bounding_box": {"x_min": x, "y_min": y, "x_max": x + w - 1, "y_max": y + h - 1},
            "centroid": [round(float(centroids[cid][0]), 2), round(float(centroids[cid][1]), 2)],
            "height_z_range": [1, 7],
            "base_coordinates": extract_coords_2d(comp_mask, z_val=1),
        })
    return segments

def load_step2_room_metadata(split, design_id):
    csv_path = STEP2_DIR / split / design_id / "room_nodes.csv"
    if not csv_path.exists():
        return []
    df = pd.read_csv(csv_path)
    rooms = []
    for _, r in df.iterrows():
        rooms.append({
            "room_name": str(r["room_name"]),
            "room_type": str(r["room_type"]),
            "cx_32": float(r["centroid_x"]) / STEP2_SCALE,
            "cy_32": float(r["centroid_y"]) / STEP2_SCALE,
        })
    return rooms

def extract_rooms(floor_mask, voxels, split, design_id):
    """Identify enclosed empty room spaces on the floor slab."""
    room_space = floor_mask & (voxels[1] == 0)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        room_space.astype(np.uint8), connectivity=4
    )
    step2_rooms = load_step2_room_metadata(split, design_id)
    used_s2 = set()

    rooms = []
    room_idx = 1
    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < 2:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx, cy = float(centroids[cid][0]), float(centroids[cid][1])

        # Match nearest Step 2 room label for semantic richness
        matched_name = f"Room_{room_idx}"
        matched_type = "Unknown"
        if step2_rooms:
            best_i = None
            best_d = float("inf")
            for i, s2 in enumerate(step2_rooms):
                if i in used_s2:
                    continue
                d = (s2["cx_32"] - cx) ** 2 + (s2["cy_32"] - cy) ** 2
                if d < best_d:
                    best_d = d
                    best_i = i
            if best_i is not None and best_d < 36.0:
                used_s2.add(best_i)
                matched_name = step2_rooms[best_i]["room_name"]
                matched_type = step2_rooms[best_i]["room_type"]

        rooms.append({
            "room_id": room_idx,
            "room_name": matched_name,
            "room_type": matched_type,
            "area_voxels": area,
            "centroid": [round(cx, 2), round(cy, 2)],
            "bounding_box": {"x_min": x, "y_min": y, "x_max": x + w - 1, "y_max": y + h - 1},
            "height_z_range": [1, 7],
        })
        room_idx += 1
    return rooms

def extract_doors_and_windows(voxels, floor_mask, outer_wall_mask, internal_wall_mask):
    """
    Infer and validate door and window openings from voxel grid (8 x 32 x 32):
      - Opening voxels have voxels[1] == 4 (with lintel voxels[5] == 3 above).
      - Openings on internal walls -> interior doors.
      - Openings on outer facade -> windows, with the widest/primary ground-level
        facade opening validated as the main entrance door when no entrance is marked.
    """
    opening_mask = (voxels[1] == 4)
    kernel4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    ext_dilated = cv2.dilate((~floor_mask).astype(np.uint8), kernel4, iterations=1) > 0
    wall_dilated = cv2.dilate((voxels[1] == 3).astype(np.uint8), kernel4, iterations=1) > 0

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(
        opening_mask.astype(np.uint8), connectivity=8
    )

    doors = []
    windows = []
    facade_candidates = []

    for cid in range(1, num_labels):
        comp_mask = (labels == cid)
        area = int(stats[cid, cv2.CC_STAT_AREA])
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        w = int(stats[cid, cv2.CC_STAT_WIDTH])
        h = int(stats[cid, cv2.CC_STAT_HEIGHT])
        cx, cy = round(float(centroids[cid][0]), 2), round(float(centroids[cid][1]), 2)

        has_lintel = bool(np.any(voxels[5, comp_mask] == 3))
        touches_wall = bool(np.any(wall_dilated & comp_mask))
        on_exterior = bool(np.any(ext_dilated & comp_mask))
        validated = bool(has_lintel or touches_wall)

        entry = {
            "area_voxels": area,
            "centroid": [cx, cy],
            "bounding_box": {"x_min": x, "y_min": y, "x_max": x + w - 1, "y_max": y + h - 1},
            "z_range": [1, 4],
            "validated": validated,
            "has_lintel": has_lintel,
            "coordinates": extract_coords_2d(comp_mask, z_val=1),
        }

        if not on_exterior:
            entry["door_id"] = f"door_{len(doors) + 1}"
            entry["door_type"] = "interior_door"
            entry["inference_rule"] = "internal_wall_opening_with_lintel" if has_lintel else "internal_wall_opening"
            doors.append(entry)
        else:
            facade_candidates.append(entry)

    # For facade openings: largest opening -> main_entrance door, rest -> windows
    if facade_candidates:
        facade_candidates.sort(key=lambda d: d["area_voxels"], reverse=True)
        for idx, cand in enumerate(facade_candidates):
            if idx == 0:
                cand["door_id"] = f"door_{len(doors) + 1}"
                cand["door_type"] = "entrance_door"
                cand["inference_rule"] = "primary_facade_opening"
                doors.append(cand)
            else:
                cand["window_id"] = f"window_{len(windows) + 1}"
                cand["window_type"] = "facade_window"
                cand["inference_rule"] = "outer_facade_opening_with_lintel" if cand["has_lintel"] else "outer_facade_opening"
                windows.append(cand)

    return doors, windows

def extract_architectural_geometry(design_dir, split):
    design_id = design_dir.name
    voxels = np.load(design_dir / "generated_3d_voxels.npy")

    # 1. Floor
    floor_mask = voxels[0] == 1
    ys_f, xs_f = np.where(floor_mask)
    floor_obj = {
        "z_level": 0,
        "area_voxels": int(floor_mask.sum()),
        "bounding_box": {
            "x_min": int(xs_f.min()) if len(xs_f) else 0,
            "y_min": int(ys_f.min()) if len(ys_f) else 0,
            "x_max": int(xs_f.max()) if len(xs_f) else 0,
            "y_max": int(ys_f.max()) if len(ys_f) else 0,
        },
        "coordinates": extract_coords_2d(floor_mask, z_val=0),
    }

    # 2. Outer Walls vs. Internal Walls
    kernel4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.uint8)
    ext_dilated = cv2.dilate((~floor_mask).astype(np.uint8), kernel4, iterations=1) > 0
    wall_mask = voxels[1] == 3
    outer_wall_mask = wall_mask & ext_dilated
    internal_wall_mask = wall_mask & (~outer_wall_mask)

    outer_walls = extract_wall_segments(outer_wall_mask, "outer")
    internal_walls = extract_wall_segments(internal_wall_mask, "internal")
    walls = outer_walls + internal_walls

    # 3. Rooms
    rooms = extract_rooms(floor_mask, voxels, split, design_id)

    # 4. Doors & Windows
    doors, windows = extract_doors_and_windows(
        voxels, floor_mask, outer_wall_mask, internal_wall_mask
    )

    arch_json = {
        "building": {
            "design_id": design_id,
            "grid_shape": list(voxels.shape),
            "rooms": rooms,
            "walls": walls,
            "doors": doors,
            "windows": windows,
            "floor": floor_obj,
        }
    }

    out_path = design_dir / "architectural_geometry.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(arch_json, f, indent=2)

    return {
        "design_id": design_id,
        "split": split,
        "floor_area_voxels": floor_obj["area_voxels"],
        "rooms_count": len(rooms),
        "outer_walls_count": len(outer_walls),
        "internal_walls_count": len(internal_walls),
        "total_walls_count": len(walls),
        "doors_count": len(doors),
        "windows_count": len(windows),
        "json_path": str(out_path),
    }

# ================================================================
# RUN EXTRACTION ACROSS ALL STEP 4 OUTPUT FOLDERS
# ================================================================
summary_rows = []
for split_dir in sorted(STEP4_DIR.iterdir()):
    if not split_dir.is_dir():
        continue
    split = split_dir.name
    for design_dir in sorted(split_dir.iterdir()):
        if not design_dir.is_dir():
            continue
        vox_file = design_dir / "generated_3d_voxels.npy"
        if not vox_file.exists():
            continue
        summary_rows.append(extract_architectural_geometry(design_dir, split))

summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(STEP4_DIR / "architectural_geometry_summary.csv", index=False)

print("========== ARCHITECTURAL GEOMETRY EXTRACTION SUMMARY ==========")
print("Designs processed:", len(summary_df))
print(summary_df[[
    "design_id", "floor_area_voxels", "rooms_count",
    "outer_walls_count", "internal_walls_count", "doors_count", "windows_count"
]].head(10).to_string(index=False))
print("\nSaved per-design architectural_geometry.json inside:", STEP4_DIR)
