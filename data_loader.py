import os
import json
import cv2
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ================================================================
# STEP 1: DATASET PATHS
# ================================================================
SEARCH_ROOT = Path(r"Chinese-detached-house-dataset-main")
floor_plan_folders = [
    Path(root) for root, dirs, files in os.walk(SEARCH_ROOT)
    if os.path.basename(root).lower() == "floor_plan_data"
]
if not floor_plan_folders:
    raise FileNotFoundError("floor_plan_data folder not found. Check SEARCH_ROOT.")
DATASET_PATH = floor_plan_folders[0]
OUTPUT_PATH = DATASET_PATH.parent / "Preprocessed_Architectural_Dataset"
print("Dataset:", DATASET_PATH)
print("Output:", OUTPUT_PATH)

# ================================================================
# STEP 2: SETTINGS & SEMANTIC LABEL DEFINITIONS
# ================================================================
TARGET_SIZE = 256
PHASH_THRESHOLD = 6
MIN_ROOM_PIXELS = 4
RANDOM_SEED = 42
EXTERIOR_BG_LABEL = 13
GRAPH_OUTPUT = OUTPUT_PATH / "Step_2_Room_Adjacency_Graphs"

# Semantic pixel value -> Room / Structure category (0..17 in floor_plan_data/image)
SEMANTIC_LABELS = {
    0: "LivingRoom",
    1: "MasterRoom",
    2: "Kitchen",
    3: "Bathroom",
    4: "DiningRoom",
    5: "FlexRoom",
    6: "StudyRoom",
    7: "SecondRoom",
    8: "Staircase",
    9: "Balcony",
    10: "ActivityRoom",
    11: "Storage",
    12: "OverRoom",
    13: "ExteriorBackground",
    14: "ExteriorWall",
    15: "FrontDoor",
    16: "InteriorWall",
    17: "InteriorDoor",
}
ROOM_TYPE_TO_LABEL = {v: k for k, v in SEMANTIC_LABELS.items() if k <= 12}

# Distinct RGB palette so semantic floor plans are clearly visible (never black)
SEMANTIC_PALETTE_RGB = {
    0:  (255, 224, 130),  # LivingRoom - warm amber
    1:  (239, 154, 154),  # MasterRoom - soft coral
    2:  (255, 183,  77),  # Kitchen - orange
    3:  (129, 212, 250),  # Bathroom - sky blue
    4:  (255, 204, 188),  # DiningRoom - peach
    5:  (206, 147, 216),  # FlexRoom - lavender
    6:  (165, 214, 167),  # StudyRoom - sage green
    7:  (144, 202, 249),  # SecondRoom - light blue
    8:  (176, 190, 197),  # Staircase - cool gray
    9:  (128, 203, 196),  # Balcony - teal
    10: (230, 238, 156),  # ActivityRoom - lime
    11: (188, 170, 164),  # Storage - taupe
    12: (244, 143, 177),  # OverRoom - pink
    13: (248, 249, 250),  # ExteriorBackground - off-white
    14: ( 33,  37,  41),  # ExteriorWall - charcoal
    15: (211,  47,  47),  # FrontDoor - red
    16: ( 73,  80,  87),  # InteriorWall - dark gray
    17: (251, 140,   0),  # InteriorDoor - amber-orange
}

LOCATION_TO_REL_POS = {
    "northwest": (0.25, 0.25),
    "north":     (0.50, 0.22),
    "northeast": (0.75, 0.25),
    "west":      (0.22, 0.50),
    "center":    (0.50, 0.50),
    "east":      (0.78, 0.50),
    "southwest": (0.25, 0.75),
    "south":     (0.50, 0.78),
    "southeast": (0.75, 0.75),
}

for split in ["train", "validation", "test"]:
    for folder in ["images", "masks", "normalized", "annotations"]:
        (OUTPUT_PATH / split / folder).mkdir(parents=True, exist_ok=True)
(OUTPUT_PATH / "metadata").mkdir(parents=True, exist_ok=True)
GRAPH_OUTPUT.mkdir(parents=True, exist_ok=True)

# ================================================================
# STEP 3: FILE DISCOVERY
# ================================================================
def find_files(folder, extensions):
    results = []
    if folder.exists():
        for root, dirs, files in os.walk(folder):
            dirs.sort()
            for name in sorted(files):
                if Path(name).suffix.lower() in extensions:
                    results.append(Path(root) / name)
    return sorted(results)

image_files = find_files(DATASET_PATH / "image", {".png"})
image_files += find_files(DATASET_PATH / "image_test", {".png"})
mask_files = find_files(DATASET_PATH / "mask", {".png"})
mask_files += find_files(DATASET_PATH / "mask_test", {".png"})
csv_files = find_files(DATASET_PATH / "text", {".csv"})
csv_files += find_files(DATASET_PATH / "text_test", {".csv"})

print("\n========== ORIGINAL DATASET ==========")
print("Images:", len(image_files), "| Masks:", len(mask_files), "| CSV:", len(csv_files))

# ================================================================
# STEP 4: LOAD PER-DESIGN ROOM TOPOLOGY JSON FROM CSVs
# ================================================================
design_json_lookup = {}
all_room_rows = []

for file in csv_files:
    try:
        df = pd.read_csv(file, header=None)
        if not df.empty and str(df.iloc[0, 0]) == "0" and str(df.iloc[0, 1]) == "1":
            df = df.iloc[1:].reset_index(drop=True)
        for _, row in df.iterrows():
            raw_id = str(row[0]).strip()
            design_id = Path(raw_id).stem
            raw_json = str(row[1]).strip()
            parsed = json.loads(raw_json)
            design_json_lookup[design_id] = parsed
            for rtype, rinfo in parsed.items():
                for room in rinfo.get("rooms", []):
                    all_room_rows.append({
                        "design_id": design_id,
                        "room_type": rtype,
                        "room_name": room.get("name", ""),
                        "location": room.get("location", ""),
                        "size": room.get("size", ""),
                        "links": ",".join(room.get("link", [])),
                        "source_csv": str(file),
                    })
    except Exception as exc:
        print("[CSV ERROR]", file, exc)

if all_room_rows:
    pd.DataFrame(all_room_rows).to_csv(
        OUTPUT_PATH / "metadata" / "room_annotations.csv", index=False
    )

def make_lookup(files):
    lookup = {}
    for file in files:
        if file.stem not in lookup:
            lookup[file.stem] = file
    return lookup

mask_lookup = make_lookup(mask_files)
print("Loaded room topology JSONs:", len(design_json_lookup))

# ================================================================
# STEP 5: PERCEPTUAL HASH DEDUPLICATION
# ================================================================
def calculate_phash(image_path):
    img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA)
    dct = cv2.dct(np.float32(img))
    vals = dct[:8, :8].flatten()
    median = np.median(vals[1:])
    return "".join("1" if value > median else "0" for value in vals)

def hamming_distance(hash1, hash2):
    return sum(a != b for a, b in zip(hash1, hash2))

unique_images, hash_records, removed_duplicates = [], [], []
for file in image_files:
    phash = calculate_phash(file)
    if phash is None:
        print("[UNREADABLE IMAGE]", file)
        continue
    duplicate = None
    for previous in hash_records:
        distance = hamming_distance(phash, previous["phash"])
        if distance <= PHASH_THRESHOLD:
            duplicate = (previous, distance)
            break
    if duplicate:
        previous, distance = duplicate
        removed_duplicates.append({
            "removed_image": str(file),
            "duplicate_of": previous["path"],
            "hamming_distance": distance
        })
    else:
        unique_images.append(file)
        hash_records.append({"path": str(file), "phash": phash})

pd.DataFrame(removed_duplicates).to_csv(
    OUTPUT_PATH / "metadata" / "duplicate_images.csv", index=False
)
print("\nImages:", len(image_files), "| Unique:", len(unique_images),
      "| Duplicates removed:", len(removed_duplicates))

# ================================================================
# STEP 6: RESIZE & COLORIZE SEMANTIC LABEL MAPS (FIXES BLACK IMAGES)
# ================================================================
def resize_with_padding(array, size=256, is_mask=True, pad_value=0):
    h, w = array.shape[:2]
    if h == 0 or w == 0:
        raise ValueError("Empty image/mask encountered.")
    scale = min(size / w, size / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interpolation = cv2.INTER_NEAREST if is_mask else cv2.INTER_AREA
    resized = cv2.resize(array, (new_w, new_h), interpolation=interpolation)
    if array.ndim == 2:
        canvas = np.full((size, size), pad_value, dtype=array.dtype)
    else:
        canvas = np.full((size, size, array.shape[2]), pad_value, dtype=array.dtype)
    x_offset = (size - new_w) // 2
    y_offset = (size - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized
    return canvas

def colorize_semantic_map(label_map):
    """Map integer semantic labels (0..17) to bright, readable RGB colors."""
    h, w = label_map.shape[:2]
    rgb = np.full((h, w, 3), SEMANTIC_PALETTE_RGB[EXTERIOR_BG_LABEL], dtype=np.uint8)
    for label_val, color in SEMANTIC_PALETTE_RGB.items():
        rgb[label_map == label_val] = color
    return rgb

# ================================================================
# STEP 7: DATASET SPLIT AND PREPROCESSING
# ================================================================
rng = np.random.default_rng(RANDOM_SEED)
indices = rng.permutation(len(unique_images))
n = len(unique_images)
train_end = int(n * 0.70)
validation_end = train_end + int(n * 0.15)
split_indices = {
    "train": indices[:train_end],
    "validation": indices[train_end:validation_end],
    "test": indices[validation_end:]
}

processed_records = []
for split, split_ids in split_indices.items():
    print("\nProcessing split:", split)
    for index in split_ids:
        image_file = unique_images[int(index)]
        # Semantic label maps in floor_plan_data/image are 64x64 uint8 (values 0..17)
        raw_label_img = cv2.imread(str(image_file), cv2.IMREAD_UNCHANGED)
        if raw_label_img is None:
            continue
        if raw_label_img.ndim == 3:
            raw_label_img = raw_label_img[:, :, 0]

        design_id = image_file.stem
        resized_label_map = resize_with_padding(
            raw_label_img, TARGET_SIZE, is_mask=True, pad_value=EXTERIOR_BG_LABEL
        )
        colorized_rgb = colorize_semantic_map(resized_label_map)
        normalized_image = colorized_rgb.astype(np.float32) / 255.0

        image_out = OUTPUT_PATH / split / "images" / f"{design_id}.png"
        norm_out = OUTPUT_PATH / split / "normalized" / f"{design_id}.npy"
        label_out = OUTPUT_PATH / split / "normalized" / f"{design_id}_labels.npy"
        cv2.imwrite(str(image_out), cv2.cvtColor(colorized_rgb, cv2.COLOR_RGB2BGR))
        np.save(norm_out, normalized_image)
        np.save(label_out, resized_label_map)

        mask_status = "Not available"
        source_mask = mask_lookup.get(design_id)
        if source_mask is not None:
            raw_mask = cv2.imread(str(source_mask), cv2.IMREAD_UNCHANGED)
            if raw_mask is not None:
                resized_mask = resize_with_padding(
                    raw_mask, TARGET_SIZE, is_mask=True, pad_value=255
                )
                mask_out = OUTPUT_PATH / split / "masks" / f"{design_id}.png"
                if cv2.imwrite(str(mask_out), resized_mask):
                    mask_status = "Available"

        annotation_status = "Not available"
        if design_id in design_json_lookup:
            annotation_out = OUTPUT_PATH / split / "annotations" / f"{design_id}.json"
            with open(annotation_out, "w", encoding="utf-8") as f:
                json.dump(design_json_lookup[design_id], f, indent=2)
            annotation_status = "Available"

        processed_records.append({
            "image_id": design_id,
            "split": split,
            "original_image": str(image_file),
            "processed_image": str(image_out),
            "normalized_image": str(norm_out),
            "label_map": str(label_out),
            "mask_status": mask_status,
            "annotation_status": annotation_status,
            "phash": calculate_phash(image_file)
        })

processed_df = pd.DataFrame(processed_records)
processed_df.to_csv(OUTPUT_PATH / "metadata" / "preprocessed_dataset_index.csv", index=False)

split_summary = pd.DataFrame([
    {"Dataset": split, "Samples": len(split_indices[split]),
     "Percentage": len(split_indices[split]) / max(n, 1) * 100}
    for split in ["train", "validation", "test"]
])
split_summary.to_csv(OUTPUT_PATH / "metadata" / "dataset_split_summary.csv", index=False)

print("\n========== STEP 1 SUMMARY ==========")
print("Original images:", len(image_files))
print("Unique images:", len(unique_images))
print("Processed records:", len(processed_records))

# ================================================================
# STEP 2: ARCHITECTURAL GRAPH CONSTRUCTION & HANDSHAKING VALIDATION
# ================================================================
def extract_room_components(label_map):
    """Find connected pixel regions for each room semantic label (0..12)."""
    components_by_type = {}
    for label_val in range(13):
        rtype = SEMANTIC_LABELS[label_val]
        binary = (label_map == label_val).astype(np.uint8)
        count, _, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
        comps = []
        for cid in range(1, count):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area >= MIN_ROOM_PIXELS:
                comps.append({
                    "centroid_x": float(centroids[cid][0]),
                    "centroid_y": float(centroids[cid][1]),
                    "area_pixels": area,
                })
        components_by_type[rtype] = comps
    return components_by_type

def assign_room_positions(room_topology, label_map):
    """Match JSON room instances to semantic label map components by type & location."""
    h, w = label_map.shape[:2]
    components_by_type = extract_room_components(label_map)
    used_indices = {rtype: set() for rtype in components_by_type}

    rooms = []
    name_to_id = {}
    next_id = 1

    for rtype, rinfo in room_topology.items():
        for room in rinfo.get("rooms", []):
            rname = room["name"]
            loc = str(room.get("location", "center")).lower()
            rel_x, rel_y = LOCATION_TO_REL_POS.get(loc, (0.5, 0.5))
            target_x, target_y = rel_x * w, rel_y * h

            candidates = components_by_type.get(rtype, [])
            best_idx = None
            best_dist = float("inf")
            for idx, comp in enumerate(candidates):
                if idx in used_indices[rtype]:
                    continue
                dist = (comp["centroid_x"] - target_x) ** 2 + (comp["centroid_y"] - target_y) ** 2
                if dist < best_dist:
                    best_dist = dist
                    best_idx = idx

            if best_idx is not None:
                used_indices[rtype].add(best_idx)
                comp = candidates[best_idx]
                cx, cy = comp["centroid_x"], comp["centroid_y"]
                area = comp["area_pixels"]
                geom_verified = True
            elif candidates:
                # Multiple rooms of same type share one connected pixel region
                comp = min(
                    candidates,
                    key=lambda c: (c["centroid_x"] - target_x) ** 2 + (c["centroid_y"] - target_y) ** 2
                )
                cx = 0.65 * comp["centroid_x"] + 0.35 * target_x
                cy = 0.65 * comp["centroid_y"] + 0.35 * target_y
                area = comp["area_pixels"]
                geom_verified = True
            else:
                cx, cy = target_x, target_y
                area = 0
                geom_verified = False

            name_to_id[rname] = next_id
            rooms.append({
                "room_id": next_id,
                "room_name": rname,
                "room_type": rtype,
                "semantic_label": ROOM_TYPE_TO_LABEL.get(rtype, -1),
                "location": loc,
                "size": room.get("size", ""),
                "area_pixels": int(area),
                "centroid_x": float(cx),
                "centroid_y": float(cy),
                "geometry_verified": geom_verified,
                "links": room.get("link", []),
            })
            next_id += 1

    return rooms, name_to_id

def build_undirected_room_graph(rooms, name_to_id):
    """Construct undirected room adjacency graph G = (V, E)."""
    graph = nx.Graph()
    for room in rooms:
        rid = int(room["room_id"])
        graph.add_node(
            rid,
            room_id=rid,
            room_name=room["room_name"],
            room_type=room["room_type"],
            location=room["location"],
            size=room["size"],
            area_pixels=room["area_pixels"],
            centroid_x=room["centroid_x"],
            centroid_y=room["centroid_y"],
        )

    for room in rooms:
        u = int(room["room_id"])
        for target_name in room["links"]:
            if target_name in name_to_id:
                v = int(name_to_id[target_name])
                if u != v:
                    graph.add_edge(u, v, relation="room_adjacency")
    return graph

def validate_handshaking_lemma(graph):
    """Verify Theorem 1: sum(deg(v)) = 2|E|."""
    degrees = dict(graph.degree())
    degree_sum = int(sum(degrees.values()))
    edge_count = int(graph.number_of_edges())
    node_count = int(graph.number_of_nodes())
    return {
        "vertices_V": node_count,
        "edges_E": edge_count,
        "degree_sum": degree_sum,
        "two_times_edges": 2 * edge_count,
        "handshaking_lemma_verified": degree_sum == 2 * edge_count,
        "average_degree": degree_sum / node_count if node_count else 0.0,
        "graph_density": nx.density(graph) if node_count > 1 else 0.0,
        "degrees": {int(k): int(v) for k, v in degrees.items()},
    }

def save_graph_visualization(graph, rooms, colorized_rgb, validation, output_path, design_id):
    """Save side-by-side colorized floor plan + overlay and clean undirected graph."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), facecolor="white")
    ax_plan, ax_graph = axes

    # Left panel: Colorized floor plan with room centroids & adjacency edges
    ax_plan.imshow(colorized_rgb)
    if graph.number_of_nodes() > 0:
        pos_img = {int(r["room_id"]): (r["centroid_x"], r["centroid_y"]) for r in rooms}
        node_colors = [
            tuple(c / 255.0 for c in SEMANTIC_PALETTE_RGB.get(r["semantic_label"], (150, 150, 150)))
            for r in rooms
        ]
        nx.draw_networkx_edges(graph, pos_img, ax=ax_plan, width=2.0, edge_color="#1E293B", alpha=0.85)
        nx.draw_networkx_nodes(
            graph, pos_img, ax=ax_plan, node_size=260,
            node_color=node_colors, edgecolors="#0F172A", linewidths=1.5
        )
        nx.draw_networkx_labels(
            graph, pos_img, ax=ax_plan,
            labels={int(r["room_id"]): r["room_name"] for r in rooms},
            font_size=7, font_weight="bold", font_color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.15", facecolor="white", alpha=0.75, edgecolor="none")
        )
    ax_plan.set_title(f"Floor Plan & Spatial Overlay ({design_id})", fontsize=11, fontweight="bold")
    ax_plan.axis("off")

    # Right panel: Clean mathematical Undirected Room Adjacency Graph
    ax_graph.set_facecolor("#F8FAFC")
    if graph.number_of_nodes() == 0:
        ax_graph.text(0.5, 0.5, "No rooms detected", ha="center", va="center")
    else:
        pos_math = {int(r["room_id"]): (r["centroid_x"], -r["centroid_y"]) for r in rooms}
        node_colors = [
            tuple(c / 255.0 for c in SEMANTIC_PALETTE_RGB.get(r["semantic_label"], (150, 150, 150)))
            for r in rooms
        ]
        sizes = [max(450, min(1400, (r["area_pixels"] or 100) * 0.6)) for r in rooms]
        nx.draw_networkx_edges(graph, pos_math, ax=ax_graph, width=2.0, edge_color="#334155")
        nx.draw_networkx_nodes(
            graph, pos_math, ax=ax_graph, node_size=sizes,
            node_color=node_colors, edgecolors="#0F172A", linewidths=1.5
        )
        labels = {
            int(r["room_id"]): f"{r['room_name']}\n(deg={validation['degrees'][int(r['room_id'])]})"
            for r in rooms
        }
        nx.draw_networkx_labels(graph, pos_math, ax=ax_graph, labels=labels, font_size=7.5, font_weight="bold")

    verified_str = "VERIFIED" if validation["handshaking_lemma_verified"] else "FAILED"
    ax_graph.set_title(
        f"Undirected Graph | V={validation['vertices_V']}, E={validation['edges_E']} | "
        f"Sum(deg)={validation['degree_sum']} = 2E={validation['two_times_edges']} [{verified_str}]",
        fontsize=10, fontweight="bold"
    )
    ax_graph.set_aspect("equal", adjustable="datalim")
    ax_graph.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)

graph_summary = []
skipped_designs = []

for record in processed_records:
    design_id = str(record["image_id"])
    split = str(record["split"])
    design_folder = GRAPH_OUTPUT / split / design_id
    design_folder.mkdir(parents=True, exist_ok=True)

    if design_id not in design_json_lookup:
        reason = "No matching room topology JSON in rooms.csv / rooms_test.csv"
        (design_folder / "SKIPPED.txt").write_text(reason, encoding="utf-8")
        skipped_designs.append({"design_id": design_id, "split": split, "reason": reason})
        continue

    label_map = np.load(record["label_map"])
    colorized_rgb = colorize_semantic_map(label_map)
    cv2.imwrite(
        str(design_folder / "floor_plan_colorized.png"),
        cv2.cvtColor(colorized_rgb, cv2.COLOR_RGB2BGR)
    )

    rooms, name_to_id = assign_room_positions(design_json_lookup[design_id], label_map)
    if not rooms:
        reason = "No rooms present in topology JSON"
        (design_folder / "SKIPPED.txt").write_text(reason, encoding="utf-8")
        skipped_designs.append({"design_id": design_id, "split": split, "reason": reason})
        continue

    graph = build_undirected_room_graph(rooms, name_to_id)
    validation = validate_handshaking_lemma(graph)

    # Save node table with degree
    node_rows = []
    for r in rooms:
        rid = int(r["room_id"])
        node_rows.append({
            "room_id": rid,
            "room_name": r["room_name"],
            "room_type": r["room_type"],
            "degree": validation["degrees"][rid],
            "location": r["location"],
            "size": r["size"],
            "area_pixels": r["area_pixels"],
            "centroid_x": round(r["centroid_x"], 2),
            "centroid_y": round(r["centroid_y"], 2),
            "geometry_verified": r["geometry_verified"],
        })
    pd.DataFrame(node_rows).to_csv(design_folder / "room_nodes.csv", index=False)

    edge_rows = [
        {
            "source_id": int(u),
            "source_room": graph.nodes[u]["room_name"],
            "target_id": int(v),
            "target_room": graph.nodes[v]["room_name"],
            "relation": graph.edges[u, v].get("relation", "room_adjacency"),
        }
        for u, v in graph.edges()
    ]
    pd.DataFrame(
        edge_rows,
        columns=["source_id", "source_room", "target_id", "target_room", "relation"]
    ).to_csv(design_folder / "room_edges.csv", index=False)

    graph_data = {
        "design_id": design_id,
        "split": split,
        "graph_type": "undirected_room_adjacency_graph",
        "nodes": node_rows,
        "edges": edge_rows,
        "validation": validation,
    }
    with open(design_folder / "room_adjacency_graph.json", "w", encoding="utf-8") as f:
        json.dump(graph_data, f, indent=2)

    nx.write_graphml(graph, design_folder / "room_adjacency_graph.graphml")
    save_graph_visualization(
        graph, rooms, colorized_rgb, validation,
        design_folder / "room_adjacency_graph.png", design_id
    )

    degree_lines = [f"  {r['room_name']:<15} (V{r['room_id']}): deg = {r['degree']}" for r in node_rows]
    report = [
        f"Design ID: {design_id}",
        f"Split: {split}",
        f"Total Rooms |V|: {validation['vertices_V']}",
        f"Total Adjacency Edges |E|: {validation['edges_E']}",
        "",
        "Room Degrees:",
        *degree_lines,
        "",
        "Theorem 1: Handshaking Lemma",
        "Formula: Sum(deg(v)) = 2 * |E|",
        f"Sum(deg(v)) = {validation['degree_sum']}",
        f"2 * |E|     = {validation['two_times_edges']}",
        f"Verified    = {validation['handshaking_lemma_verified']}",
        f"Average Degree = {validation['average_degree']:.4f}",
        f"Graph Density  = {validation['graph_density']:.4f}",
    ]
    (design_folder / "theorem_1_validation.txt").write_text("\n".join(report), encoding="utf-8")

    graph_summary.append({
        "design_id": design_id,
        "split": split,
        "vertices_V": validation["vertices_V"],
        "edges_E": validation["edges_E"],
        "degree_sum": validation["degree_sum"],
        "two_times_edges": validation["two_times_edges"],
        "handshaking_lemma_verified": validation["handshaking_lemma_verified"],
        "average_degree": validation["average_degree"],
        "graph_density": validation["graph_density"],
        "graph_folder": str(design_folder),
    })

pd.DataFrame(graph_summary).to_csv(
    GRAPH_OUTPUT / "all_design_graph_summary.csv", index=False
)
pd.DataFrame(skipped_designs, columns=["design_id", "split", "reason"]).to_csv(
    GRAPH_OUTPUT / "skipped_designs.csv", index=False
)

print("\n========== FINAL SUMMARY ==========")
print("Images found:", len(image_files))
print("Unique images:", len(unique_images))
print("Preprocessed designs:", len(processed_records))
print("Graphs created:", len(graph_summary))
print("Designs skipped:", len(skipped_designs))
print("Output folder:", OUTPUT_PATH)
print("Graph output:", GRAPH_OUTPUT)
print("\nSTEP 1 AND STEP 2 COMPLETED.")

# ================================================================
# STEP 3: DUALGAT REPRESENTATION LEARNING & THEOREM 2 VALIDATION
# ================================================================
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.parametrizations import spectral_norm
from sklearn.metrics import roc_auc_score

torch.manual_seed(RANDOM_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

FEATURE_OUTPUT = OUTPUT_PATH / "Step_3_DualGAT_Features"
FEATURE_OUTPUT.mkdir(parents=True, exist_ok=True)

SIZE_ENCODING = {"XS": 0.2, "S": 0.4, "M": 0.6, "L": 0.8, "XL": 1.0}
ROOM_TYPES_LIST = [SEMANTIC_LABELS[i] for i in range(13)]
INPUT_FEATURE_DIM = len(ROOM_TYPES_LIST) + 5  # 13 one-hot + cx, cy, area, degree, size = 18
HIDDEN_DIM = 64
NUM_HEADS = 4
DUALGAT_EPOCHS = 60
DUALGAT_LR = 2e-3
PERTURBATION_STD = 0.01

def build_node_features_and_matrices(design_folder):
    """Load Step 2 graph & build normalized node feature matrix X (N x 18) and A_local."""
    nodes_df = pd.read_csv(design_folder / "room_nodes.csv")
    edges_df = pd.read_csv(design_folder / "room_edges.csv")

    n_nodes = len(nodes_df)
    id_to_idx = {int(rid): idx for idx, rid in enumerate(nodes_df["room_id"])}

    X = np.zeros((n_nodes, INPUT_FEATURE_DIM), dtype=np.float32)
    for idx, row in nodes_df.iterrows():
        rtype = str(row["room_type"])
        if rtype in ROOM_TYPES_LIST:
            X[idx, ROOM_TYPES_LIST.index(rtype)] = 1.0
        X[idx, 13] = float(row["centroid_x"]) / TARGET_SIZE
        X[idx, 14] = float(row["centroid_y"]) / TARGET_SIZE
        X[idx, 15] = float(row["area_pixels"]) / float(TARGET_SIZE * TARGET_SIZE)
        X[idx, 16] = float(row["degree"]) / max(1.0, float(n_nodes - 1))
        X[idx, 17] = SIZE_ENCODING.get(str(row["size"]).upper(), 0.5)

    # Local adjacency matrix (1-hop + self-loops)
    A_local = np.eye(n_nodes, dtype=np.float32)
    for _, erow in edges_df.iterrows():
        u = id_to_idx.get(int(erow["source_id"]))
        v = id_to_idx.get(int(erow["target_id"]))
        if u is not None and v is not None:
            A_local[u, v] = 1.0
            A_local[v, u] = 1.0

    # Global spatial affinity matrix (all-pairs, weighted by inverse Euclidean distance)
    coords = X[:, 13:15]
    dist_mat = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    A_global = np.exp(-dist_mat).astype(np.float32)

    return (
        nodes_df,
        torch.tensor(X, dtype=torch.float32, device=DEVICE),
        torch.tensor(A_local, dtype=torch.float32, device=DEVICE),
        torch.tensor(A_global, dtype=torch.float32, device=DEVICE),
    )

class LipschitzGraphAttentionBranch(nn.Module):
    """Single-branch Multi-Head Graph Attention with explicit Lipschitz control."""
    def __init__(self, in_dim, out_dim, num_heads=4, negative_slope=0.2):
        super().__init__()
        assert out_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.negative_slope = negative_slope

        self.W = spectral_norm(nn.Linear(in_dim, out_dim, bias=False))
        self.a_src = nn.Parameter(torch.empty(num_heads, self.head_dim))
        self.a_dst = nn.Parameter(torch.empty(num_heads, self.head_dim))
        nn.init.xavier_uniform_(self.W.weight, gain=0.8)
        nn.init.xavier_uniform_(self.a_src, gain=0.5)
        nn.init.xavier_uniform_(self.a_dst, gain=0.5)

    def forward(self, x, mask_matrix):
        # x: (N, in_dim), mask_matrix: (N, N) > 0 for allowed connections
        n_nodes = x.size(0)
        h = self.W(x).view(n_nodes, self.num_heads, self.head_dim)  # (N, K, d)

        e_src = (h * self.a_src.unsqueeze(0)).sum(dim=-1)  # (N, K)
        e_dst = (h * self.a_dst.unsqueeze(0)).sum(dim=-1)  # (N, K)
        e = F.leaky_relu(e_src.unsqueeze(1) + e_dst.unsqueeze(0), negative_slope=self.negative_slope)

        # Mask out non-adjacent pairs for local branch, or retain all for global branch
        allowed = (mask_matrix > 0).unsqueeze(-1).expand_as(e)
        e_masked = e.masked_fill(~allowed, -1e9)
        alpha = F.softmax(e_masked, dim=1)  # Row-stochastic attention (N, N, K)

        # Weighted aggregation per head
        out = torch.einsum("ijk,jkd->ikd", alpha, h).reshape(n_nodes, -1)
        return F.elu(out), alpha

class DualGAT(nn.Module):
    """
    Dual Graph Attention Network (DualGAT):
      - Branch 1: Local Connectivity Learning (1-hop adjacency mask)
      - Branch 2: Global Spatial Relationship Learning (all-pairs spatial attention)
      - Fusion: Linear projection of [H_local || H_global] -> H
    """
    def __init__(self, in_dim=INPUT_FEATURE_DIM, hidden_dim=HIDDEN_DIM, num_heads=NUM_HEADS):
        super().__init__()
        self.local_branch = LipschitzGraphAttentionBranch(in_dim, hidden_dim, num_heads)
        self.global_branch = LipschitzGraphAttentionBranch(in_dim, hidden_dim, num_heads)
        self.fusion = spectral_norm(nn.Linear(hidden_dim * 2, hidden_dim, bias=True))
        self.decoder_feat = nn.Linear(hidden_dim, in_dim, bias=True)

        nn.init.xavier_uniform_(self.fusion.weight, gain=0.8)
        nn.init.zeros_(self.fusion.bias)

    def encode(self, x, a_local, a_global):
        h_local, alpha_local = self.local_branch(x, a_local)
        h_global, alpha_global = self.global_branch(x, a_global)
        h_fused = self.fusion(torch.cat([h_local, h_global], dim=-1))
        return h_fused, h_local, h_global, alpha_local, alpha_global

    def forward(self, x, a_local, a_global):
        h_fused, h_local, h_global, alpha_local, alpha_global = self.encode(x, a_local, a_global)
        x_recon = self.decoder_feat(h_fused)
        adj_logits = torch.matmul(h_fused, h_fused.T)
        return h_fused, x_recon, adj_logits

def compute_theoretical_lipschitz_bound(model, alpha_local, alpha_global):
    """
    Theorem 2 Upper Bound:
      For each branch b in {local, global} with 1-Lipschitz ELU activation,
      mean head attention operator norm ||A_b||_2 and linear weight ||W_b||_2:
        L_b = ||A_b||_2 * ||W_b||_2
      And for fusion H = W_f [H_local || H_global] + b:
        L_G = ||W_f||_2 * sqrt(L_local^2 + L_global^2)
    """
    with torch.no_grad():
        # Average attention matrix across heads -> (N, N)
        a_loc_mean = alpha_local.mean(dim=-1)
        a_glob_mean = alpha_global.mean(dim=-1)

        norm_a_loc = float(torch.linalg.matrix_norm(a_loc_mean, ord=2).item())
        norm_a_glob = float(torch.linalg.matrix_norm(a_glob_mean, ord=2).item())

        norm_w_loc = float(torch.linalg.matrix_norm(model.local_branch.W.weight, ord=2).item())
        norm_w_glob = float(torch.linalg.matrix_norm(model.global_branch.W.weight, ord=2).item())
        norm_w_fus = float(torch.linalg.matrix_norm(model.fusion.weight, ord=2).item())

        l_local = norm_a_loc * norm_w_loc
        l_global = norm_a_glob * norm_w_glob
        l_g = norm_w_fus * float(np.sqrt(l_local ** 2 + l_global ** 2))
        return {
            "norm_A_local": norm_a_loc,
            "norm_A_global": norm_a_glob,
            "norm_W_local": norm_w_loc,
            "norm_W_global": norm_w_glob,
            "norm_W_fusion": norm_w_fus,
            "L_local": l_local,
            "L_global": l_global,
            "L_G": l_g,
        }

# Prepare graph tensors for all designs created in Step 2
design_tensors = []
for row in graph_summary:
    did = str(row["design_id"])
    split = str(row["split"])
    step2_dir = Path(row["graph_folder"])
    nodes_df, X_t, A_loc_t, A_glob_t = build_node_features_and_matrices(step2_dir)
    design_tensors.append({
        "design_id": did,
        "split": split,
        "nodes_df": nodes_df,
        "X": X_t,
        "A_local": A_loc_t,
        "A_global": A_glob_t,
    })

train_graphs = [d for d in design_tensors if d["split"] == "train"]
val_graphs = [d for d in design_tensors if d["split"] == "validation"]
test_graphs = [d for d in design_tensors if d["split"] == "test"]

def evaluate_split(model, graphs):
    """Evaluate feature MSE, adjacency BCE, and adjacency ROC-AUC on a split."""
    model.eval()
    total_loss = 0.0
    total_feat = 0.0
    total_adj = 0.0
    aucs = []
    with torch.no_grad():
        for item in graphs:
            _, x_recon, adj_logits = model(item["X"], item["A_local"], item["A_global"])
            feat_loss = F.mse_loss(x_recon, item["X"])
            adj_loss = F.binary_cross_entropy_with_logits(adj_logits, item["A_local"])
            loss = feat_loss + 0.5 * adj_loss
            total_loss += float(loss.item())
            total_feat += float(feat_loss.item())
            total_adj += float(adj_loss.item())

            y_true = item["A_local"].cpu().numpy().ravel()
            y_score = torch.sigmoid(adj_logits).cpu().numpy().ravel()
            if len(np.unique(y_true)) > 1:
                aucs.append(float(roc_auc_score(y_true, y_score)))
    n_g = max(1, len(graphs))
    return {
        "total_loss": total_loss / n_g,
        "feature_mse": total_feat / n_g,
        "adjacency_bce": total_adj / n_g,
        "adjacency_roc_auc": float(np.mean(aucs)) if aucs else 0.0,
    }

model = DualGAT(INPUT_FEATURE_DIM, HIDDEN_DIM, NUM_HEADS).to(DEVICE)
optimizer = torch.optim.Adam(model.parameters(), lr=DUALGAT_LR, weight_decay=1e-4)

print("\n========== STEP 3: TRAINING DUALGAT ==========")
training_history = []
best_val_loss = float("inf")
best_state = None

for epoch in range(1, DUALGAT_EPOCHS + 1):
    model.train()
    total_loss = 0.0
    total_feat_loss = 0.0
    total_adj_loss = 0.0
    for item in train_graphs:
        optimizer.zero_grad()
        _, x_recon, adj_logits = model(item["X"], item["A_local"], item["A_global"])
        feat_loss = F.mse_loss(x_recon, item["X"])
        adj_loss = F.binary_cross_entropy_with_logits(adj_logits, item["A_local"])
        loss = feat_loss + 0.5 * adj_loss
        loss.backward()
        optimizer.step()
        total_loss += float(loss.item())
        total_feat_loss += float(feat_loss.item())
        total_adj_loss += float(adj_loss.item())

    n_train = max(1, len(train_graphs))
    avg_train_loss = total_loss / n_train
    val_metrics = evaluate_split(model, val_graphs)
    if val_metrics["total_loss"] < best_val_loss:
        best_val_loss = val_metrics["total_loss"]
        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    training_history.append({
        "epoch": epoch,
        "train_loss": avg_train_loss,
        "train_feature_mse": total_feat_loss / n_train,
        "train_adjacency_bce": total_adj_loss / n_train,
        "val_loss": val_metrics["total_loss"],
        "val_feature_mse": val_metrics["feature_mse"],
        "val_adjacency_bce": val_metrics["adjacency_bce"],
        "val_adjacency_roc_auc": val_metrics["adjacency_roc_auc"],
    })
    if epoch == 1 or epoch % 10 == 0 or epoch == DUALGAT_EPOCHS:
        print(
            f"Epoch {epoch:02d}/{DUALGAT_EPOCHS} | TrainLoss={avg_train_loss:.4f} "
            f"| ValLoss={val_metrics['total_loss']:.4f} | ValAUC={val_metrics['adjacency_roc_auc']:.4f}"
        )

if best_state is not None:
    model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})

hist_df = pd.DataFrame(training_history)
hist_df.to_csv(FEATURE_OUTPUT / "training_history.csv", index=False)
torch.save(model.state_dict(), FEATURE_OUTPUT / "dualgat_model.pt")

# Plot Train vs Validation Convergence Curve
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), facecolor="white")
axes[0].plot(hist_df["epoch"], hist_df["train_loss"], label="Train Loss", linewidth=2)
axes[0].plot(hist_df["epoch"], hist_df["val_loss"], label="Validation Loss", linewidth=2, linestyle="--")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Total Loss")
axes[0].set_title("DualGAT Training vs. Validation Loss", fontweight="bold")
axes[0].grid(True, linestyle=":", alpha=0.6)
axes[0].legend()

axes[1].plot(hist_df["epoch"], hist_df["val_adjacency_roc_auc"], color="#059669", linewidth=2)
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("Validation ROC-AUC")
axes[1].set_title("Validation Adjacency Reconstruction AUC", fontweight="bold")
axes[1].grid(True, linestyle=":", alpha=0.6)
fig.tight_layout()
fig.savefig(FEATURE_OUTPUT / "training_convergence.png", dpi=220, facecolor="white")
plt.close(fig)

def save_dualgat_stability_plot(h_np, nodes_df, noise_levels, emp_diffs, theo_bounds, design_id, out_path):
    """Save room embedding heatmap and Theorem 2 Lipschitz perturbation curve."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), facecolor="white")
    ax_emb, ax_lip = axes

    im = ax_emb.imshow(h_np, aspect="auto", cmap="viridis")
    ax_emb.set_yticks(range(len(nodes_df)))
    ax_emb.set_yticklabels(nodes_df["room_name"].tolist(), fontsize=8)
    ax_emb.set_xlabel("Embedding Dimension (0..63)")
    ax_emb.set_title(f"DualGAT Fused Room Embeddings ({design_id})", fontsize=10, fontweight="bold")
    fig.colorbar(im, ax=ax_emb, fraction=0.046, pad=0.04)

    ax_lip.plot(noise_levels, theo_bounds, "r--o", linewidth=2, label="Theoretical Bound: L_G * ||X' - X||_F")
    ax_lip.plot(noise_levels, emp_diffs, "b-s", linewidth=2, label="Empirical Change: ||H' - H||_F")
    ax_lip.set_xlabel("Perturbation Std (epsilon)")
    ax_lip.set_ylabel("Frobenius Norm")
    ax_lip.set_title("Theorem 2: Lipschitz Stability Analysis", fontsize=10, fontweight="bold")
    ax_lip.grid(True, linestyle=":", alpha=0.6)
    ax_lip.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)

# Evaluate, extract embeddings, and verify Theorem 2 for every design
model.eval()
dualgat_summary = []
noise_levels = [0.005, 0.01, 0.02, 0.05]

for item in design_tensors:
    did = item["design_id"]
    split = item["split"]
    nodes_df = item["nodes_df"]
    X_orig = item["X"]
    A_loc = item["A_local"]
    A_glob = item["A_global"]

    design_feat_dir = FEATURE_OUTPUT / split / did
    design_feat_dir.mkdir(parents=True, exist_ok=True)

    with torch.no_grad():
        h_fused, h_local, h_global, alpha_loc, alpha_glob = model.encode(X_orig, A_loc, A_glob)
        lip_info = compute_theoretical_lipschitz_bound(model, alpha_loc, alpha_glob)

        # Evaluate across perturbation levels
        emp_diffs = []
        theo_bounds = []
        feat_diffs = []
        for eps in noise_levels:
            noise = torch.randn_like(X_orig) * eps
            X_pert = X_orig + noise
            h_pert, _, _, _, _ = model.encode(X_pert, A_loc, A_glob)
            dx = float(torch.linalg.matrix_norm(X_pert - X_orig, ord="fro").item())
            dh = float(torch.linalg.matrix_norm(h_pert - h_fused, ord="fro").item())
            feat_diffs.append(dx)
            emp_diffs.append(dh)
            theo_bounds.append(lip_info["L_G"] * dx)

    # Primary check at PERTURBATION_STD (index 1 -> eps=0.01)
    idx_ref = noise_levels.index(PERTURBATION_STD)
    dx_ref = feat_diffs[idx_ref]
    dh_ref = emp_diffs[idx_ref]
    bound_ref = theo_bounds[idx_ref]
    emp_ratio = dh_ref / dx_ref if dx_ref > 1e-12 else 0.0
    bound_satisfied = dh_ref <= bound_ref

    # Save numpy feature arrays
    x_np = X_orig.cpu().numpy()
    h_loc_np = h_local.cpu().numpy()
    h_glob_np = h_global.cpu().numpy()
    h_fused_np = h_fused.cpu().numpy()
    h_graph_np = h_fused_np.mean(axis=0)

    np.save(design_feat_dir / "node_input_features.npy", x_np)
    np.save(design_feat_dir / "local_embeddings.npy", h_loc_np)
    np.save(design_feat_dir / "global_embeddings.npy", h_glob_np)
    np.save(design_feat_dir / "fused_room_embeddings.npy", h_fused_np)
    np.save(design_feat_dir / "graph_embedding.npy", h_graph_np)

    # Save human-readable room embeddings CSV
    emb_cols = {f"emb_{i}": h_fused_np[:, i] for i in range(h_fused_np.shape[1])}
    emb_df = pd.concat(
        [nodes_df[["room_id", "room_name", "room_type", "location", "size", "degree"]],
         pd.DataFrame(emb_cols)],
        axis=1
    )
    emb_df.to_csv(design_feat_dir / "room_embeddings.csv", index=False)

    # Save Theorem 2 report
    lip_report = [
        f"Design ID: {did}",
        f"Split: {split}",
        f"Rooms (N): {len(nodes_df)}",
        f"Input Feature Dim: {INPUT_FEATURE_DIM}",
        f"DualGAT Embedding Dim: {HIDDEN_DIM}",
        "",
        "Theorem 2: Lipschitz Upper Bound",
        "Condition: ||H' - H||_F <= L_G * ||X' - X||_F",
        f"  ||A_local||_2  = {lip_info['norm_A_local']:.6f}",
        f"  ||A_global||_2 = {lip_info['norm_A_global']:.6f}",
        f"  ||W_local||_2  = {lip_info['norm_W_local']:.6f}",
        f"  ||W_global||_2 = {lip_info['norm_W_global']:.6f}",
        f"  ||W_fusion||_2 = {lip_info['norm_W_fusion']:.6f}",
        f"  L_local        = {lip_info['L_local']:.6f}",
        f"  L_global       = {lip_info['L_global']:.6f}",
        f"  Stability Constant L_G = {lip_info['L_G']:.6f}",
        "",
        f"Perturbation Test (Gaussian noise std = {PERTURBATION_STD}):",
        f"  ||X' - X||_F           = {dx_ref:.6f}",
        f"  ||H' - H||_F           = {dh_ref:.6f}",
        f"  L_G * ||X' - X||_F     = {bound_ref:.6f}",
        f"  Empirical Ratio        = {emp_ratio:.6f}",
        f"  Lipschitz Bound Satisfied = {bound_satisfied}",
    ]
    (design_feat_dir / "theorem_2_lipschitz_validation.txt").write_text(
        "\n".join(lip_report), encoding="utf-8"
    )

    save_dualgat_stability_plot(
        h_fused_np, nodes_df, noise_levels, emp_diffs, theo_bounds,
        did, design_feat_dir / "dualgat_stability_analysis.png"
    )

    dualgat_summary.append({
        "design_id": did,
        "split": split,
        "num_rooms": len(nodes_df),
        "embedding_dim": HIDDEN_DIM,
        "input_perturbation_norm": dx_ref,
        "embedding_change_norm": dh_ref,
        "empirical_lipschitz_ratio": emp_ratio,
        "theoretical_L_G": lip_info["L_G"],
        "theoretical_upper_bound": bound_ref,
        "lipschitz_bound_satisfied": bound_satisfied,
        "feature_folder": str(design_feat_dir),
    })

dualgat_df = pd.DataFrame(dualgat_summary)
dualgat_df.to_csv(FEATURE_OUTPUT / "all_design_dualgat_summary.csv", index=False)

# Publication split-level evaluation table (Train / Validation / Test)
split_eval_rows = []
for split_name, split_list in [("train", train_graphs), ("validation", val_graphs), ("test", test_graphs)]:
    m = evaluate_split(model, split_list)
    sub = dualgat_df[dualgat_df["split"] == split_name]
    split_eval_rows.append({
        "split": split_name,
        "samples": len(split_list),
        "feature_mse": round(m["feature_mse"], 6),
        "adjacency_bce": round(m["adjacency_bce"], 6),
        "adjacency_roc_auc": round(m["adjacency_roc_auc"], 6),
        "mean_empirical_lipschitz_ratio": round(float(sub["empirical_lipschitz_ratio"].mean()), 6),
        "mean_theoretical_L_G": round(float(sub["theoretical_L_G"].mean()), 6),
        "lipschitz_bound_satisfied_pct": round(float(sub["lipschitz_bound_satisfied"].mean() * 100), 2),
    })
split_eval_df = pd.DataFrame(split_eval_rows)
split_eval_df.to_csv(FEATURE_OUTPUT / "split_evaluation_metrics.csv", index=False)

# Global Theorem 2 plot across all designs (colored by split)
fig, ax = plt.subplots(figsize=(8, 6), facecolor="white")
split_colors = {"train": "#2563EB", "validation": "#059669", "test": "#D97706"}
for split_name, color in split_colors.items():
    sub = dualgat_df[dualgat_df["split"] == split_name]
    ax.scatter(
        sub["theoretical_upper_bound"],
        sub["embedding_change_norm"],
        alpha=0.75, color=color, s=32, label=f"{split_name} (n={len(sub)})"
    )
max_val = max(
    float(dualgat_df["theoretical_upper_bound"].max()),
    float(dualgat_df["embedding_change_norm"].max())
) * 1.05
ax.plot([0, max_val], [0, max_val], "r--", linewidth=2, label="Bound: ||H'-H||_F = L_G ||X'-X||_F")
ax.set_xlabel("Theoretical Upper Bound: L_G * ||X' - X||_F")
ax.set_ylabel("Empirical Embedding Change: ||H' - H||_F")
ax.set_title("Theorem 2: DualGAT Lipschitz Stability Across All Splits", fontweight="bold")
ax.grid(True, linestyle=":", alpha=0.6)
ax.legend()
fig.tight_layout()
fig.savefig(FEATURE_OUTPUT / "theorem_2_lipschitz_stability.png", dpi=220, facecolor="white")
plt.close(fig)

print("\n========== STEP 3 SUMMARY ==========")
print(split_eval_df.to_string(index=False))
print("DualGAT feature folders created:", len(dualgat_df))
print("Theorem 2 Lipschitz bound satisfied:",
      f"{int(dualgat_df['lipschitz_bound_satisfied'].sum())}/{len(dualgat_df)}")
print("Feature output folder:", FEATURE_OUTPUT)
print("\nSTEP 3 COMPLETED.")

# ================================================================
# STEPS 4-7: 3D DIFFUSION, JSON EXTRACTION, RHINO/GRASSHOPPER,
#            MOESC OPTIMIZATION & 1000-DPI PUBLICATION FIGURES
# ================================================================
import subprocess
import sys

for step_script in [
    "step4_3d_diffusion.py",
    "step5_extract_architectural_json.py",
    "step5_rhino_grasshopper.py",
    "step6_moesc_optimization.py",
    "step7_publication_figures.py",
]:
    if Path(step_script).exists():
        print(f"\n>>> Running {step_script} ...")
        subprocess.run([sys.executable, step_script], check=True)
