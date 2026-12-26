import os
import json
import math
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

# ================================================================
# STEP 4: SETTINGS & PATHS
# ================================================================
RANDOM_SEED = 42
torch.manual_seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DATASET_ROOT = Path(
    r"Chinese-detached-house-dataset-main\Chinese-detached-house-dataset-main\Preprocessed_Architectural_Dataset"
)
STEP1_INDEX = DATASET_ROOT / "metadata" / "preprocessed_dataset_index.csv"
STEP3_DIR = DATASET_ROOT / "Step_3_DualGAT_Features"
STEP4_OUTPUT = DATASET_ROOT / "Step_4_3D_Generated_FloorPlans"
STEP4_OUTPUT.mkdir(parents=True, exist_ok=True)

GRID_SIZE = 32       # Spatial resolution (32 x 32)
VOXEL_HEIGHT = 8     # 3D Z-levels (0=floor, 1-3=lower walls/doors, 4-7=upper walls/lintels)
IN_CHANNELS = 4      # [floor_occ, wall_height, room_semantic, door_window]
COND_CHANNELS = 4    # [footprint, room_centers, room_semantic_prior, degree_prior]
GRAPH_EMB_DIM = 64
D_MODEL = 128
N_HEADS = 4
N_LAYERS = 3

DIFFUSION_STEPS = 100
DDIM_SAMPLE_STEPS = 20
DIFFUSION_EPOCHS = 80
CGAN_EPOCHS = 50
BATCH_SIZE = 16
LR = 1.5e-3

# ================================================================
# 1. 3D ARCHITECTURAL VOXEL & CONDITIONING REPRESENTATION
# ================================================================
def semantic_map_to_3d_tensor(label_map_path):
    """
    Convert 256x256 semantic label map (0..17) into a 4 x 32 x 32 continuous 3D geometry tensor
    normalized to [-1, 1]:
      ch 0: floor occupancy (+1 inside building, -1 exterior)
      ch 1: wall height (+1 full wall 14/16, +0.25 door/window 15/17, -1 open/exterior)
      ch 2: room semantic category ((label / 12.0)*2 - 1 for rooms 0..12, -1 otherwise)
      ch 3: door/window opening (+1 for 15/17, -1 otherwise)
    """
    lbl = np.load(label_map_path)
    lbl_32 = cv2.resize(lbl.astype(np.uint8), (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_NEAREST)

    inside = (lbl_32 != 13).astype(np.float32)
    is_wall = np.isin(lbl_32, [14, 16]).astype(np.float32)
    is_door = np.isin(lbl_32, [15, 17]).astype(np.float32)
    is_room = (lbl_32 <= 12)

    ch0 = inside * 2.0 - 1.0
    ch1 = np.where(is_wall > 0, 1.0, np.where(is_door > 0, 0.25, -1.0)).astype(np.float32)
    ch2 = np.where(is_room, (lbl_32.astype(np.float32) / 12.0) * 2.0 - 1.0, -1.0).astype(np.float32)
    ch3 = is_door * 2.0 - 1.0

    tensor_4ch = np.stack([ch0, ch1, ch2, ch3], axis=0)
    return tensor_4ch, lbl_32

def build_dualgat_spatial_condition(mask_path, node_features_np, inside_fallback):
    """
    Build 4 x 32 x 32 spatial conditioning map from:
      - Building footprint mask (standard Graph2Plan boundary condition)
      - DualGAT room node centroids, types, and degrees
    """
    if mask_path.exists():
        m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        m_32 = cv2.resize(m, (GRID_SIZE, GRID_SIZE), interpolation=cv2.INTER_NEAREST)
        footprint = (m_32 < 128).astype(np.float32) * 2.0 - 1.0
    else:
        footprint = inside_fallback * 2.0 - 1.0

    room_centers = np.full((GRID_SIZE, GRID_SIZE), -1.0, dtype=np.float32)
    room_sem_prior = np.full((GRID_SIZE, GRID_SIZE), -1.0, dtype=np.float32)
    room_deg_prior = np.full((GRID_SIZE, GRID_SIZE), -1.0, dtype=np.float32)

    for row in node_features_np:
        rtype_idx = int(np.argmax(row[:13]))
        cx = int(np.clip(round(float(row[13]) * (GRID_SIZE - 1)), 0, GRID_SIZE - 1))
        cy = int(np.clip(round(float(row[14]) * (GRID_SIZE - 1)), 0, GRID_SIZE - 1))
        deg_norm = float(row[16])

        y0, y1 = max(0, cy - 1), min(GRID_SIZE, cy + 2)
        x0, x1 = max(0, cx - 1), min(GRID_SIZE, cx + 2)
        room_centers[y0:y1, x0:x1] = 1.0
        room_sem_prior[y0:y1, x0:x1] = (rtype_idx / 12.0) * 2.0 - 1.0
        room_deg_prior[y0:y1, x0:x1] = deg_norm * 2.0 - 1.0

    return np.stack([footprint, room_centers, room_sem_prior, room_deg_prior], axis=0)

def tensor_to_3d_voxels(tensor_4ch):
    """
    Decode 4 x 32 x 32 continuous 3D geometry tensor into a discrete 3D voxel grid (8 x 32 x 32):
      0 = Empty / Exterior
      1 = Floor Slab (z=0)
      3 = Wall (z=1..7)
      4 = Door / Window Frame (z=1 marker + z=5..7 lintel)
    """
    ch0, ch1, _, ch3 = tensor_4ch[0], tensor_4ch[1], tensor_4ch[2], tensor_4ch[3]
    inside = ch0 > 0.0
    wall_mask = (ch1 > 0.55) & inside
    door_mask = ((ch3 > 0.0) | ((ch1 > -0.1) & (ch1 <= 0.55))) & inside & (~wall_mask)

    voxels = np.zeros((VOXEL_HEIGHT, GRID_SIZE, GRID_SIZE), dtype=np.uint8)
    voxels[0, inside] = 1
    voxels[1:, wall_mask] = 3
    voxels[1, door_mask] = 4
    voxels[5:, door_mask] = 3
    return voxels

def export_voxels_to_obj(voxels, obj_path):
    """Export 3D voxel grid (Z, Y, X) to a Wavefront .obj 3D mesh file."""
    z_dim, y_dim, x_dim = voxels.shape
    verts = []
    faces = []
    v_offset = 1

    cube_verts = [
        (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1),
    ]
    cube_quads = [
        (0, 3, 2, 1), (4, 5, 6, 7),
        (0, 1, 5, 4), (2, 3, 7, 6),
        (1, 2, 6, 5), (3, 0, 4, 7),
    ]

    for z in range(z_dim):
        for y in range(y_dim):
            for x in range(x_dim):
                if voxels[z, y, x] == 0:
                    continue
                for dx, dy, dz in cube_verts:
                    verts.append(f"v {x + dx} {y + dy} {z + dz}\n")
                for a, b, c, d in cube_quads:
                    faces.append(f"f {v_offset+a} {v_offset+b} {v_offset+c} {v_offset+d}\n")
                v_offset += 8

    with open(obj_path, "w", encoding="utf-8") as f:
        f.write("# DualGAT-Conditioned 3D Architectural Floor Plan\n")
        f.writelines(verts)
        f.writelines(faces)

# ================================================================
# 2. LOAD DATASET (STEP 1-3 OUTPUTS)
# ================================================================
index_df = pd.read_csv(STEP1_INDEX)
records_by_split = {"train": [], "validation": [], "test": []}

for _, row in index_df.iterrows():
    did = str(row["image_id"])
    split = str(row["split"])
    feat_dir = STEP3_DIR / split / did
    if not feat_dir.exists():
        continue

    tensor_4ch, lbl_32 = semantic_map_to_3d_tensor(row["label_map"])
    gt_voxels = tensor_to_3d_voxels(tensor_4ch)
    graph_emb = np.load(feat_dir / "graph_embedding.npy").astype(np.float32)
    room_embs = np.load(feat_dir / "fused_room_embeddings.npy").astype(np.float32)
    node_feats = np.load(feat_dir / "node_input_features.npy").astype(np.float32)
    mask_path = DATASET_ROOT / split / "masks" / f"{did}.png"
    cond_map = build_dualgat_spatial_condition(mask_path, node_feats, (lbl_32 != 13).astype(np.float32))

    records_by_split[split].append({
        "design_id": did,
        "split": split,
        "x0": torch.tensor(tensor_4ch, dtype=torch.float32),
        "cond_map": torch.tensor(cond_map, dtype=torch.float32),
        "gt_voxels": gt_voxels,
        "graph_emb": torch.tensor(graph_emb, dtype=torch.float32),
        "room_embs": torch.tensor(room_embs, dtype=torch.float32),
    })

print(
    f"Loaded 3D samples -> train: {len(records_by_split['train'])}, "
    f"val: {len(records_by_split['validation'])}, test: {len(records_by_split['test'])}"
)

def collate_batch(items):
    x0 = torch.stack([it["x0"] for it in items]).to(DEVICE)
    cond_map = torch.stack([it["cond_map"] for it in items]).to(DEVICE)
    g_emb = torch.stack([it["graph_emb"] for it in items]).to(DEVICE)
    max_r = max(it["room_embs"].size(0) for it in items)
    bsz = len(items)
    r_pad = torch.zeros((bsz, max_r, GRAPH_EMB_DIM), dtype=torch.float32, device=DEVICE)
    r_mask = torch.ones((bsz, max_r), dtype=torch.bool, device=DEVICE)
    for i, it in enumerate(items):
        n_r = it["room_embs"].size(0)
        r_pad[i, :n_r] = it["room_embs"]
        r_mask[i, :n_r] = False
    return x0, cond_map, g_emb, r_pad, r_mask

# ================================================================
# 3. PROPOSED MODEL: DUALGAT-CONDITIONED 3D TRANSFORMER DIFFUSION
# ================================================================
class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)

class CondTransformerBlock(nn.Module):
    """Transformer block with Self-Attention + DualGAT Cross-Attention + FiLM conditioning."""
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm3 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Linear(d_model * 2, d_model),
        )
        self.cond_proj = nn.Linear(d_model, d_model * 2)

    def forward(self, x, cond_vec, room_tokens, room_pad_mask):
        scale_shift = self.cond_proj(cond_vec).unsqueeze(1)
        scale, shift = scale_shift.chunk(2, dim=-1)

        h = self.norm1(x) * (1.0 + scale) + shift
        sa_out, _ = self.self_attn(h, h, h)
        x = x + sa_out

        h2 = self.norm2(x)
        ca_out, _ = self.cross_attn(h2, room_tokens, room_tokens, key_padding_mask=room_pad_mask)
        x = x + ca_out

        x = x + self.ffn(self.norm3(x))
        return x

class DualGAT3DTransformerDiffusion(nn.Module):
    """UNet-Skip Conv-Encoder + DualGAT Cross-Attention Transformer + Conv-Decoder (x0-prediction)."""
    def __init__(self):
        super().__init__()
        self.enc1 = nn.Sequential(
            nn.Conv2d(IN_CHANNELS + COND_CHANNELS, 48, 3, padding=1),
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )  # 32x32
        self.enc2 = nn.Sequential(
            nn.Conv2d(48, 96, 4, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )  # 16x16
        self.enc3 = nn.Sequential(
            nn.Conv2d(96, D_MODEL, 4, stride=2, padding=1),
            nn.GroupNorm(8, D_MODEL),
            nn.GELU(),
        )  # 8x8

        self.n_tokens = (GRID_SIZE // 4) ** 2
        self.pos_embed = nn.Parameter(torch.randn(1, self.n_tokens, D_MODEL) * 0.02)

        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(D_MODEL),
            nn.Linear(D_MODEL, D_MODEL),
            nn.SiLU(),
            nn.Linear(D_MODEL, D_MODEL),
        )
        self.graph_proj = nn.Sequential(
            nn.Linear(GRAPH_EMB_DIM, D_MODEL),
            nn.SiLU(),
            nn.Linear(D_MODEL, D_MODEL),
        )
        self.room_proj = nn.Linear(GRAPH_EMB_DIM, D_MODEL)

        self.blocks = nn.ModuleList([
            CondTransformerBlock(D_MODEL, N_HEADS) for _ in range(N_LAYERS)
        ])
        self.out_norm = nn.LayerNorm(D_MODEL)

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(D_MODEL, 96, 4, stride=2, padding=1),  # 16x16
            nn.GroupNorm(8, 96),
            nn.GELU(),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(96 + 96, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(64, 48, 4, stride=2, padding=1),       # 32x32
            nn.GroupNorm(8, 48),
            nn.GELU(),
        )
        self.dec1 = nn.Sequential(
            nn.Conv2d(48 + 48, 48, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(48, IN_CHANNELS, 3, padding=1),
            nn.Tanh(),
        )

    def forward(self, x_noisy, cond_map, t, graph_emb, room_embs, room_pad_mask):
        bsz = x_noisy.size(0)
        g = GRID_SIZE // 4

        h1 = self.enc1(torch.cat([x_noisy, cond_map], dim=1))  # (B, 48, 32, 32)
        h2 = self.enc2(h1)                                     # (B, 96, 16, 16)
        h3 = self.enc3(h2)                                     # (B, 128, 8, 8)

        tokens = h3.flatten(2).transpose(1, 2) + self.pos_embed
        cond_vec = self.time_mlp(t) + self.graph_proj(graph_emb)
        room_tokens = self.room_proj(room_embs)

        for blk in self.blocks:
            tokens = blk(tokens, cond_vec, room_tokens, room_pad_mask)

        b_map = self.out_norm(tokens).transpose(1, 2).view(bsz, D_MODEL, g, g)
        d2 = self.dec2(torch.cat([self.up2(b_map), h2], dim=1))
        return self.dec1(torch.cat([self.up1(d2), h1], dim=1))

betas = torch.linspace(1e-4, 0.02, DIFFUSION_STEPS, device=DEVICE)
alphas = 1.0 - betas
alpha_bar = torch.cumprod(alphas, dim=0)

@torch.no_grad()
def ddim_sample(model, cond_map, graph_emb, room_embs, room_pad_mask, steps=DDIM_SAMPLE_STEPS):
    model.eval()
    bsz = graph_emb.size(0)
    x = torch.randn((bsz, IN_CHANNELS, GRID_SIZE, GRID_SIZE), device=DEVICE)
    step_indices = torch.linspace(DIFFUSION_STEPS - 1, 0, steps, dtype=torch.long, device=DEVICE)

    for i, t_idx in enumerate(step_indices):
        t_batch = torch.full((bsz,), int(t_idx.item()), dtype=torch.long, device=DEVICE)
        x0_pred = model(x, cond_map, t_batch, graph_emb, room_embs, room_pad_mask).clamp(-1.0, 1.0)
        ab_t = alpha_bar[t_idx]
        eps_pred = (x - torch.sqrt(ab_t) * x0_pred) / torch.sqrt(1.0 - ab_t).clamp(min=1e-4)

        if i < len(step_indices) - 1:
            t_prev = step_indices[i + 1]
            ab_prev = alpha_bar[t_prev]
            x = torch.sqrt(ab_prev) * x0_pred + torch.sqrt(1.0 - ab_prev) * eps_pred
        else:
            x = x0_pred
    return x

# ================================================================
# 4. BASELINE MODEL: CONDITIONAL GAN (cGAN)
# ================================================================
class CGANGenerator(nn.Module):
    def __init__(self, latent_dim=64):
        super().__init__()
        self.fc = nn.Linear(latent_dim + GRAPH_EMB_DIM, 128 * 4 * 4)
        self.net = nn.Sequential(
            nn.BatchNorm2d(128),
            nn.ReLU(True),
            nn.ConvTranspose2d(128, 64, 4, 2, 1),   # 8x8
            nn.BatchNorm2d(64),
            nn.ReLU(True),
            nn.ConvTranspose2d(64, 32, 4, 2, 1),    # 16x16
            nn.BatchNorm2d(32),
            nn.ReLU(True),
            nn.ConvTranspose2d(32, IN_CHANNELS, 4, 2, 1),  # 32x32
            nn.Tanh(),
        )

    def forward(self, z, graph_emb):
        h = self.fc(torch.cat([z, graph_emb], dim=-1)).view(-1, 128, 4, 4)
        return self.net(h)

class CGANDiscriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.cond_proj = nn.Linear(GRAPH_EMB_DIM, 16)
        self.net = nn.Sequential(
            nn.Conv2d(IN_CHANNELS + 16, 32, 4, 2, 1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 4, 2, 1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 128, 4, 2, 1),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1),
        )

    def forward(self, x, graph_emb):
        c = self.cond_proj(graph_emb).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, GRID_SIZE, GRID_SIZE)
        return self.net(torch.cat([x, c], dim=1))

# ================================================================
# 5. TRAIN DUALGAT 3D TRANSFORMER DIFFUSION & cGAN BASELINE
# ================================================================
train_items = records_by_split["train"]
diff_model = DualGAT3DTransformerDiffusion().to(DEVICE)
diff_opt = torch.optim.AdamW(diff_model.parameters(), lr=LR, weight_decay=1e-4)

print("\n========== STEP 4A: TRAINING DUALGAT 3D TRANSFORMER DIFFUSION ==========")
for epoch in range(1, DIFFUSION_EPOCHS + 1):
    diff_model.train()
    perm = np.random.permutation(len(train_items))
    ep_loss = 0.0
    n_batches = 0
    for start in range(0, len(train_items), BATCH_SIZE):
        batch = [train_items[int(i)] for i in perm[start:start + BATCH_SIZE]]
        x0, cond_map, g_emb, r_pad, r_mask = collate_batch(batch)
        t = torch.randint(0, DIFFUSION_STEPS, (x0.size(0),), device=DEVICE)
        noise = torch.randn_like(x0)
        ab = alpha_bar[t].view(-1, 1, 1, 1)
        x_t = torch.sqrt(ab) * x0 + torch.sqrt(1.0 - ab) * noise

        diff_opt.zero_grad()
        x0_pred = diff_model(x_t, cond_map, t, g_emb, r_pad, r_mask)

        # Balanced reconstruction + Soft Wall Dice loss (penalizes both missing & extra walls)
        gt_wall = (x0[:, 1:2] > 0.5).float()
        pred_wall_prob = torch.sigmoid((x0_pred[:, 1:2] - 0.5) * 6.0)
        inter = (pred_wall_prob * gt_wall).sum(dim=(1, 2, 3))
        union = pred_wall_prob.sum(dim=(1, 2, 3)) + gt_wall.sum(dim=(1, 2, 3)) + 1e-6
        wall_dice_loss = (1.0 - (2.0 * inter / union)).mean()

        loss = F.mse_loss(x0_pred, x0) + 0.5 * F.l1_loss(x0_pred, x0) + 0.4 * wall_dice_loss
        loss.backward()
        diff_opt.step()
        ep_loss += float(loss.item())
        n_batches += 1

    if epoch == 1 or epoch % 10 == 0 or epoch == DIFFUSION_EPOCHS:
        print(f"Diffusion Epoch {epoch:02d}/{DIFFUSION_EPOCHS} | Weighted Loss={ep_loss/max(1, n_batches):.4f}")

torch.save(diff_model.state_dict(), STEP4_OUTPUT / "dualgat_3d_diffusion.pt")

print("\n========== STEP 4B: TRAINING cGAN BASELINE ==========")
gen = CGANGenerator().to(DEVICE)
disc = CGANDiscriminator().to(DEVICE)
opt_g = torch.optim.Adam(gen.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = torch.optim.Adam(disc.parameters(), lr=2e-4, betas=(0.5, 0.999))

for epoch in range(1, CGAN_EPOCHS + 1):
    gen.train()
    disc.train()
    perm = np.random.permutation(len(train_items))
    g_ep, d_ep, nb = 0.0, 0.0, 0
    for start in range(0, len(train_items), BATCH_SIZE):
        batch = [train_items[int(i)] for i in perm[start:start + BATCH_SIZE]]
        x0, _, g_emb, _, _ = collate_batch(batch)
        bsz = x0.size(0)
        real_lbl = torch.ones((bsz, 1), device=DEVICE)
        fake_lbl = torch.zeros((bsz, 1), device=DEVICE)

        z = torch.randn((bsz, 64), device=DEVICE)
        fake_x = gen(z, g_emb).detach()
        d_loss = 0.5 * (
            F.binary_cross_entropy_with_logits(disc(x0, g_emb), real_lbl)
            + F.binary_cross_entropy_with_logits(disc(fake_x, g_emb), fake_lbl)
        )
        opt_d.zero_grad()
        d_loss.backward()
        opt_d.step()

        z = torch.randn((bsz, 64), device=DEVICE)
        gen_x = gen(z, g_emb)
        g_loss = F.binary_cross_entropy_with_logits(disc(gen_x, g_emb), real_lbl) + 5.0 * F.l1_loss(gen_x, x0)
        opt_g.zero_grad()
        g_loss.backward()
        opt_g.step()

        g_ep += float(g_loss.item())
        d_ep += float(d_loss.item())
        nb += 1

    if epoch == 1 or epoch % 10 == 0 or epoch == CGAN_EPOCHS:
        print(f"cGAN Epoch {epoch:02d}/{CGAN_EPOCHS} | D_Loss={d_ep/nb:.4f} | G_Loss={g_ep/nb:.4f}")

torch.save(gen.state_dict(), STEP4_OUTPUT / "cgan_generator.pt")

# ================================================================
# 6. EVALUATION, 3D VOXEL/MESH GENERATION & VISUALIZATION
# ================================================================
def compute_3d_metrics(pred_vox, gt_vox):
    gt_floor = gt_vox[0] > 0
    pr_floor = pred_vox[0] > 0
    footprint_iou = float(np.logical_and(gt_floor, pr_floor).sum() / max(1, np.logical_or(gt_floor, pr_floor).sum()))

    gt_wall = gt_vox[1] == 3
    pr_wall = pred_vox[1] == 3
    wall_dice = float((2.0 * np.logical_and(gt_wall, pr_wall).sum()) / max(1, gt_wall.sum() + pr_wall.sum()))

    voxel_acc = float((pred_vox == gt_vox).mean())
    return footprint_iou, wall_dice, voxel_acc

def plot_voxel_panel(ax, voxels, title):
    vox_xyz = np.transpose(voxels, (2, 1, 0))
    filled = vox_xyz > 0
    colors = np.empty(vox_xyz.shape + (4,), dtype=np.float32)
    colors[vox_xyz == 1] = [0.85, 0.87, 0.90, 0.95]
    colors[vox_xyz == 3] = [0.25, 0.35, 0.48, 0.92]
    colors[vox_xyz == 4] = [0.95, 0.55, 0.15, 0.95]
    ax.voxels(filled, facecolors=colors, edgecolor="#1E293B", linewidth=0.25)
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_box_aspect((1, 1, 0.40))
    ax.view_init(elev=28, azim=-55)
    ax.set_axis_off()

def save_3d_comparison_render(gt_vox, diff_vox, cgan_vox, did, out_path):
    fig = plt.figure(figsize=(15, 5), facecolor="white")
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax3 = fig.add_subplot(1, 3, 3, projection="3d")

    plot_voxel_panel(ax1, gt_vox, f"Ground Truth 3D ({did})")
    plot_voxel_panel(ax2, diff_vox, "Proposed: DualGAT 3D Diffusion")
    plot_voxel_panel(ax3, cgan_vox, "Baseline: cGAN 3D")

    fig.tight_layout()
    fig.savefig(out_path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)

test_items = records_by_split["test"]
diff_model.eval()
gen.eval()

generation_rows = []
print(f"\n========== STEP 4C: GENERATING 3D FLOOR PLANS ({len(test_items)} TEST DESIGNS) ==========")

with torch.no_grad():
    for start in range(0, len(test_items), BATCH_SIZE):
        batch = test_items[start:start + BATCH_SIZE]
        _, cond_map, g_emb, r_pad, r_mask = collate_batch(batch)

        diff_out = ddim_sample(diff_model, cond_map, g_emb, r_pad, r_mask).cpu().numpy()
        z = torch.randn((len(batch), 64), device=DEVICE)
        cgan_out = gen(z, g_emb).cpu().numpy()

        for i, item in enumerate(batch):
            did = item["design_id"]
            gt_vox = item["gt_voxels"]
            diff_vox = tensor_to_3d_voxels(diff_out[i])
            cgan_vox = tensor_to_3d_voxels(cgan_out[i])

            d_iou, d_dice, d_acc = compute_3d_metrics(diff_vox, gt_vox)
            c_iou, c_dice, c_acc = compute_3d_metrics(cgan_vox, gt_vox)

            design_dir = STEP4_OUTPUT / "test" / did
            design_dir.mkdir(parents=True, exist_ok=True)

            np.save(design_dir / "generated_3d_voxels.npy", diff_vox)
            np.save(design_dir / "cgan_3d_voxels.npy", cgan_vox)
            export_voxels_to_obj(diff_vox, design_dir / "generated_3d_model.obj")
            save_3d_comparison_render(
                gt_vox, diff_vox, cgan_vox, did, design_dir / "3d_floor_plan_render.png"
            )

            with open(design_dir / "generation_metrics.json", "w", encoding="utf-8") as f:
                json.dump({
                    "design_id": did,
                    "dual_gat_3d_diffusion": {"footprint_iou": d_iou, "wall_dice": d_dice, "voxel_accuracy": d_acc},
                    "cgan_baseline": {"footprint_iou": c_iou, "wall_dice": c_dice, "voxel_accuracy": c_acc},
                }, f, indent=2)

            generation_rows.append({
                "design_id": did,
                "diff_footprint_iou": d_iou,
                "diff_wall_dice": d_dice,
                "diff_voxel_acc": d_acc,
                "cgan_footprint_iou": c_iou,
                "cgan_wall_dice": c_dice,
                "cgan_voxel_acc": c_acc,
                "output_folder": str(design_dir),
            })

gen_df = pd.DataFrame(generation_rows)
gen_df.to_csv(STEP4_OUTPUT / "test_3d_generation_summary.csv", index=False)

comp_df = pd.DataFrame([
    {
        "Model": "cGAN Baseline",
        "Footprint_IoU": round(float(gen_df["cgan_footprint_iou"].mean()), 4),
        "Wall_Dice": round(float(gen_df["cgan_wall_dice"].mean()), 4),
        "3D_Voxel_Accuracy": round(float(gen_df["cgan_voxel_acc"].mean()), 4),
    },
    {
        "Model": "Proposed DualGAT + 3D Transformer Diffusion",
        "Footprint_IoU": round(float(gen_df["diff_footprint_iou"].mean()), 4),
        "Wall_Dice": round(float(gen_df["diff_wall_dice"].mean()), 4),
        "3D_Voxel_Accuracy": round(float(gen_df["diff_voxel_acc"].mean()), 4),
    },
])
comp_df.to_csv(STEP4_OUTPUT / "model_comparison_metrics.csv", index=False)

fig, ax = plt.subplots(figsize=(8, 5), facecolor="white")
metrics_names = ["Footprint IoU", "Wall Dice", "3D Voxel Accuracy"]
cgan_vals = [comp_df.loc[0, "Footprint_IoU"], comp_df.loc[0, "Wall_Dice"], comp_df.loc[0, "3D_Voxel_Accuracy"]]
diff_vals = [comp_df.loc[1, "Footprint_IoU"], comp_df.loc[1, "Wall_Dice"], comp_df.loc[1, "3D_Voxel_Accuracy"]]
x_pos = np.arange(len(metrics_names))
w = 0.35
ax.bar(x_pos - w / 2, cgan_vals, w, label="cGAN Baseline", color="#94A3B8")
ax.bar(x_pos + w / 2, diff_vals, w, label="Proposed DualGAT 3D Diffusion", color="#2563EB")
ax.set_xticks(x_pos)
ax.set_xticklabels(metrics_names, fontweight="bold")
ax.set_ylim(0, 1.05)
ax.set_ylabel("Score")
ax.set_title("Step 4: 3D Architectural Generation Comparison (Test Split)", fontweight="bold")
ax.grid(axis="y", linestyle=":", alpha=0.6)
ax.legend()
fig.tight_layout()
fig.savefig(STEP4_OUTPUT / "model_comparison_chart.png", dpi=220, facecolor="white")
plt.close(fig)

print("\n========== STEP 4 SUMMARY ==========")
print(comp_df.to_string(index=False))
print("Generated 3D floor plan folders:", len(gen_df))
print("Step 4 output folder:", STEP4_OUTPUT)
print("\nSTEP 4 COMPLETED.")
