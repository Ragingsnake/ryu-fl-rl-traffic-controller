import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

# Output dir
out_dir = "report/figures"
os.makedirs(out_dir, exist_ok=True)

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

# ==============================================================================
# 1. GENERATE REWARD FUNCTION PROOF FIGURE (Critique 8)
# ==============================================================================
u = np.linspace(0.0, 1.15, 600)

# Components
p_mlu = 1.0 * u

base_delay = 10.0
max_delay_norm = 30.0
q_delay = np.zeros_like(u)
for i, val in enumerate(u):
    if val < 0.98:
        q_delay[i] = min((12000.0 * val / (1e9 * (1.0 - val))) * 1e3, 50.0)
    else:
        q_delay[i] = 50.0
total_delay = base_delay + q_delay
d_norm = np.clip(total_delay / max_delay_norm, 0.0, 1.0)
p_dnorm = 0.5 * d_norm

w_delay = np.where(u < 0.65, 0.8, 0.3)
excess_d = np.maximum(0.0, total_delay - base_delay) / base_delay
p_excess = w_delay * excess_d

loss = np.zeros_like(u)
for i, val in enumerate(u):
    if val <= 0.90:
        loss[i] = 0.0
    elif val < 1.00:
        loss[i] = (val - 0.90) / 0.10
    else:
        loss[i] = 1.0
p_loss = 3.0 * loss

total_penalty = p_mlu + p_dnorm + p_excess + p_loss

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=200)

# Left: Components
ax1.plot(u, p_mlu, label=r"MLU Cost ($1.0 \cdot u$)", color="#1f77b4", linewidth=2.2)
ax1.plot(u, p_dnorm, label=r"Normalized Delay ($0.5 \cdot \overline{D}^{norm}$)", color="#ff7f0e", linewidth=2.0)
ax1.plot(u, p_excess, label=r"Excess Detour Penalty ($w_{delay} \cdot D^{excess}$)", color="#2ca02c", linewidth=2.0, linestyle="--")
ax1.plot(u, p_loss, label=r"Packet Loss Penalty ($3.0 \cdot \overline{L}$)", color="#d62728", linewidth=2.4)

ax1.axvline(0.65, color="#2e7d32", linestyle=":", linewidth=1.5, alpha=0.9, label=r"Relaxation Threshold ($\tau_{calm}=0.65$)")
ax1.axvline(0.90, color="#c62828", linestyle=":", linewidth=1.5, alpha=0.9, label=r"Buffer Overflow Knee ($\tau_{loss}=0.90$)")
ax1.set_xlabel("Link Utilization ($u_e$)", fontsize=10.5, fontweight="bold")
ax1.set_ylabel("Penalty Magnitude", fontsize=10.5, fontweight="bold")
ax1.set_title("(a) Individual Penalty Terms vs. Link Load", fontsize=11, fontweight="bold", pad=8)
ax1.grid(True, linestyle="--", alpha=0.45)
ax1.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
ax1.set_ylim(-0.1, 4.5)

# Right: Total Penalty & Regimes
ax2.plot(u, total_penalty, label=r"Total Penalty $-R_t(u)$", color="#4a148c", linewidth=2.8)
ax2.axvspan(0.0, 0.65, color="#e8f5e9", alpha=0.6, label="Zone 1: Safe OSPF Shortest Path")
ax2.axvspan(0.65, 0.90, color="#fff9c4", alpha=0.6, label="Zone 2: Proactive Detour Zone")
ax2.axvspan(0.90, 1.15, color="#ffebee", alpha=0.6, label="Zone 3: Emergency Evacuation")

ax2.axvline(0.65, color="#2e7d32", linestyle=":", linewidth=1.5, alpha=0.9)
ax2.axvline(0.90, color="#c62828", linestyle=":", linewidth=1.5, alpha=0.9)
ax2.set_xlabel("Link Utilization ($u_e$)", fontsize=10.5, fontweight="bold")
ax2.set_ylabel(r"Total Objective Cost $-R_t$", fontsize=10.5, fontweight="bold")
ax2.set_title("(b) Three SLA Operating Regimes Under Total Cost", fontsize=11, fontweight="bold", pad=8)
ax2.grid(True, linestyle="--", alpha=0.45)
ax2.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
ax2.set_ylim(-0.1, 7.5)

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "fig_reward_proof.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out_dir, "fig_reward_proof.png"), bbox_inches="tight", dpi=250)
plt.close(fig)
print("Saved fig_reward_proof.pdf and .png")


# ==============================================================================
# 2. GENERATE DETAILED FL ARCHITECTURE FIGURE (Critique 5)
# ==============================================================================
fig, ax = plt.subplots(figsize=(12, 6.2), dpi=250)
ax.set_xlim(0, 100)
ax.set_ylim(0, 100)
ax.axis("off")

# Colors
C_SERVER = "#e8eaf6"
C_SERVER_BORDER = "#3949ab"
C_DOMAIN = "#f1f8e9"
C_DOMAIN_BORDER = "#33691e"
C_MODEL = "#fff3e0"
C_MODEL_BORDER = "#e65100"
C_RL = "#fce4ec"
C_RL_BORDER = "#880e4f"

# Title banner
ax.text(50, 96, "Multi-Domain Privacy-Preserving Federated Learning Architecture (TrafficLSTM + FedAdam)",
        ha="center", va="center", fontsize=12, fontweight="bold", color="#1a237e")

# Central FL Server Box (Top)
box_server = FancyBboxPatch((28, 64), 44, 26, boxstyle="round,pad=0.8",
                            facecolor=C_SERVER, edgecolor=C_SERVER_BORDER, linewidth=2.0)
ax.add_patch(box_server)
ax.text(50, 86, "Central Federated Learning Server (FedAdam)", ha="center", va="center",
        fontsize=11, fontweight="bold", color="#1a237e")
ax.text(50, 80, r"Aggregation: $\Delta^{(r)} = \sum_{k=1}^K \frac{n_k}{N} \Delta W_k^{(r)}$",
        ha="center", va="center", fontsize=9.5, color="#283593")
ax.text(50, 74, r"Adaptive Momentum: $m^{(r)} = \beta_1 m^{(r-1)} + (1-\beta_1)\Delta^{(r)}, \;\; v^{(r)} = \beta_2 v^{(r-1)} + (1-\beta_2)(\Delta^{(r)})^2$",
        ha="center", va="center", fontsize=8.2, color="#283593")
ax.text(50, 68, r"Global Weight Update: $W_{\mathrm{global}}^{(r)} = W_{\mathrm{global}}^{(r-1)} + \eta_{\mathrm{global}} \frac{m^{(r)}}{\sqrt{v^{(r)}} + \tau}$",
        ha="center", va="center", fontsize=9, fontweight="bold", color="#b71c1c")

# Three Domain Clients (Bottom)
domains_info = [
    ("Domain A (West AS)", 18, 5, "#1565c0", "NSFNET: 24 links (incl. boundary)"),
    ("Domain B (Central AS)", 50, 5, "#2e7d32", "NSFNET: 22 links (incl. boundary)"),
    ("Domain C (East AS)", 82, 5, "#c62828", "NSFNET: 22 links (incl. boundary)"),
]

for title, cx, cy, col, meta in domains_info:
    # Outer domain box
    box_d = FancyBboxPatch((cx - 14, cy), 28, 42, boxstyle="round,pad=0.6",
                           facecolor="#f9fbe7", edgecolor=col, linewidth=1.8, linestyle="--")
    ax.add_patch(box_d)
    ax.text(cx, cy + 39, title, ha="center", va="center", fontsize=10, fontweight="bold", color=col)
    ax.text(cx, cy + 35.5, meta, ha="center", va="center", fontsize=8, color="#555")

    # Local Raw Telemetry Buffer
    box_buf = FancyBboxPatch((cx - 12, cy + 24), 24, 8, boxstyle="round,pad=0.3",
                             facecolor="#ffffff", edgecolor="#9e9e9e", linewidth=1.0)
    ax.add_patch(box_buf)
    ax.text(cx, cy + 29.5, "Local Telemetry Buffer", ha="center", va="center", fontsize=8.5, fontweight="bold")
    ax.text(cx, cy + 26, r"$\mathbf{X}_k \in \mathbb{R}^{B \times 12 \times |\mathcal{E}_k|}$ (3 hrs)", ha="center", va="center", fontsize=7.8, color="#333")

    # Local TrafficLSTM model
    box_m = FancyBboxPatch((cx - 12, cy + 12), 24, 9, boxstyle="round,pad=0.3",
                           facecolor=C_MODEL, edgecolor=C_MODEL_BORDER, linewidth=1.2)
    ax.add_patch(box_m)
    ax.text(cx, cy + 17.5, "Local TrafficLSTM", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#bf360c")
    ax.text(cx, cy + 14, r"Residual LSTM (h=64) + Masked MSE", ha="center", va="center", fontsize=7.4, color="#5d4037")

    # Domain Predictor (Inference to RL)
    box_p = FancyBboxPatch((cx - 12, cy + 1.5), 24, 8, boxstyle="round,pad=0.3",
                           facecolor=C_RL, edgecolor=C_RL_BORDER, linewidth=1.2)
    ax.add_patch(box_p)
    ax.text(cx, cy + 6.5, "Domain Predictor Bridge", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#880e4f")
    ax.text(cx, cy + 3.2, r"Outputs $\mathbf{\hat{u}}_{t+1} \in \mathbb{R}^{|\mathcal{E}_k|}$ to RL", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#4a148c")

    # Internal arrows in domain
    arr1 = FancyArrowPatch((cx, cy + 24), (cx, cy + 21), arrowstyle="-|>", mutation_scale=10, color="#555")
    ax.add_patch(arr1)
    arr2 = FancyArrowPatch((cx, cy + 12), (cx, cy + 9.5), arrowstyle="-|>", mutation_scale=10, color="#555")
    ax.add_patch(arr2)

    # Uplink: Weight Delta ONLY (Preserves Privacy)
    arr_up = FancyArrowPatch((cx - 3, cy + 42), (cx - 3 if cx == 50 else (36 if cx < 50 else 64), 64),
                             arrowstyle="-|>", mutation_scale=12, color="#b71c1c", linewidth=1.6)
    ax.add_patch(arr_up)

    # Downlink: Broadcast Global Model
    arr_down = FancyArrowPatch((cx + 3 if cx == 50 else (40 if cx < 50 else 60), 64), (cx + 3, cy + 42),
                               arrowstyle="-|>", mutation_scale=12, color="#1565c0", linewidth=1.6, linestyle=":")
    ax.add_patch(arr_down)

# Annotations for privacy and broadcast
ax.text(26, 54, r"Uplink: Weight Deltas ONLY ($\Delta W_k$)", ha="right", va="center", fontsize=8.5, fontweight="bold", color="#b71c1c")
ax.text(26, 50, "(Raw traffic matrices NEVER leave domain)", ha="right", va="center", fontsize=7.5, color="#555", style="italic")

ax.text(74, 54, r"Downlink: Broadcast $W_{\mathrm{global}}^{(r)}$", ha="left", va="center", fontsize=8.5, fontweight="bold", color="#1565c0")
ax.text(74, 50, "(Synchronized global predictive knowledge)", ha="left", va="center", fontsize=7.5, color="#555", style="italic")

plt.tight_layout()
fig.savefig(os.path.join(out_dir, "fig_fl_architecture.pdf"), bbox_inches="tight")
fig.savefig(os.path.join(out_dir, "fig_fl_architecture.png"), bbox_inches="tight", dpi=250)
plt.close(fig)
print("Saved fig_fl_architecture.pdf and .png")
