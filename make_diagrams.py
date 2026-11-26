import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch

def box(ax, x, y, w, h, t, fc="#E8F1FB", fs=9):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", fc=fc, ec="#1F4E79", lw=1.3))
    ax.text(x + w/2, y + h/2, t, ha="center", va="center", fontsize=fs)
def arrow(ax, a, b, t=None):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, lw=1.3, color="#333"))
    if t: ax.text((a[0]+b[0])/2, (a[1]+b[1])/2 + 0.12, t, ha="center", fontsize=8, color="#7A2E00")

# --- DFD level 0
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.set_xlim(0, 9); ax.set_ylim(0, 3.6); ax.axis("off")
box(ax, 0.2, 1.3, 1.9, 1.0, "User /\nHealth worker", "#FFF2CC")
ax.add_patch(Circle((4.5, 1.8), 1.15, fc="#E2F0D9", ec="#2E7D32", lw=1.5))
ax.text(4.5, 1.8, "0\nEarly Disease\nPrediction System", ha="center", va="center", fontsize=9, fontweight="bold")
box(ax, 6.9, 2.3, 1.9, 0.9, "Dataset store\n(CSV, 5,000 rows)", "#EDEDED")
box(ax, 6.9, 0.4, 1.9, 0.9, "Trained model\n(joblib)", "#EDEDED")
arrow(ax, (2.1, 2.05), (3.35, 2.05), "clinical inputs")
arrow(ax, (3.35, 1.55), (2.1, 1.55), "risk % + SHAP")
arrow(ax, (6.9, 2.75), (5.5, 2.35), "training data")
arrow(ax, (5.55, 1.3), (6.9, 0.85), "save / load")
ax.set_title("Data Flow Diagram - Level 0", fontsize=11, fontweight="bold")
plt.savefig("outputs/dfd_level0.png", dpi=170, bbox_inches="tight"); plt.close()

# --- system block diagram
fig, ax = plt.subplots(figsize=(11, 3.2)); ax.set_xlim(0, 11); ax.set_ylim(0, 3.2); ax.axis("off")
names = ["dataset.csv\n(500 rows)\n+ 4,500 synthetic", "Cleaning\nrange checks,\nmedian impute", "EDA\n4 visualisations",
         "Models\nLogReg / RF /\nXGBoost", "Evaluation\nAcc, F1, AUC,\n5-fold CV", "SHAP\nexplainability", "Streamlit app\nrisk % + disclaimer"]
cols = ["#EDEDED", "#FCE4D6", "#E2F0D9", "#E8F1FB", "#E8F1FB", "#FFF2CC", "#FFF2CC"]
w, gap = 1.35, 0.2
for i, (n, c) in enumerate(zip(names, cols)):
    x = 0.1 + i*(w+gap); box(ax, x, 0.9, w, 1.4, n, c, 8)
    if i: arrow(ax, (x-gap, 1.6), (x, 1.6))
ax.text(5.5, 0.35, "Class-imbalance handling: stratified split + class weights  |  NOT for clinical diagnosis", ha="center", fontsize=9, color="#7A2E00")
ax.set_title("System Block Diagram", fontsize=11, fontweight="bold")
plt.savefig("outputs/system_block_diagram.png", dpi=170, bbox_inches="tight"); plt.close()
