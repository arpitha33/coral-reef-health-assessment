"""
model_comparison_accuracy.py

Publication-quality bar chart (Springer LNCS style) comparing the test
accuracy of four models. Matplotlib only, default colors, 300 dpi.

Values (verified, final experiments):
    Random Forest        62.70
    SVM                  66.80
    Plain LSTM           76.25
    Bi-LSTM + Attention  82.50
"""

import matplotlib.pyplot as plt

# ---- Data -----------------------------------------------------------------
models = ["Random Forest", "SVM", "Plain LSTM", "Bi-LSTM +\nAttention"]
accuracy = [62.70, 66.80, 76.25, 82.50]

# ---- Figure ---------------------------------------------------------------
fig, ax = plt.subplots(figsize=(6, 4))

bars = ax.bar(models, accuracy, width=0.6, edgecolor="black", linewidth=0.6)

# ---- Value labels above each bar -----------------------------------------
for bar, val in zip(bars, accuracy):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        val + 0.6,
        f"{val:.2f}",
        ha="center",
        va="bottom",
        fontsize=10,
    )

# ---- Axes -----------------------------------------------------------------
ax.set_xlabel("Model", fontsize=12)
ax.set_ylabel("Accuracy (%)", fontsize=12)
ax.set_ylim(50, 90)
ax.tick_params(axis="both", labelsize=10)

# ---- Grid (light, horizontal only) ---------------------------------------
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.6)
ax.set_axisbelow(True)          # grid behind bars

# ---- Clean spines ---------------------------------------------------------
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

fig.patch.set_facecolor("white")
plt.tight_layout()

# ---- Save -----------------------------------------------------------------
plt.savefig("model_comparison_accuracy.png", dpi=300, bbox_inches="tight")
print("Saved -> model_comparison_accuracy.png")
