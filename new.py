# Figure D.1: Comparative Chart of Latency vs Accuracy (Dual-axis plot)
import matplotlib.pyplot as plt
import numpy as np

# ----------------- Replace these with your actual measured numbers -----------------
models = [
    "TinyLlama 1.1B (Baseline)",
    "Final Model (QAT + KD + MTL)",
    "DistilGPT2",
    "BERT-Base"
]

# Latency in ms/token (lower is better)
latency_ms = np.array([18.5, 12.1, 14.0, 16.5])

# Accuracy components (F1 for NLU, ROUGE-L for NLG)
f1_scores = np.array([0.68, 0.79, 0.64, 0.80])     # Example: F1 scores
rouge_l = np.array([0.32, 0.41, 0.35, 0.28])       # Example: ROUGE-L scores

# Composite accuracy as average of F1 and ROUGE-L (you can change weighting if desired)
accuracy = 100.0 * 0.5 * (f1_scores + rouge_l)     # convert to percent for plotting

# Model sizes (GB) — optional for marker sizing / annotation
size_gb = np.array([4.4, 1.5, 0.5, 0.42])

# ----------------- Plot -----------------
plt.style.use('ggplot')      # clean red-gray grid
fig, ax1 = plt.subplots(figsize=(10,6))

# X positions
x = np.arange(len(models))

# Bar plot for latency on secondary axis
ax2 = ax1.twinx()

bar_width = 0.6
bars = ax2.bar(x, latency_ms, width=bar_width, alpha=0.35, color='#D9534F', label='Latency (ms/token)')

# Line + markers for accuracy on primary axis
ax1.plot(x, accuracy, marker='o', linewidth=2.5, color='#1F77B4', label='Composite Accuracy (%)')
ax1.scatter(x, accuracy, s=120 * (size_gb / size_gb.max()), color='#1F77B4', edgecolor='k', zorder=3)

# Annotations: numeric labels
for i, v in enumerate(latency_ms):
    ax2.text(x[i], v + 0.6, f"{v:.1f}", ha='center', va='bottom', fontsize=9, color='#7F0000')

for i, v in enumerate(accuracy):
    ax1.text(x[i], v + 0.6, f"{v:.1f}%", ha='center', va='bottom', fontsize=9, color='#1F3A93')

# Axes settings
ax1.set_xticks(x)
ax1.set_xticklabels(models, rotation=20, ha='right', fontsize=10)
ax1.set_ylabel('Composite Accuracy (%)', fontsize=12, color='#1F77B4')
ax2.set_ylabel('Latency (ms / token)', fontsize=12, color='#D9534F')

ax1.set_title('Figure D.1 Comparative Chart of Latency vs Accuracy', fontsize=14, fontweight='bold')

# Legends
lines_labels = ax1.get_legend_handles_labels()
bars_labels = ax2.get_legend_handles_labels()
handles = lines_labels[0] + bars_labels[0]
labels = lines_labels[1] + bars_labels[1]
ax1.legend(handles, labels, loc='upper left', fontsize=10)

# Layout & save
plt.tight_layout()
plt.savefig("Figure_D_1_Latency_vs_Accuracy.png", dpi=300, bbox_inches='tight')
plt.show()
