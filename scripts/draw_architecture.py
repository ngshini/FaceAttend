import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

fig, ax = plt.subplots(figsize=(12, 4.2))
ax.set_xlim(0, 11.5)
ax.set_ylim(0, 4.2)
ax.axis('off')

boxes = [
    ("Camera\n(Webcam)", 0.3, "#5B9BD5"),
    ("Phat hien\nkhuon mat\n(Haar Cascade)", 2.5, "#70AD47"),
    ("Nhan dien\nkhuon mat\n(LBPH)", 4.7, "#FFC000"),
    ("Co so du lieu\nMySQL", 6.9, "#ED7D31"),
    ("Xuat bao cao\nExcel (.xlsx)", 9.1, "#7030A0"),
]

y = 2.0
w, h = 1.9, 1.6
for label, x, color in boxes:
    box = FancyBboxPatch((x, y - h/2), w, h, boxstyle="round,pad=0.08",
                          linewidth=1.5, edgecolor="#333333", facecolor=color, alpha=0.85)
    ax.add_patch(box)
    ax.text(x + w/2, y, label, ha='center', va='center', fontsize=10.5,
            color='white', fontweight='bold')

for i in range(len(boxes) - 1):
    x_start = boxes[i][1] + w
    x_end = boxes[i+1][1]
    arrow = FancyArrowPatch((x_start, y), (x_end, y), arrowstyle='-|>',
                             mutation_scale=20, linewidth=2, color="#444444")
    ax.add_patch(arrow)

ax.text(5.5, 3.85, "SO DO KIEN TRUC HE THONG DIEM DANH BANG NHAN DANG KHUON MAT",
        ha='center', va='center', fontsize=12, fontweight='bold')

plt.tight_layout()
output = Path(__file__).resolve().parents[1] / "docs" / "diagrams" / "architecture_diagram.png"
plt.savefig(output, dpi=200, bbox_inches='tight')
print("Saved")
