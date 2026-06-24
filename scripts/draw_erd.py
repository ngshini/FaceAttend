import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from pathlib import Path

fig, ax = plt.subplots(figsize=(9, 5.5))
ax.set_xlim(0, 9)
ax.set_ylim(0, 5.5)
ax.axis('off')

def draw_table(x, y, w, h, title, fields, color):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                          linewidth=1.5, edgecolor="#333333", facecolor="white")
    ax.add_patch(box)
    title_box = FancyBboxPatch((x, y + h - 0.5), w, 0.5, boxstyle="round,pad=0.02",
                                linewidth=1.5, edgecolor="#333333", facecolor=color)
    ax.add_patch(title_box)
    ax.text(x + w/2, y + h - 0.25, title, ha='center', va='center',
            fontsize=12, fontweight='bold', color='white')
    for i, field in enumerate(fields):
        fy = y + h - 0.5 - 0.35 * (i + 1)
        ax.text(x + 0.2, fy, field, ha='left', va='center', fontsize=9.5)

students_fields = [
    "id (PK)  INT",
    "student_code  VARCHAR(20)  UNIQUE",
    "full_name  VARCHAR(100)",
    "class_name  VARCHAR(50)",
    "created_at  DATETIME",
]
draw_table(0.5, 1.5, 3.6, 3.3, "students", students_fields, "#4472C4")

attendance_fields = [
    "id (PK)  INT",
    "student_id (FK)  INT",
    "attendance_date  DATE",
    "attendance_time  TIME",
    "confidence  FLOAT",
    "status  VARCHAR(20)",
]
draw_table(5.0, 1.0, 3.6, 3.6, "attendance", attendance_fields, "#ED7D31")

arrow = FancyArrowPatch((4.1, 3.0), (5.0, 3.0), arrowstyle='-|>',
                         mutation_scale=20, linewidth=2, color="#333333")
ax.add_patch(arrow)
ax.text(4.55, 3.2, "1 - N", ha='center', fontsize=10, fontweight='bold')

ax.text(4.5, 4.7, "SO DO QUAN HE THUC THE (ERD) - CO SO DU LIEU MySQL",
        ha='center', va='center', fontsize=12.5, fontweight='bold')

plt.tight_layout()
output = Path(__file__).resolve().parents[1] / "docs" / "diagrams" / "erd_diagram.png"
plt.savefig(output, dpi=200, bbox_inches='tight')
print("Saved")
