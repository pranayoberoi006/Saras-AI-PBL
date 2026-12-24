"""Draw docs/architecture.png  (python scripts/make_diagram.py)"""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

fig, ax = plt.subplots(figsize=(13, 7.4)); ax.set_xlim(0, 130); ax.set_ylim(0, 74); ax.axis("off")
def box(x, y, w, h, title, sub="", fc="#F8FAFB", ec="#0D7A85"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.5", fc=fc, ec=ec, lw=1.6))
    ax.text(x + w / 2, y + h - 3.2, title, ha="center", va="top", fontsize=10.5, weight="bold", color="#17212B")
    if sub: ax.text(x + w / 2, y + h - 7.4, sub, ha="center", va="top", fontsize=8.2, color="#566372", linespacing=1.5)
def arrow(a, b, label="", dy=1.4):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color="#17212B", lw=1.3))
    if label: ax.text((a[0]+b[0])/2, (a[1]+b[1])/2 + dy, label, ha="center", fontsize=7.8, color="#0D7A85", style="italic")
ax.text(65, 71, "Lightbench - system architecture", ha="center", fontsize=15, weight="bold", color="#17212B")
box(2, 44, 24, 20, "Browser UI", "index.html + app.js\nsearch bar, grid,\neditor, versions", fc="#E7F3F4")
box(36, 44, 30, 20, "Flask API  (routes.py)", "uniform JSON errors\nrequest ids, validation\n/api/search  /api/images/*")
box(76, 50, 24, 14, "Editing engine", "editing.py: 19 ops\n+ plain-English parser")
box(76, 30, 24, 14, "Captioner", "heuristic (default)\nor BLIP (optional)")
box(36, 22, 30, 16, "ImageService", "services.py: upload, edit,\nrestore, caption, search")
box(106, 50, 22, 14, "Library (storage.py)", "versions v1..vN per image\nmeta.json + PNG + thumb", fc="#FFF7E0", ec="#D99A00")
box(106, 24, 22, 20, "Search index", "Embedder: hashing / SBERT\nVector store: JSON,\nFAISS or Chroma", fc="#FFF7E0", ec="#D99A00")
box(2, 8, 62, 10, "Self-healing", "corrupt index -> auto rebuild | bad meta.json skipped | partial uploads | failed indexing never loses an image", fc="#F4F4F4", ec="#999999")
arrow((26, 54), (36, 54), "HTTP / JSON"); arrow((66, 58), (76, 58), "edit ops")
arrow((51, 44), (51, 38), "calls"); arrow((66, 30), (76, 36), "caption")
arrow((100, 57), (106, 57), "new version"); arrow((66, 28), (106, 34), "embed + upsert", dy=-3)
arrow((117, 50), (117, 44), "re-index"); arrow((106, 28), (66, 25), "top-k hits", dy=-3.4)
Path("docs").mkdir(exist_ok=True); fig.savefig("docs/architecture.png", dpi=130, bbox_inches="tight", facecolor="white")
