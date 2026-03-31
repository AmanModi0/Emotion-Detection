"""
src/reporter.py
---------------
All output generation — no GUI, everything written to disk:
  - JSON results file
  - CSV summary report
  - Trend graph PNG (matplotlib)
  - Annotated images saved to outputs/annotated/
  - Progress printing to stdout
"""

import csv
import json
import logging
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    MATPLOTLIB_OK = True
except ImportError:
    MATPLOTLIB_OK = False
    logger.warning("matplotlib not installed — trend graph will be skipped.")

from detector import EMOTIONS, EMOTION_COLORS


def _bgr_to_mpl(bgr):
    return (bgr[2] / 255, bgr[1] / 255, bgr[0] / 255)

MPL_COLORS = {e: _bgr_to_mpl(EMOTION_COLORS[e]) for e in EMOTIONS}


# ── progress printer ──────────────────────────────────────────────────────────

class ProgressPrinter:
    """Prints a clean CLI progress bar and per-file status lines."""

    def __init__(self, total: int):
        self.total = total
        self.current = 0
        self._start = time.time()

    def update(self, filename: str, status: str, face_count: int, emotion: str = ""):
        self.current += 1
        pct = self.current / self.total * 100
        filled = int(pct / 5)
        bar = "█" * filled + "░" * (20 - filled)
        elapsed = time.time() - self._start

        status_str = {
            "ok":       f"{face_count} face(s) → {emotion.upper()}",
            "no_faces": "no faces detected",
            "error":    "could not read file",
        }.get(status, status)

        print(f"  [{bar}] {pct:5.1f}%  {self.current}/{self.total}"
              f"  {filename:<30}  {status_str}")

    def done(self):
        elapsed = time.time() - self._start
        print(f"\n  Completed {self.current} image(s) in {elapsed:.1f}s\n")


# ── output writers ────────────────────────────────────────────────────────────

def save_annotated_image(annotated: np.ndarray, original_path: Path,
                         output_dir: Path) -> Path:
    """Save an annotated image to output_dir with '_annotated' suffix."""
    output_dir.mkdir(parents=True, exist_ok=True)
    out_name = original_path.stem + "_annotated" + original_path.suffix
    out_path = output_dir / out_name
    cv2.imwrite(str(out_path), annotated)
    return out_path


class _NumpyEncoder(json.JSONEncoder):
    """Convert numpy int/float types to native Python types for JSON serialization."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(results: list[dict], output_path: Path) -> Path:
    """
    Save full results to JSON.
    Strips the raw numpy image array before serialising.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    serialisable = []
    for r in results:
        entry = {k: v for k, v in r.items() if k != "image"}
        # Convert box tuples to plain Python lists
        for face in entry.get("faces", []):
            face["box"] = [int(v) for v in face["box"]]
        serialisable.append(entry)

    with open(output_path, "w") as f:
        json.dump(serialisable, f, indent=2, cls=_NumpyEncoder)

    logger.info("JSON saved → %s", output_path)
    return output_path


def save_csv(results: list[dict], output_path: Path) -> Path:
    """
    Save a flat CSV where each row is one detected face.
    Columns: filename, face_id, dominant_emotion, confidence, happy, sad, ...
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = ["filename", "face_id", "dominant_emotion", "confidence"] + EMOTIONS

    with open(output_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for r in results:
            if r["status"] != "ok":
                continue
            for face in r["faces"]:
                row = {
                    "filename": r["filename"],
                    "face_id": face["face_id"],
                    "dominant_emotion": face["dominant_emotion"],
                    "confidence": face["confidence"],
                }
                for emo in EMOTIONS:
                    row[emo] = round(face["scores"].get(emo, 0.0), 2)
                writer.writerow(row)

    logger.info("CSV saved → %s", output_path)
    return output_path


def save_trend_graph(results: list[dict], output_path: Path) -> Path | None:
    """
    Save a two-panel matplotlib chart:
      Top   : per-image dominant emotion (scatter/strip)
      Bottom: overall emotion distribution (bar chart)
    """
    if not MATPLOTLIB_OK:
        logger.warning("Skipping trend graph — matplotlib not available.")
        return None

    ok_results = [r for r in results if r["status"] == "ok" and r["faces"]]
    if not ok_results:
        logger.warning("No valid results to plot.")
        return None

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Build per-image dominant emotion series
    filenames = [r["filename"] for r in ok_results]
    dominant_emotions = [r["faces"][0]["dominant_emotion"] for r in ok_results]
    confidences = [r["faces"][0]["confidence"] for r in ok_results]
    x = list(range(len(ok_results)))

    # Aggregate counts
    emotion_counts = defaultdict(int)
    total_faces = 0
    for r in results:
        for face in r.get("faces", []):
            emotion_counts[face["dominant_emotion"]] += 1
            total_faces += 1
    total_faces = total_faces or 1
    emotion_pcts = {e: emotion_counts[e] / total_faces * 100 for e in EMOTIONS}

    fig, axes = plt.subplots(2, 1, figsize=(max(10, len(ok_results) * 0.5 + 4), 8),
                             gridspec_kw={"height_ratios": [3, 1.2]})
    fig.patch.set_facecolor("#111111")

    # ── top: per-image scatter ────────────────────────────────────────────────
    ax = axes[0]
    ax.set_facecolor("#1a1a1a")

    for xi, emo, conf in zip(x, dominant_emotions, confidences):
        color = MPL_COLORS.get(emo, (0.6, 0.6, 0.6))
        ax.scatter(xi, emo, color=color, s=conf * 1.2, alpha=0.85, linewidths=0)

    ax.set_xticks(x)
    ax.set_xticklabels(
        [f[:15] for f in filenames],
        rotation=45, ha="right", fontsize=8, color="#888888"
    )
    ax.set_yticks(EMOTIONS)
    ax.set_yticklabels(EMOTIONS, color="#aaaaaa", fontsize=9)
    ax.set_title("Dominant emotion per image  (dot size = confidence)",
                 color="#eeeeee", fontsize=11, pad=10)
    ax.tick_params(colors="#555555")
    ax.spines[:].set_color("#333333")
    ax.grid(axis="x", color="#252525", linewidth=0.5)

    patches = [mpatches.Patch(color=MPL_COLORS[e], label=e) for e in EMOTIONS]
    ax.legend(handles=patches, loc="upper right", framealpha=0.3,
              fontsize=8, ncol=4, facecolor="#222222", labelcolor="#cccccc")

    # ── bottom: overall distribution bar ─────────────────────────────────────
    ax2 = axes[1]
    ax2.set_facecolor("#1a1a1a")
    pcts = [emotion_pcts[e] for e in EMOTIONS]
    bars = ax2.bar(EMOTIONS, pcts,
                   color=[MPL_COLORS[e] for e in EMOTIONS],
                   edgecolor="#000", linewidth=0.4)
    for bar, pct in zip(bars, pcts):
        if pct > 1:
            ax2.text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() + 0.3,
                     f"{pct:.1f}%", ha="center", va="bottom",
                     color="#cccccc", fontsize=8)
    ax2.set_ylabel("%", color="#aaaaaa", fontsize=9)
    ax2.set_title("Overall emotion distribution across all faces",
                  color="#eeeeee", fontsize=10, pad=6)
    ax2.tick_params(colors="#888888", labelsize=9)
    ax2.spines[:].set_color("#333333")
    ax2.set_ylim(0, max(pcts) * 1.25 + 2)
    ax2.grid(axis="y", color="#252525", linewidth=0.5)

    plt.tight_layout(pad=1.8)
    plt.savefig(output_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Trend graph saved → %s", output_path)
    return output_path


def print_summary(results: list[dict]):
    """Print a formatted summary table to stdout."""
    total = len(results)
    ok = sum(1 for r in results if r["status"] == "ok")
    no_face = sum(1 for r in results if r["status"] == "no_faces")
    errors = sum(1 for r in results if r["status"] == "error")
    total_faces = sum(r["face_count"] for r in results)

    emotion_counts = defaultdict(int)
    for r in results:
        for face in r.get("faces", []):
            emotion_counts[face["dominant_emotion"]] += 1

    dominant_overall = max(emotion_counts, key=emotion_counts.get) \
        if emotion_counts else "N/A"

    print("═" * 55)
    print("  EMOTION DETECTION — BATCH SUMMARY")
    print("═" * 55)
    print(f"  Images processed : {total}")
    print(f"  With faces       : {ok}")
    print(f"  No faces found   : {no_face}")
    print(f"  Read errors      : {errors}")
    print(f"  Total faces found: {total_faces}")
    print(f"  Dominant emotion : {dominant_overall.upper()}")
    print()
    if emotion_counts:
        print("  Emotion breakdown (across all faces):")
        for emo in EMOTIONS:
            count = emotion_counts.get(emo, 0)
            pct = count / total_faces * 100 if total_faces else 0
            bar = "█" * int(pct / 3)
            print(f"    {emo:<10} {count:4d}  ({pct:5.1f}%)  {bar}")
    print("═" * 55)
