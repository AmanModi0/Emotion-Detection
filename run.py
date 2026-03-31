"""
run.py — Emotion Detection CLI
-------------------------------
Processes a folder (or single image) and writes all results to disk.
No GUI, no display windows — 100% terminal-based.

Usage examples:
  python run.py --input images/
  python run.py --input images/ --output results/
  python run.py --input photo.jpg
  python run.py --input images/ --no-annotate
  python run.py --input images/ --no-graph
  python run.py --input images/ --quiet
  python run.py --help
"""

import argparse
import logging
import sys
import time
from pathlib import Path

from detector import collect_images, process_image, annotate_image
from reporter import (
    ProgressPrinter,
    save_annotated_image,
    save_json,
    save_csv,
    save_trend_graph,
    print_summary,
)

# ── logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-7s  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── CLI args ──────────────────────────────────────────────────────────────────
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="run.py",
        description="Batch emotion detection on images — no GUI, pure CLI.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run.py --input images/
  python run.py --input images/ --output my_results/
  python run.py --input photo.jpg
  python run.py --input images/ --no-annotate --quiet
        """
    )
    parser.add_argument(
        "--input", "-i", required=True,
        help="Path to an image file or a folder of images."
    )
    parser.add_argument(
        "--output", "-o", default="outputs",
        help="Root output folder (default: outputs/)."
    )
    parser.add_argument(
        "--no-annotate", action="store_true",
        help="Skip saving annotated images."
    )
    parser.add_argument(
        "--no-graph", action="store_true",
        help="Skip generating the trend graph PNG."
    )
    parser.add_argument(
        "--no-csv", action="store_true",
        help="Skip saving the CSV report."
    )
    parser.add_argument(
        "--no-json", action="store_true",
        help="Skip saving the JSON results file."
    )
    parser.add_argument(
        "--quiet", "-q", action="store_true",
        help="Suppress per-file progress output."
    )
    parser.add_argument(
        "--min-face-size", type=int, default=40,
        help="Minimum face size in pixels to detect (default: 40)."
    )
    return parser.parse_args()


# ── main ──────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    input_path = Path(args.input)
    output_root = Path(args.output)

    # Output sub-directories
    annotated_dir = output_root / "annotated"
    reports_dir   = output_root / "reports"

    # Timestamp for unique output filenames
    ts = time.strftime("%Y%m%d_%H%M%S")

    # Collect images
    image_paths = collect_images(input_path)
    if not image_paths:
        print("[ERROR] No images found at the given path.")
        sys.exit(1)

    print(f"\n  Emotion Detection — Batch Mode")
    print(f"  Input  : {input_path}")
    print(f"  Output : {output_root}")
    print(f"  Images : {len(image_paths)}")
    print()

    progress = ProgressPrinter(total=len(image_paths))
    all_results = []

    # ── process each image ────────────────────────────────────────────────────
    for img_path in image_paths:
        result = process_image(img_path)
        all_results.append(result)

        # Determine emotion label for progress display
        top_emotion = ""
        if result["faces"]:
            top_emotion = result["faces"][0]["dominant_emotion"]

        if not args.quiet:
            progress.update(img_path.name, result["status"],
                            result["face_count"], top_emotion)

        # Save annotated image
        if not args.no_annotate and result["status"] == "ok" and result["image"] is not None:
            from detector import annotate_image as ann
            annotated = ann(result["image"], result["faces"])
            saved = save_annotated_image(annotated, img_path, annotated_dir)
            logger.debug("Annotated image saved → %s", saved)

    if not args.quiet:
        progress.done()

    # ── write reports ─────────────────────────────────────────────────────────
    saved_files = []

    if not args.no_json:
        p = save_json(all_results, reports_dir / f"results_{ts}.json")
        saved_files.append(("JSON results", p))

    if not args.no_csv:
        p = save_csv(all_results, reports_dir / f"summary_{ts}.csv")
        saved_files.append(("CSV summary", p))

    if not args.no_graph:
        p = save_trend_graph(all_results, reports_dir / f"trend_{ts}.png")
        if p:
            saved_files.append(("Trend graph", p))

    # ── final summary ─────────────────────────────────────────────────────────
    print_summary(all_results)

    print("  Output files:")
    for label, path in saved_files:
        print(f"    {label:<15} → {path}")
    if not args.no_annotate:
        print(f"    {'Annotated imgs':<15} → {annotated_dir}/")
    print()


if __name__ == "__main__":
    main()
