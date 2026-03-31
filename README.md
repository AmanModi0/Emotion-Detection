# Emotion Detection

A CLI tool that takes a folder of images, detects faces in each one, and tells you what emotion each face is showing. Everything runs in the terminal — no windows, no GUI.

---

## What it does

Point it at a folder of photos and it will:
- detect all faces in each image
- classify the emotion (happy, sad, angry, surprise, fear, disgust, neutral)
- save annotated copies of the images with boxes and labels drawn on them
- generate a JSON and CSV with the full results
- save a chart showing the emotion breakdown across all images

---

## Setup

You need Python 3.9 or higher. On Mac, use `python3`.

```bash
git clone https://github.com/YOUR_USERNAME/emotion-detection.git
cd emotion-detection
```

```bash
python3 -m venv venv
source venv/bin/activate        # Mac/Linux
venv\Scripts\activate           # Windows
```

```bash
pip install -r requirements.txt
```

The first time you run it, DeepFace will download its model (~100 MB). This only happens once.

---

## Running it

Run on a folder of images:
```bash
python3 run.py --input path/to/images/
```

Run on a single image:
```bash
python3 run.py --input photo.jpg
```

Save outputs to a custom folder:
```bash
python3 run.py --input images/ --output results/
```

Skip outputs you don't need:
```bash
python3 run.py --input images/ --no-graph
python3 run.py --input images/ --no-annotate
python3 run.py --input images/ --no-csv
```

See all options:
```bash
python3 run.py --help
```

---

## Output

After running, check the `outputs/` folder:

```
outputs/
├── annotated/          images with bounding boxes and labels drawn
└── reports/
    ├── results_*.json  full results for every face detected
    ├── summary_*.csv   one row per face, all emotion scores
    └── trend_*.png     emotion distribution chart
```

The terminal also prints a summary when it finishes:

```
  Images processed :  5
  With faces       :  5
  Total faces found:  6
  Dominant emotion : HAPPY

  Emotion breakdown:
    happy       3  (50.0%)  ████████████████
    neutral     2  (33.3%)  ███████████
    sad         1  (16.7%)  █████
```

---

## Troubleshooting

`command not found: python` — use `python3` instead (common on Mac)

`No module named 'cv2'` — run `pip install opencv-python`

`No module named 'deepface'` — run `pip install deepface`

First run is slow — the model is downloading, just wait for it

No faces detected — use a clear, front-facing photo with decent lighting

---

## Project structure

```
emotion-detection/
├── run.py            entry point, CLI flags
├── requirements.txt
├── src/
│   ├── detector.py   face detection, emotion classification, image annotation
│   └── reporter.py   saves JSON, CSV, chart, prints summary
└── outputs/          created automatically when you run it
```
