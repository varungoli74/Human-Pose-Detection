"""Find a neck-angle threshold from YOUR labelled photos, and estimate how well
it would do on photos it has not seen (leave-one-out).

Reads outputs/results.csv (from posture.py) and labels.csv (your labels).
"""
import csv
from statistics import median

VALID = {"good", "poor"}


def clean_label(raw, filename):
    """Accept 'bad' as a synonym for 'poor'; stop on anything unexpected."""
    label = raw.strip().lower()
    if label == "bad":
        label = "poor"
    if label not in VALID:
        raise SystemExit(f"labels.csv: '{raw}' for {filename} is not good/poor")
    return label


pred = {r["filename"]: r for r in csv.DictReader(open("outputs/results.csv"))}
rows = []
for r in csv.DictReader(open("labels.csv")):
    p = pred.get(r["filename"])
    if p and p.get("neck_deg") not in (None, ""):
        rows.append((r["filename"], float(p["neck_deg"]),
                     clean_label(r["label"], r["filename"])))
    else:
        print(f"skipping {r['filename']}: no measurement")

if len(rows) < 6:
    raise SystemExit("Need at least ~6 labelled photos with measurements.")


def accuracy(data, t):
    return sum((neck > t) == (lab == "poor") for _, neck, lab in data) / len(data)


def best_threshold(data):
    """Threshold with the best accuracy; if several tie, take their median."""
    cands = [x / 2 for x in range(10, 90)]          # 5.0 ... 44.5 in 0.5 steps
    scores = [(accuracy(data, t), t) for t in cands]
    top = max(s for s, _ in scores)
    return median(t for s, t in scores if s == top)


good = sorted(n for _, n, l in rows if l == "good")
poor = sorted(n for _, n, l in rows if l == "poor")
print(f"good photos: {len(good)}  neck range {good[0]}-{good[-1]}")
print(f"poor photos: {len(poor)}  neck range {poor[0]}-{poor[-1]}")

t = best_threshold(rows)
print(f"\nBest threshold on all photos: neck > {t} deg "
      f"-> accuracy {accuracy(rows, t):.0%} (optimistic: tuned on the same photos)")
print(f"Default threshold 30 deg      -> accuracy {accuracy(rows, 30):.0%}")

hits = 0
for i, (name, neck, lab) in enumerate(rows):
    train = rows[:i] + rows[i + 1:]
    ti = best_threshold(train)
    hits += (neck > ti) == (lab == "poor")
print(f"Leave-one-out accuracy        -> {hits / len(rows):.0%} "
      f"(more honest: each photo is judged by a threshold that never saw it)")

if good and poor and max(good) >= min(poor):
    print("\nNote: the groups overlap on neck angle; no threshold separates them perfectly.")
else:
    print(f"\nThe groups don't overlap: gap between {max(good)} and {min(poor)} deg.")
