"""Compare predictions (outputs/results.csv) with your own labels (labels.csv).

labels.csv format:
    filename,label
    side_good_1.jpg,good
    side_slouch_1.jpg,poor
"""
import csv
from collections import Counter

VALID = {"good", "poor"}


def clean_label(raw, filename):
    """Accept 'bad' as a synonym for 'poor'; stop on anything unexpected."""
    label = raw.strip().lower()
    if label == "bad":
        label = "poor"
    if label not in VALID:
        raise SystemExit(f"labels.csv: '{raw}' for {filename} is not good/poor")
    return label


pred = {r["filename"]: r["label"] for r in csv.DictReader(open("outputs/results.csv"))}
truth = {r["filename"]: clean_label(r["label"], r["filename"])
         for r in csv.DictReader(open("labels.csv"))}

counts, wrong = Counter(), []
for name, true_label in truth.items():
    p = pred.get(name, "missing")
    counts[(true_label, p)] += 1
    if p != true_label:
        wrong.append((name, true_label, p))

total = sum(counts.values())
correct = sum(v for (t, p), v in counts.items() if t == p)
print(f"Images evaluated: {total}")
print(f"Accuracy: {correct}/{total} = {correct / total:.0%}")
for (t, p), v in sorted(counts.items()):
    print(f"  true={t:<5} predicted={p:<12} {v}")
if wrong:
    print("\nMisclassified:")
    for name, t, p in wrong:
        print(f"  {name}: labelled {t}, predicted {p}")
