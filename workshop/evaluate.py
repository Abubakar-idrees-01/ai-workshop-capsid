"""Measure how accurately the app reads cards, field by field.

    python evaluate.py            # the 20 held-out test cards
    python evaluate.py val        # or another split: train / val / test

Compares the app's output with the true values in data/metadata.jsonl.
A field counts as correct when it matches after ignoring case and spaces.
"""
import json
import re
import sys
import time
from pathlib import Path

import cv2

from app import TEXT_FIELDS, read_card

HERE = Path(__file__).parent
split = sys.argv[1] if len(sys.argv) > 1 else "test"
FIELDS = [*TEXT_FIELDS, "qr_code"]


def norm(s):
    return re.sub(r"\s+", "", str(s)).lower()


cards = [json.loads(line) for line in open(HERE / "data" / "metadata.jsonl")]
cards = [c for c in cards if c["split"] == split]
if not cards:
    sys.exit(f"no cards in split '{split}'")

correct = {f: 0 for f in FIELDS}
mistakes = []
start = time.perf_counter()
for c in cards:
    img = cv2.imread(str(HERE / "data" / c["image"]))
    fields, _ = read_card(img)
    fields = fields or {f: "" for f in FIELDS}
    truth = {**{f: c[f] for f in TEXT_FIELDS}, "qr_code": c["qr_payload"]}
    for f in FIELDS:
        if norm(fields[f]) == norm(truth[f]):
            correct[f] += 1
        else:
            mistakes.append((c["stem"], f, truth[f], fields[f]))
elapsed = time.perf_counter() - start

n = len(cards)
print(f"\n{split} split: {n} cards, {elapsed / n:.2f} s per card\n")
print(f"  {'field':<12}{'correct':>9}{'accuracy':>10}")
print("  " + "-" * 31)
for f in FIELDS:
    print(f"  {f:<12}{correct[f]:>5}/{n:<3}{correct[f] / n:>10.0%}")
total = sum(correct.values())
print("  " + "-" * 31)
print(f"  {'all fields':<12}{total:>5}/{n * len(FIELDS):<3}{total / (n * len(FIELDS)):>10.0%}")

if mistakes:
    print("\nmistakes (card, field, expected -> got):")
    for stem, f, want, got in mistakes:
        print(f"  {stem}  {f:<11} {want!r} -> {got!r}")
