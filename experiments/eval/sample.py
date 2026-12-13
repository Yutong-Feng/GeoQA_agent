"""Draws the evaluation sample: a fixed number of bundled-data questions per difficulty, at random with a fixed seed.

The draw happens before any reading is written, so no question is picked for being easy to validate.

Usage: python sample.py <audit.csv> <out.csv>
"""

import sys

import pandas as pd

PER_LEVEL = 4
SEED = 20261204

t = pd.read_csv(sys.argv[1])
s = pd.concat([g.sample(PER_LEVEL, random_state=SEED) for _, g in t[t["bundled"]].groupby("difficulty")])
s.to_csv(sys.argv[2], index=False)
for r in s.itertuples():
    print(f"{r.id:50} {r.difficulty:8} {r.category:13} {r.purpose:22} {r.files}")
