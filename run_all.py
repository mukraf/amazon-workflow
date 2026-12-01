"""Reproduce every result from scratch:  python run_all.py   (about 30 minutes on a laptop)"""
import subprocess
import sys

STEPS = [
    ["-m", "src.download_data"],        # UCI Online Retail II -> data/raw/online_retail_ii.parquet
    ["-m", "src.data"],                 # daily workload series
    ["notebooks/build_notebooks.py"],   # EDA notebook + figures
    ["-m", "src.forecast"],             # rolling-origin backtest
    ["-m", "src.evaluate"],             # plans replayed against actual demand + sensitivity
    ["-m", "src.report"],               # figures + headline numbers
    ["-m", "src.eval_assistant"],       # parser accuracy (Claude if a key is set, else rules)
    ["-m", "pytest", "-q"],
]

for step in STEPS:
    print(">>", " ".join(step), flush=True)
    subprocess.run([sys.executable, *step], check=True)
