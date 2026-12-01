"""Download UCI Online Retail II and convert it to a compact parquet file.

Source: Chen, D. (2012). Online Retail II [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5CG6D  (CC BY 4.0)

Uses urllib (not requests) because `requests` fails SSL verification on this machine.
"""
from __future__ import annotations

import io
import ssl
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = RAW / "online_retail_ii.parquet"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    zip_path = RAW / "online_retail_ii.zip"
    if not zip_path.exists():
        print(f"Downloading {URL} ...")
        ctx = ssl.create_default_context()
        with urllib.request.urlopen(URL, context=ctx, timeout=300) as r:
            zip_path.write_bytes(r.read())
    print(f"zip size: {zip_path.stat().st_size / 1e6:.1f} MB")

    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".xlsx")]
        print("archive contains:", zf.namelist())
        xbytes = zf.read(names[0])

    # The workbook has two sheets: Year 2009-2010 and Year 2010-2011.
    sheets = pd.read_excel(io.BytesIO(xbytes), sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    # The two sheets overlap on 2010-12-01..2010-12-09; keep the overlap only once
    # (from the second sheet) so those days are not double counted.
    parts = []
    for name, sh in sheets.items():
        sh = sh.assign(sheet=name)
        parts.append(sh)
    first, second = parts[0], parts[1]
    overlap_start = second["InvoiceDate"].min().normalize()
    first = first[first["InvoiceDate"] < overlap_start]
    df = pd.concat([first, second], ignore_index=True)
    print(f"sheets: {list(sheets)}; overlap from {overlap_start.date()} kept once")
    df["Customer ID"] = df["Customer ID"].astype("Float64")
    df["Description"] = df["Description"].astype("string")
    df["Country"] = df["Country"].astype("string")
    df.to_parquet(OUT, index=False)
    print(f"rows: {len(df):,}  -> {OUT}")


if __name__ == "__main__":
    sys.exit(main())
