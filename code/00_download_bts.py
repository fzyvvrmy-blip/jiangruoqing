"""Download the BTS marketing-carrier files. Run with Python 3 and requests."""
import csv
import hashlib
import io
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


DATA = Path(__file__).resolve().parents[1] / "data"
RAW = DATA / "raw"
PREFIX = "https://transtats.bts.gov/PREZIP/On_Time_Marketing_Carrier_On_Time_Performance_Beginning_January_2018"
MONTHS = [(2023, 12)] + [(2024, month) for month in range(1, 13)]


def inspect_archive(path, year, month):
    with zipfile.ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        with archive.open(member) as stream:
            header = next(csv.reader([stream.readline().decode("utf-8-sig")]))
            if not {"FlightDate", "Origin", "Dest", "Cancelled", "ArrDelay"}.issubset(header):
                raise ValueError(f"Unexpected columns: {header[:25]}")
            # Reading through EOF also verifies the CSV's ZIP checksum.
            counts = {}
            for line in stream:
                if line.strip():
                    period = line.split(b",", 3)
                    key = (period[0].strip(b'"'), period[2].strip(b'"'))
                    counts[key] = counts.get(key, 0) + 1
            if len(counts) != 1 or tuple(map(int, next(iter(counts)))) != (year, month):
                raise ValueError(f"Unexpected periods in {member}: {counts}")
    return sum(counts.values()), header


def download(period):
    year, month = period
    url = f"{PREFIX}_{year}_{month}.zip"
    path = RAW / f"bts_marketing_{year}_{month:02d}.zip"
    partial = path.with_suffix(".part")
    for attempt in range(4):
        try:
            if not path.exists():
                with requests.get(url, stream=True, timeout=(15, 90)) as response:
                    response.raise_for_status()
                    with partial.open("wb") as out:
                        for chunk in response.iter_content(1024 * 256):
                            out.write(chunk)
                rows, header = inspect_archive(partial, year, month)
                partial.replace(path)
            else:
                rows, header = inspect_archive(path, year, month)
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            print(path.name, rows, flush=True)
            return [path.name, rows, path.stat().st_size, digest, url], header
        except (requests.RequestException, zipfile.BadZipFile) as error:
            if attempt == 3 or path.exists():
                raise
            print(path.name, error, flush=True)
            time.sleep(2 ** attempt)


if __name__ == "__main__":
    RAW.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(download, MONTHS))
    if any(header != results[0][1] for _, header in results):
        raise ValueError("Monthly schemas differ")
    manifest = DATA / "manifest.csv"
    with manifest.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["file", "rows", "bytes", "sha256", "source"])
        writer.writerows(record for record, _ in results)
    manifest.with_suffix(".tmp").replace(manifest)
