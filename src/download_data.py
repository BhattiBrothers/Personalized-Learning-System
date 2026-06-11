"""Downloads UCI Student Performance dataset and saves to data/raw/."""
import zipfile, io, sys
from pathlib import Path
import requests

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"
RAW.mkdir(parents=True, exist_ok=True)

URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

def download():
    print("Downloading UCI Student Performance dataset...")
    r = requests.get(URL, timeout=60)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for name in z.namelist():
            if name.endswith(".csv") or name.endswith(".txt"):
                z.extract(name, RAW)
                print(f"  Extracted: {name}")
    print(f"Done. Files in {RAW}:")
    for f in RAW.rglob("*"):
        if f.is_file():
            print(f"  {f.name}  ({f.stat().st_size:,} bytes)")

if __name__ == "__main__":
    download()
