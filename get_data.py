"""Download the M5 (Walmart) dataset into ./data.

Source: Nixtla's public mirror of the M5 competition files.
Alternatively, download from https://www.kaggle.com/c/m5-forecasting-accuracy/data
and place calendar.csv, sell_prices.csv and sales_train_evaluation.csv in ./data.
"""
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://github.com/Nixtla/m5-forecasts/raw/main/datasets/m5.zip"
NEEDED = {"calendar.csv", "sell_prices.csv", "sales_train_evaluation.csv"}

def main() -> None:
    out = Path(__file__).parent / "data"
    out.mkdir(exist_ok=True)
    if all((out / f).exists() for f in NEEDED):
        print("Data already present in", out)
        return
    print("Downloading M5 (~50 MB)...")
    with urllib.request.urlopen(URL) as r:
        zf = zipfile.ZipFile(io.BytesIO(r.read()))
    for name in zf.namelist():
        if Path(name).name in NEEDED:
            (out / Path(name).name).write_bytes(zf.read(name))
    print("Saved:", sorted(p.name for p in out.glob("*.csv")))

if __name__ == "__main__":
    main()
