"""Download GRQA v1.4 from Zenodo and extract the five parameter files used here (~3.6 GB)."""
import shutil
import urllib.request
import zipfile

from .config import GRQA_URL, PARAMETERS, RAW_DIR


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = RAW_DIR / "GRQA_data_v1.4.zip"
    if not zip_path.exists():
        print(f"Downloading {GRQA_URL} (1.2 GB) ...")
        with urllib.request.urlopen(GRQA_URL) as r, open(zip_path, "wb") as f:
            shutil.copyfileobj(r, f)
    with zipfile.ZipFile(zip_path) as z:
        for p in PARAMETERS:
            target = RAW_DIR / f"{p}_GRQA.csv"
            if not target.exists():
                print(f"Extracting {p}")
                with z.open(f"GRQA_data/{p}_GRQA.csv") as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


if __name__ == "__main__":
    main()
