"""Downloads the geoanswer benchmark from Hugging Face into data/, in the layout the experiment scripts read.

data/geoanswer_v2/    <- Single/, Meidum/, Complex/, source_data/   (307 questions at the pinned revision)
data/geoanswer_main/  <- previous/1125/* at its root, plus previous/new200, new100 and 1111 as subfolders
data/geoanswer_bench/  <- "Singapore GeoData/" (607 questions), "World Bank Open Data/" and "Our World in Data/"
                         (60 each), with their snapshots

Usage: python get_data.py      (needs `pip install huggingface_hub`)
"""

import shutil
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1] / "data"
# The benchmark keeps changing, so the download is pinned to the revision every frozen reading was written against.
REVISION = "6cd21c976d2af511948a4d05ffcf541cf8a75602"
# The three subsets of the paper's benchmark entered later, so they have their own pin.
BENCH_REVISION = "8673b75aa54dd983dc288a1a1e7880b40eb3cb98"
BENCH = ("Singapore GeoData", "World Bank Open Data", "Our World in Data")
raw = Path(snapshot_download("Windmi1l/geoanswer", repo_type="dataset", revision=REVISION, local_dir=ROOT / "_hf"))

v2 = ROOT / "geoanswer_v2"
for name in ("Single", "Meidum", "Complex", "source_data"):
    shutil.copytree(raw / name, v2 / name, dirs_exist_ok=True)

main = ROOT / "geoanswer_main"
shutil.copytree(raw / "previous" / "1125", main, dirs_exist_ok=True)
for name in ("new200", "new100", "1111"):
    shutil.copytree(raw / "previous" / name, main / name, dirs_exist_ok=True)
snapshot_download("Windmi1l/geoanswer", repo_type="dataset", revision=BENCH_REVISION,
                  allow_patterns=[f"{name}/*" for name in BENCH], local_dir=ROOT / "geoanswer_bench")
print("data ready under", ROOT)
