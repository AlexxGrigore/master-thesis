"""The synthetic AO36 dataset (datasets/synthetic/ao36_study): both variants, theta* seed 20260921.

Kept as the recorded recipe; the logic lives in `gen_study_dataset.py`.

Usage
-----
    python gen_ao36_dataset.py            # == gen_study_dataset.py AO36 --seed 20260921
    python gen_ao36_dataset.py --force    # regenerate, same theta*
"""
from __future__ import annotations

import pathlib
import sys

_here = pathlib.Path(__file__).resolve().parent
if str(_here) not in sys.path:
    sys.path.insert(0, str(_here))

import gen_study_dataset  # noqa: E402

if __name__ == "__main__":
    sys.argv = [sys.argv[0], "AO36", "--seed", "20260921", "--variants", "defl_free",
                "defl_block"] + (["--force"] if "--force" in sys.argv else [])
    gen_study_dataset.main()
