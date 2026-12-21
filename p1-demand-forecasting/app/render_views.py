"""Draw the GridCast screens as PNGs from the model trained on made-up feeders.

    python scripts/reproduce.py --synthetic     # once, to train the demo model
    python app/render_views.py                  # writes docs/screenshots/*.png

The deck's prototype slide uses these, so no browser is needed. Only made-up feeders appear.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridcast.views import render_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "docs" / "screenshots"))
args = ap.parse_args()
info = render_all(ROOT, Path(args.out_dir))
print(json.dumps(info, indent=1))
