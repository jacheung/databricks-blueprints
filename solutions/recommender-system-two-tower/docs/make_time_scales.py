"""The three time scales personalization features live on, on one schematic axis: long-term (daily batch), this
session, this moment. The timeline from make_feature_freshness.py on its own, for the README's opening section.
Writes time_scales.svg next to this script (2x .png with --export).

  uv run --no-project --with fonttools --with brotli python make_time_scales.py [--png] [--export]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagramsmith import Diagram, args  # noqa: E402
import make_feature_freshness as fresh  # noqa: E402

W, M, TT = 1200, 40, 40  # canvas width, side margin, top of the first lane


def build(theme):
    d = Diagram(W, TT + 3 * 50 + 2 + 38, theme)  # three 40 px lanes + 10 px gaps, then the tick labels
    fresh.draw_timeline(d, W, M, TT)
    return d


if __name__ == "__main__":
    opt = args(Path(__file__).resolve().parent / "time_scales.svg")
    build(opt.theme).save(opt.out, png=opt.png, export=opt.export)
