"""Builds docs/jobs.svg: backtesting sets the retrain schedule. The backtest is experimentation, not a job: a rolling
origin over several cutoffs and horizons gives error by horizon, and the longest horizon whose error is still
acceptable becomes H. One Lakeflow Job retrains every H: it fits a challenger per group, scores it against the
champion on the latest data neither has seen, and merges only the winners into the feature table, so the router
endpoint is never redeployed.

The accent (red) is kept for H: the chosen column of the backtest table and the arrow that sets the schedule.

Uses the diagramsmith skill. Run from solutions/scaling-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_jobs.py [--theme databricks] [--png] [--export]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402

DELTA, SERVING = "primary-icon-orange-delta-table.svg", "primary-icon-orange-productionize.svg"

opt = args(Path(__file__).parent / "jobs.svg")
d = Diagram(1440, 306, opt.theme, flows={
    "data": "task order, data",
    "config": "horizon H, from the backtest",
})

TOP, PH = 56, 230  # the legend sits above the panels, top right
R = TOP + 145  # task row mid-line
H1, H2 = node_height(1), node_height(2)

# --- experimentation: not a job. The backtest gives error by horizon; the chosen column is H ---------------------
d.box(20, TOP, 450, PH, fill="panel_fill", stroke="line", rx=14, dash=True)
d.title(40, TOP + 30, "EXPERIMENTATION", "text", "start")
back = d.node(None, "Backtest", 35, centered(R, H2), 170, "rolling origin over", "cutoffs × horizons")
table = d.table(235, R, ["horizon", "7 d", "14 d", "28 d"], [70, 50, 50, 50],
                [["p50 MAE", "2.2", "2.4", "4.1"], ["p90 MAE", "3.1", "3.4", "6.8"]], hi=2)
d.label((table[3] + table[4]) / 2, table[0] - 12, "error by horizon: H = 14 d")
d.arrow(f"M{back[4]} {R} H{table[3] - HEAD}", "data")

# --- retrain job: fit → score → merge, every H -------------------------------------------------------------------
JX, TW, GAP = 500, 180, 45
d.panel(JX, TOP, 3 * TW + 2 * GAP + 50, PH, "RETRAIN JOB", "runs every H", name_color="text")
specs = [
    ("Fit challengers", ["one model per group", "on data before holdout"]),
    ("Score holdout", ["vs champion, on data", "neither has seen"]),
    ("Merge winners", ["winning groups only"]),
]
tasks = [d.node(None, name, JX + 25 + i * (TW + GAP), centered(R, node_height(len(lines))), TW, *lines)
         for i, (name, lines) in enumerate(specs)]
for a, b in zip(tasks, tasks[1:]):
    d.arrow(f"M{a[4]} {R} H{b[3] - HEAD}", "data")
d.arrow(f"M{table[4]} {R} H{tasks[0][3] - HEAD}", "config")

# --- serving: outside the job. The job only writes rows; the endpoint keeps running ------------------------------
SX, SW = JX + 3 * TW + 2 * GAP + 50 + 30, 210
d.panel(SX, TOP, SW, PH, "SERVING", tint="cool", name_color="text")
ft = d.node(DELTA, "Feature table", SX + 15, centered(TOP + 82, H1), SW - 30, "one row per group")
ep = d.node(SERVING, "Router endpoint", SX + 15, centered(TOP + 177, H2), SW - 30, "reads via Lakebase",
            "never redeployed")
BUS = SX - 15
d.arrow(f"M{tasks[2][4]} {R} H{BUS} V{TOP + 82} H{ft[3] - HEAD}", "data")
d.varrow(SX + SW / 2, ft[1], ep[0], "data")

d.legend(top=24)
d.save(opt.out, png=opt.png, export=opt.export)
