"""Builds docs/ops.svg: the operating loop around the router. Training backtests to pick the horizon (and so the
retrain cadence), fits a challenger per group, and scores challenger and champion on a holdout neither has seen; only
groups where the challenger wins are merged into the feature table, so the router endpoint is never redeployed.
Retraining runs on a schedule: once per backtested horizon.

Uses the diagramsmith skill. Run from solutions/scaling-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_ops.py [--theme databricks] [--png] [--export]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402

DELTA, SERVING = "primary-icon-orange-delta-table.svg", "primary-icon-orange-productionize.svg"
SPARK = ("apache-spark-logo.svg", 414 / 215)

opt = args(Path(__file__).parent / "ops.svg")
d = Diagram(1170, 506, opt.theme, flows={
    "models": "models and forecasts",
    "trigger": "retrain trigger",
    "horizon": "backtested horizon",
})

TOP, PH = 20, 300
P1, P2, P3 = (20, 470), (520, 380), (930, 220)  # panel x, width
UPPER, LOWER = 172, 262  # row mid-lines inside the top panels
H1, H2 = node_height(1), node_height(2)

d.panel(P1[0], TOP, P1[1], PH, "1 · TRAIN")
d.panel(P2[0], TOP, P2[1], PH, "2 · VALIDATE")
d.panel(P3[0], TOP, P3[1], PH, "3 · SERVE")

# --- 1 · train: backtest picks the horizon, then fit a challenger per group -----------------------------------------
back = d.node(None, "Backtest", 35, centered(UPPER, H2), 210, "rolling origin over", "cutoffs × horizons")
fit = d.node(SPARK, "Fit challengers", 265, centered(UPPER, H2), 210, "one model per group", "on data before holdout")
d.arrow(f"M{back[4]} {UPPER} H{fit[3] - HEAD}", "horizon")

# --- 2 · validate: the holdout is the latest data, newer than either model's training data --------------------------
TL_X, TL_W = 535, 350
T_CHAMP, T_CHAL = TL_X + 150, TL_X + 270  # where each model's training data ends


def bar(y, x2, text, fill="tint_cool_fill", stroke="panel_stroke", x1=TL_X):
    d.box(x1, y, x2 - x1, 20, fill=fill, stroke=stroke, rx=4)
    d.sub((x1 + x2) / 2, y + 14, text, "text")


bar(58, T_CHAMP, "champion's training data")
bar(82, T_CHAL, "challenger's training data")
bar(106, TL_X + TL_W, "holdout", "tint_warm_fill", "tint_warm_stroke", x1=T_CHAL)
d.sub(T_CHAL - 8, 120, "latest data, unseen by both", anchor="end")

chal = d.node(None, "Challenger", 535, centered(UPPER, H1), 170, "fit just now")
champ = d.node(DELTA, "Champion", 715, centered(UPPER, H1), 170, "current feature row")
comp = d.node(None, "Score the holdout", 535, centered(LOWER, H2), 350, "error per group, both models",
              "keep the challenger only where it wins")
d.arrow(f"M{fit[4]} {UPPER} H{chal[3] - HEAD}", "models")
d.varrow(620, chal[1], comp[0], "models")
d.varrow(800, champ[1], comp[0], "models")

# --- 3 · serve: winners merge into the feature table; the router endpoint reads them without a redeploy ------------
ft = d.node(DELTA, "Feature table", 945, centered(UPPER, H1), 190, "merge the winners")
ep = d.node(SERVING, "Router endpoint", 945, centered(LOWER, H2), 190, "reads it via Lakebase", "never redeployed")
BUS = (P2[0] + P2[1] + P3[0]) / 2
d.arrow(f"M{comp[4]} {LOWER} H{BUS} V{UPPER} H{ft[3] - HEAD}", "models")
d.varrow(1040, ft[1], ep[0], "models")

# --- scheduled retraining: a lane under train, title at the bottom since arrows arrive from above ------------------
L_TOP, L_H = 346, 140
L_MID = L_TOP + 50
d.box(P1[0], L_TOP, P1[1], L_H, fill="panel_fill", stroke="panel_stroke", rx=14)
d.title(P1[0] + 20, L_TOP + L_H - 14, "SCHEDULED RETRAINING", "accent", "start")
sched = d.node(None, "On schedule", 35, centered(L_MID, H2), 210, "Lakeflow Job, once", "per backtested horizon")

d.varrow(140, back[1], sched[0], "horizon")
d.label(148, (back[1] + sched[0]) / 2 + 4, "sets the cadence", anchor="start")
d.arrow(f"M{sched[4]} {L_MID} H{(fit[3] + fit[4]) / 2} V{fit[1] + HEAD}", "trigger")

d.legend(top=L_TOP + 30)
d.save(opt.out, png=opt.png, export=opt.export)
