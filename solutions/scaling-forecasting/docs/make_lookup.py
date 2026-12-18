"""Builds docs/lookup.svg: the automatic feature join. The router was logged with a feature spec, so whichever host
runs it, fe.score_batch (reads the Delta feature table) or a Model Serving endpoint (reads the Lakebase online
store), joins each group's model_json onto key-only input before predict. The registered model is drawn as its two
parts: the feature spec drives the join (dashed band), the router code runs as predict. Offline and online each get
their own container; the registered model sits between them, outside both, because both share it.

Uses the diagramsmith skill. Run from solutions/scaling-forecasting/:
  uv run --no-project --with fonttools --with brotli python docs/make_lookup.py [--theme databricks] [--png] [--export]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402

DELTA, FEATURES = "primary-icon-orange-delta-table.svg", "primary-icon-orange-feature-store.svg"
LAKEBASE = "lakebase-icon-full-color.svg"
MLFLOW = ("mlflow-logo-black-rgb.svg", 954 / 408)

opt = args(Path(__file__).parent / "lookup.svg")
# flow order sets color: data navy, model red. Red is kept for what the feature spec adds: these arrows and the
# model_json column, so headings and host names stay in text color
d = Diagram(1400, 814, opt.theme, flows={
    "data": "request and data",
    "model": "from the registered model",
})
OFFLINE, ONLINE = "flow:0", "flow:2"  # the halves borrow the theme's first and third flow colors (navy, blue)

C_X, C_W = 8, 1384  # containers: full width
OFF_C, ON_C = (14, 332), (484, 314)  # container y, height
X_IN, X_OUT = 35, 1135  # input and forecast columns
HOST = (275, 810)  # host lane x, width
LANE_H, ON_LANE_H = 222, 175  # the online lane holds one row, so it is shorter
B_TOP, O_TOP = 108, 526  # host lane tops
OFF, ON = B_TOP + 138, O_TOP + 86  # lane mid-lines (the online lane is mirrored: band at the top)
X_LOOK, X_ROWS, X_ROUTER = 290, 545, 870  # columns inside each host
LW, TW, RW = 220, 290, 200  # lookup, table, router widths
STORE_X = X_LOOK + LW - 50  # store arrows run here, clear of the band's label




def heading(x, y, name, sub=None):
    d.title(x, y, name, "text", "start")
    if sub:
        d.sub(x, y + 19, sub, anchor="start")


# the legend sits in a notch cut from the offline container's top-right corner
legend_x = d.legend(top=32)
d.container(C_X, OFF_C[0], C_W, OFF_C[1], OFFLINE, "OFFLINE · BATCH SCORING", notch=(legend_x - 20, 52))
d.container(C_X, ON_C[0], C_W, ON_C[1], ONLINE, "ONLINE · REAL-TIME SERVING")

# --- input and output columns, one table per half ------------------------------------------------------------------
KEYS = ["group_name", "horizon"]
heading(X_IN, B_TOP + 30, "INPUT", "keys only")
heading(X_IN, O_TOP + 30, "INPUT", "keys only")
keys_off = d.table(X_IN, OFF, KEYS, [110, 80], [["g07", "14"], ["g19", "14"], ["g42", "14"], ["…", "…"]])
keys_on = d.table(X_IN, ON, KEYS, [110, 80], [["g42", "14"]])

OUT = ["group_name", "timestamp", "forecast"]
# timestamp and forecast are arrays, one value per horizon step: show the first value of each
OUT_W = [80, 85, 65]
heading(X_OUT, B_TOP + 30, "FORECASTS")
heading(X_OUT, O_TOP + 30, "FORECASTS")
out_off = d.table(X_OUT, OFF, OUT, OUT_W, [["g07", "[01:00, …]", "[41.2, …]"], ["g19", "[01:00, …]", "[17.8, …]"],
                                          ["g42", "[01:00, …]", "[63.5, …]"], ["…", "…", "…"]])
out_on = d.table(X_OUT, ON, OUT, OUT_W, [["g42", "[01:00, …]", "[63.5, …]"]])

# --- one lane per host: [automatic join: lookup → enriched rows] → router ------------------------------------------
FULL = ["group_name", "horizon", "model_json"]


def host(top, mid, name, lookup_line, rows, rows_label, keys, out, mirror=False, lane_h=LANE_H):
    """mirror: host name at the bottom right instead of the top right, so arrows from the registered model above
    don't cross it. Either way the store's arrow into the lookup stays clear of it."""
    d.panel(HOST[0], top, HOST[1], lane_h, "")
    d.title(HOST[0] + HOST[1] - 20, top + lane_h - 16 if mirror else top + 30, name, "text", "end")
    # the band: what the feature spec makes the host do, with no code from the caller
    band = (X_LOOK - 8, top + (12 if mirror else 44), X_ROWS + TW + 8 - (X_LOOK - 8), lane_h - 56)
    d.box(*band, fill="panel_fill", stroke="line", dash=True)
    d.title(band[0] + 10, band[1] + 22, "Automatic join", anchor="start", size=14)
    look = d.node(FEATURES, "Feature lookup", X_LOOK, centered(mid, node_height(1)), LW, lookup_line)
    full = d.table(X_ROWS, mid, FULL, [100, 70, 120], rows, hi=2)
    if rows_label:
        d.label(X_ROWS + TW / 2, full[0] - 12, rows_label)
    router = d.node(MLFLOW, "Router", X_ROUTER, centered(mid, node_height(1)), RW, "predict")
    d.arrow(f"M{keys[4]} {mid} H{X_LOOK - HEAD}", "data")
    d.arrow(f"M{look[4]} {mid} H{X_ROWS - HEAD}", "data")
    d.arrow(f"M{full[4]} {mid} H{X_ROUTER - HEAD}", "data")
    d.arrow(f"M{router[4]} {mid} H{out[3] - HEAD}", "data")
    return band, look, router


b_band, look_off, router_off = host(
    B_TOP, OFF, "fe.score_batch", "join on group_name",
    [["g07", "14", "{g07's model}"], ["g19", "14", "{g19's model}"], ["g42", "14", "{g42's model}"],
     ["…", "…", "…"]], "what predict receives", keys_off, out_off)
o_band, look_on, router_on = host(
    O_TOP, ON, "Model Serving endpoint", "point lookup on group_name",
    [["g42", "14", "{g42's model}"]], None, keys_on, out_on, mirror=True, lane_h=ON_LANE_H)

# --- each half's store, outside its host: Delta above the batch lane, Lakebase below the online lane ---------------
# beside the container title (which ends left of it), so the offline half has no empty band at the top
delta = d.node(DELTA, "Delta feature table", X_LOOK, OFF_C[0] + 12, LW, "one model per group")
lakebase = d.node(LAKEBASE, "Lakebase online store", X_LOOK, O_TOP + ON_LANE_H + 16, LW,
                  "synced from the Delta table")
d.varrow(STORE_X, delta[1], look_off[0], "data")
d.varrow(STORE_X, lakebase[0], look_on[1], "data")

# --- the registered model, between the halves and outside both: the spec drives the join, the code runs predict ----
GAP_TOP, GAP_BOT = OFF_C[0] + OFF_C[1], ON_C[0]
PKG_H = node_height(2) + 24
pkg_x, pkg_w = X_ROWS - 12, X_ROUTER + RW + 12 - (X_ROWS - 12)
mid_gap = (GAP_TOP + GAP_BOT) / 2
pkg_y = mid_gap - PKG_H / 2
d.box(pkg_x, pkg_y, pkg_w, PKG_H)
iw = 22 * MLFLOW[1]
d.img(MLFLOW[0], pkg_x - 16 - iw, mid_gap - 40, 22, MLFLOW[1])
d.title(pkg_x - 16, mid_gap + 2, "Registered model in UC", anchor="end")
d.sub(pkg_x - 16, mid_gap + 22, "router@prod · MLflow pyfunc", anchor="end")
SUB_Y = pkg_y + 12
spec = d.node(FEATURES, "Feature spec", X_ROWS, SUB_Y, TW, "model_json by group_name",
              "saved by fe.log_model(training_set=…)")
code = d.node(None, "Router code", X_ROUTER, SUB_Y, RW, "deserialize, then forecast", h=node_height(2))
# spec → each lane's join band; code → each lane's router
sx, cx = X_ROWS + TW / 2, X_ROUTER + RW / 2
d.varrow(sx, spec[0], b_band[1] + b_band[3], "model")
d.varrow(sx, spec[1], o_band[1], "model")
d.varrow(cx, code[0], router_off[1], "model")
d.varrow(cx, code[1], router_on[0], "model")

d.save(opt.out, png=opt.png, export=opt.export)
