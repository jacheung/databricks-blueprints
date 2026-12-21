"""Training vs serving for the starter recommender (two-tower retrieval): what crosses between the two sides.
Writes train_vs_serve.svg (retrieval only) next to this script, or with_ranker/train_vs_serve.svg with --with-ranker
(the ranker version, stashed); 2x .png with --export.

  uv run --no-project --with fonttools --with brotli python make_train_vs_serve.py [--with-ranker] [--png] [--export]

Layout: feature groups on the left (tinted by source, as in make_starter_two_tower.py) feed both lanes through one
bus. Top lane trains offline; the middle row is the hand-off (registry -> item vector job -> index); the bottom lane
serves inside a Model Serving endpoint. Serving logs loop back under everything into the feature column. Badges 1-5
are the retraining order: towers, re-embed items, serve version N, log traffic, retrain the ranker on it.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagramsmith import HEAD, Diagram, args  # noqa: E402
from make_starter_two_tower import KEY, KIND, bucket  # noqa: E402

DELTA, LAKEBASE, SERVING, APPS, TRAIN = ("primary-icon-orange-delta-table.svg", "lakebase-icon-full-color.svg",
                                         "primary-icon-orange-productionize.svg", "apps-icon-full-color.svg",
                                         "primary-icon-orange-model-training.svg")
MLFLOW = ("mlflow-logo-black-rgb.svg", 954 / 408)

CALL = "accent"  # the fe.* calls you write: the only red text

FEATURES = (
    ("batch", "Item catalog + content", "product table · daily"),
    ("batch", "Fresh item stats", "clickstream · 7-day, daily"),
    ("batch", "History + profile", "orders · customers · daily"),
    ("realtime", "Session intent", "clickstream · streamed"),
    ("request", "Request context", "from the app · logged"),
)


def build(theme, ranker=True):
    """ranker=False: retrieval only. No ranker set / training / badge 5, the training lane loses its second row (so
    everything below moves up by DY), fresh item stats drop out, and the endpoint returns Vector Search's top 10."""
    W = 1400
    DY = 0 if ranker else -95
    # Red is kept for the fe.* calls you write, so no flow may be red: a placeholder takes the theme's red slot
    # (flow colors are assigned in order) and is dropped before the legend is drawn.
    d = Diagram(W, 830 + DY, theme, flows={"data": "features + candidates", "_red": "", "log": "logged traffic",
                                      "model": "models + item vectors"})
    d.flows.pop("_red")
    n = 5 if ranker else 4
    d.header("Train offline, serve online: the fe.* calls you write",
             f"Red: Feature Engineering SDK calls you write; Databricks runs the rest. Badges 1–{n} are the retraining order.")
    lx = d.legend()
    kx = lx - 190  # source key, left of the flow legend
    for i, (kind, text) in enumerate(KEY):
        y = 18 + 19 * i
        c = d.color(KIND[kind])
        d.out.append(f'<rect x="{kx}" y="{y}" width="26" height="14" rx="4" fill="{c}" fill-opacity="0.12" '
                     f'stroke="{c}" stroke-width="2"/>')
        d.title(kx + 36, y + 11, text, anchor="start", size=13)

    TOP, LANE_X, LANE_W = 96, 330, 1050
    C1, C2, C3, C4, CW = 350, 610, 880, 1150, 210  # column x, node width

    # --- Feature groups (left) -------------------------------------------------------------------------------------
    FB = 705 + DY  # bottom of the feature column and the serving lane
    features = [f for f in FEATURES if ranker or f[1] != "Fresh item stats"]
    d.panel(20, TOP, 270, FB - TOP, "FEATURE GROUPS", name_color="text")
    d.title(40, TOP + 56, "fe.create_feature", CALL, "start")
    d.sub(40, TOP + 76, "+ fe.create_stream for the Kafka source", color=CALL, anchor="start")
    bh, gap = 62, 14
    y = (TOP + 40 + FB) / 2 - (bh * len(features) + gap * (len(features) - 1)) / 2
    for kind, name, line in features:
        y = bucket(d, 35, y, 240, kind, name, "", [line]) + gap
    stem = (TOP + 40 + FB) / 2

    # --- Training lane ---------------------------------------------------------------------------------------------
    d.panel(LANE_X, TOP, LANE_W, 225 + DY, "TRAINING · OFFLINE", name_color="text")
    R1, R2 = 140, 235
    tt_set = d.node(None, "fe.create_training_set", C1, R1, CW, "point-in-time join", name_color=CALL)
    towers = d.node(TRAIN, "Train two towers", C2, R1, CW, "in-batch softmax + logQ")
    d.arrow(f"M{tt_set[4]} {tt_set[2]} H{towers[3] - HEAD}", "data")
    d.step(towers[3], towers[0], 1, "model")
    if ranker:
        rk_set = d.node(DELTA, "Ranker set", C1, R2, CW, "impressions + labels")
        ranker_t = d.node(TRAIN, "Train ranker", C3, R2, CW, "click < cart < purchase")
        d.arrow(f"M{rk_set[4]} {rk_set[2]} H{ranker_t[3] - HEAD}", "data")
        d.step(ranker_t[3], ranker_t[0], 5, "model")

    # --- Hand-off row: registry -> item vector job ----------------------------------------------------------------
    HY = 345 + DY
    reg = d.node(MLFLOW, "fe.log_model × 2", C2, HY, C3 + CW - C2,
                 "user tower + item tower, each with its feature spec · version N",
                 "registered in Unity Catalog; " + ("ranker versioned on its own" if ranker
                                                    else "item index rebuilt on every retrain"),
                 name_color=CALL)
    job = d.node(None, "fe.score_batch", C4, HY, CW, "item tower, keys only", "→ a vector for every item",
                 h=reg[1] - reg[0], name_color=CALL)
    d.varrow(towers[3] + CW / 2, towers[1], reg[0], "model")
    if ranker:
        d.varrow(ranker_t[3] + CW / 2, ranker_t[1], reg[0], "model")
    d.arrow(f"M{reg[4]} {reg[2]} H{job[3] - HEAD}", "model")
    d.label((reg[4] + job[3]) / 2, reg[2] - 10, "item tower")
    d.step(job[3] + 34, job[0], 2, "model")

    # --- Serving lane ----------------------------------------------------------------------------------------------
    ST = 450 + DY
    d.panel(LANE_X, ST, LANE_W, FB - ST, "SERVING · ONLINE", tint="cool", name_color="text")
    EX, EW, ET = 590, 520, 490 + DY
    d.box(EX, ET, EW, FB - 13 - ET, fill="panel_fill", stroke="panel_stroke", rx=12)
    d.img(SERVING, EX + 16, ET + 9, 20)
    d.title(EX + 44, ET + 25, "MODEL SERVING ENDPOINT · automatic feature lookup", "text", "start", size=14)
    S1, S2 = 528 + DY, 610 + DY
    store = d.node(None, "fe.materialize_features", C1, S1, EX - 15 - C1, "→ Lakebase online store",
                   "batch: cron · stream: < 1 s", "auto-joined by key at serving", h=S2 + 65 - S1, name_color=CALL)
    utower = d.node(None, "User tower", EX + 20, S1, EW - 40, "features → 64-d query vector")
    # retrieval only: the endpoint's second step just hands Vector Search's results back
    rank = (d.node(None, "Ranker", EX + 20, S2, EW - 40, "candidates + fresh features → top 10") if ranker
            else d.node(None, "Return results", EX + 20, S2, EW - 40, "top 10 by dot product → the app"))
    index = d.node(None, "Vector Search index", C4, S1, CW, "item vectors, version N")
    d.arrow(f"M{store[4]} {utower[2]} H{utower[3] - HEAD}", "data")
    if ranker:
        d.arrow(f"M{store[4]} {rank[2]} H{rank[3] - HEAD}", "data")
    d.arrow(f"M{utower[4]} {utower[2]} H{index[3] - HEAD}", "data")
    VX = index[3] + CW / 2
    d.arrow(f"M{VX} {index[1]} V{rank[2]} H{rank[4] + HEAD}", "data")
    d.label(VX + 10, (index[1] + rank[2]) / 2 + 8, "200 candidates" if ranker else "top 10", anchor="start")
    d.varrow(VX, job[1], index[0], "model")
    LX = EX + EW / 2 + 60  # registry -> endpoint, clear of the ranker -> app arrow below
    d.varrow(LX, reg[1], ET, "model")
    d.label(LX + 18, (reg[1] + ET) / 2 + 4, "user tower + ranker, version N" if ranker else "user tower, version N", anchor="start")
    d.step(LX, (reg[1] + ET) / 2, 3, "model")

    # Feature bus: one stem out of the feature column, an arm to each reader
    BUS = 310
    d.arrow(f"M290 {stem} H{BUS} V{tt_set[2]} H{tt_set[3] - HEAD}", "data")
    if ranker:
        d.arrow(f"M{BUS} {stem} V{rk_set[2]} H{rk_set[3] - HEAD}", "data")
    d.arrow(f"M{BUS} {stem} V{store[2]} H{store[3] - HEAD}", "data")

    # --- App and the feedback loop -------------------------------------------------------------------------------
    AY = 740 + DY
    app = d.node(APPS, "App", EX + EW / 2 - 110, AY, 220, "request in · top 10 out")
    d.varrow(EX + EW / 2, rank[1], app[0], "data")
    logs = d.node(DELTA, "Serving logs", 35, AY, 240, "impressions · clicks · requests")
    d.arrow(f"M{app[3]} {app[2]} H{logs[4] + HEAD}", "log")
    d.step((app[3] + logs[4]) / 2, app[2], 4, "log")
    d.varrow(155, logs[0], FB, "log")
    assert app[1] + 15 <= d.H, f"canvas too short: need {app[1] + 15}"
    return d


if __name__ == "__main__":
    # Retrieval only by default; --with-ranker regenerates the stashed ranker version into with_ranker/
    with_ranker = "--with-ranker" in sys.argv
    if with_ranker:
        sys.argv.remove("--with-ranker")
    here = Path(__file__).resolve().parent
    opt = args((here / "with_ranker" if with_ranker else here) / "train_vs_serve.svg")
    build(opt.theme, ranker=with_ranker).save(opt.out, png=opt.png, export=opt.export)
