"""Architecture: the Databricks components behind the two-tower recommender, in the style of the real-time search
architecture diagram. Writes architecture.svg next to this script (2x .png with --export).

  uv run --no-project --with fonttools --with brotli python make_architecture.py [--png] [--export]

The full end-state architecture, three zones: offline training along the bottom, starting from historical data in
Delta (catalog, users, events) -> Feature Store -> AI Runtime -> registry -> batch scoring of the item tower;
recommendation serving (a Model Serving endpoint with automatic feature lookup and the user tower, Lakebase below
the lookup, AI Search below the tower); and real-time features (Kafka -> Spark Real-Time Mode -> Lakebase; Kafka
also feeds Delta in micro-batches). The
recommendation caller sits on top and sends user_id, session_id and the cart. Flows: request-time, models + item
vectors, real-time session, Delta batch, colored like the time scales in make_starter_two_tower.py.
build(theme, upto=n) draws the first n of STEPS build-up steps (make_explainer.py uses them for its architecture
slide); the default draws everything.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, node_height  # noqa: E402

APPS, KAFKA = "apps-icon-full-color.svg", ("apache-kafka-logo.png", 500 / 812)
RTM, LAKEBASE = "primary-icon-orange-accelerator-aware-scheduler.svg", "lakebase-icon-full-color.svg"
SERVING, DELTA = "primary-icon-orange-productionize.svg", "primary-icon-orange-delta-table.svg"
FS, AIR = "primary-icon-orange-feature-store.svg", "ai-runtime-icon-full-color.svg"
MLFLOW = ("mlflow-logo-black-rgb.svg", 954 / 408)
N1 = node_height(1)


STEPS = 7  # build-up order for the explainer deck; build(upto=STEPS) is the full diagram
# 1 recommendation caller · 2 offline training (minus batch scoring): the historical catalog, users and events are
# the foundation · 3 the user tower endpoint · 4 batch scoring + AI Search
# 5 Lakebase (+ materialize) · 6 the real-time features box: Kafka + Spark Real-Time Mode (+ micro-batch ingest)
# 7 automatic feature lookup and the top 10 back to the caller


def box(x, y, w, h=N1):
    """Geometry of a node, as d.node returns it, without drawing it (for arrows to parts drawn in a later step)."""
    return y, y + h, y + h / 2, x, x + w


def build(theme, upto=STEPS):
    W, H = 1200, 690
    # flow colors follow make_starter_two_tower.py's time scales (request slate, real-time blue, batch amber);
    # the theme assigns them in order, so the order here is what keeps them matched
    d = Diagram(W, H, theme, flows={"request": "request-time", "models": "models + item vectors",
                                    "session": "real-time session", "batch": "Delta batch (daily)"})
    widest = max(d.title_width(t, 14) for _, t in d.flows.values())
    d.legend(top=28, right=W - 48 - widest - 40)  # top left: the return arrow runs along the top right

    ZT, ZB = 110, 425              # real-time + serving zones, top / bottom
    CT, CB = 470, 670              # offline training zone
    R1, R2, T = 232, 362, 592      # row mids: upper zones, training row

    def node(step, icon, name, x, y, w, *lines):
        if upto >= step:
            d.node(icon, name, x, y, w, *lines)
        return box(x, y, w)

    # 1 · the caller
    app = node(1, APPS, "Recommendation caller", 380, 20, 400, "user_id · session_id · items in cart")

    # 2 · offline training, minus batch scoring: starts from historical data already in Delta
    if upto >= 2:
        d.container(40, CT, 1120, CB - CT, "flow:batch", "OFFLINE TRAINING")
    delta = node(2, DELTA, "Delta tables", 60, T - N1 / 2, 215, "catalog · users · event history")
    fs = node(2, FS, "Feature Store", 305, T - N1 / 2, 210, "point-in-time training set")
    air = node(2, AIR, "AI Runtime", 545, T - N1 / 2, 215, "train both towers on GPU")
    reg = node(2, MLFLOW, "registry", 790, T - N1 / 2, 170, "Unity Catalog")
    if upto >= 2:
        d.arrow(f"M{delta[4]} {T} H{fs[3] - HEAD}", "batch")
        d.arrow(f"M{fs[4]} {T} H{air[3] - HEAD}", "batch")
        d.arrow(f"M{air[4]} {T} H{reg[3] - HEAD}", "models")

    # 3 · serving: the Model Serving endpoint is the runtime box the user tower (and later the lookup) run in
    if upto >= 3:
        d.container(600, ZT, 560, ZB - ZT, "flow:request")
        zone = "RECOMMENDATION SERVING"  # right-aligned: the caller's arrow into the lookup runs down the left side
        d.title(1140 - d.title_width(zone, 18), ZT + 30, zone, "flow:request", "start", size=18)
        d.box(620, 160, 520, 135, fill="node_fill", stroke="line", dash=True)
        name = "Model Serving · user tower endpoint"  # top right, clear of the caller's arrow into the lookup
        nx = 1124 - d.title_width(name, 14)
        d.img(SERVING, nx - 26, 168, 20)
        d.title(nx, 184, name, anchor="start", size=14)
    tower = node(3, None, "User tower", 900, 200, 220, "features + cart → query vector")
    if upto >= 3:
        d.arrow(f"M880 {reg[0]} V{295 + HEAD}", "models")
        d.label(886, 450, "user tower", anchor="start")

    # 4 · batch scoring + AI Search (the tower queries it; the top 10 goes back to the caller in step 7)
    batch = node(4, None, "Batch scoring", 990, T - N1 / 2, 150, "item tower → vectors")
    search = node(4, None, "AI Search", 900, R2 - N1 / 2, 220, "item vectors · skips cart items")
    if upto >= 4:
        d.arrow(f"M{reg[4]} {T} H{batch[3] - HEAD}", "models")
        d.arrow(f"M1065 {batch[0]} V{search[1] + HEAD}", "models")
        d.label(1071, 450, "item vectors", anchor="start")
        d.varrow(1010, tower[1], search[0], "request")

    # 5 · Lakebase, with the batch features materialized into it
    lake = node(5, LAKEBASE, "Lakebase", 640, R2 - N1 / 2, 220, "online feature store")
    if upto >= 5:
        d.arrow(f"M480 {fs[0]} V448 H750 V{lake[1] + HEAD}", "batch")
        d.label(490, 442, "materialize", anchor="start")

    # 6 · the real-time features box: Kafka takes the caller's clicks and carts, Spark Real-Time Mode turns them into
    # session features in Lakebase, and the same events land in Delta in micro-batches (one source for both)
    if upto >= 6:
        d.container(40, ZT, 520, ZB - ZT, "flow:session", "REAL-TIME FEATURES")
    kafka = node(6, KAFKA, "Apache Kafka", 140, R1 - N1 / 2, 300, "clickstream events topic")
    rtm = node(6, RTM, "Spark Real-Time Mode", 140, R2 - N1 / 2, 300, "session Feature Views pipeline")
    if upto >= 6:
        d.varrow(410, app[1], kafka[0], "session")
        d.label(420, 101, "clicks · carts", anchor="start")
        d.arrow(f"M{kafka[3]} {R1} H25 V{T} H{delta[3] - HEAD}", "session")
        d.label(30, 452, "micro-batch ingest", anchor="start")
        d.varrow(290, kafka[1], rtm[0], "session")
        d.arrow(f"M{rtm[4]} {R2} H{lake[3] - HEAD}", "session")
        d.label((rtm[4] + lake[3]) / 2, R2 - 8, "< 1 s")

    # 7 · the request: keys + cart into the automatic feature lookup, which feeds the user tower; top 10 back
    look = node(7, None, "Automatic feature lookup", 640, 200, 220, "user · session · cart features")
    if upto >= 7:
        d.varrow(750, app[1], look[0], "request")
        d.label(760, 101, "keys + cart", anchor="start")
        d.varrow(750, lake[0], look[1], "request")
        d.arrow(f"M{look[4]} {look[2]} H{tower[3] - HEAD}", "request")
        d.arrow(f"M{search[4]} {R2} H1180 V{app[2]} H{app[4] + HEAD}", "request")  # top 10 back: closes the loop
        d.label(1174, 101, "top 10", anchor="end")
    return d


if __name__ == "__main__":
    opt = args(Path(__file__).resolve().parent / "architecture.svg")
    build(opt.theme).save(opt.out, png=opt.png, export=opt.export)
