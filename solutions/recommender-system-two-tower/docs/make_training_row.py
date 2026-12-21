"""One training row for the two-tower model: the same columns a request gets at serving, joined as of the click.
Writes training_row.svg next to this script (and a 2x .png with --export).

  uv run --no-project --with fonttools --with brotli python make_training_row.py [--png] [--export]

The training-side mirror of make_request_anatomy.py, built from its table, band and key helpers so the two read as a
pair: same sample values, same source colors, same dashed lookup keys. A labeled click (keys + event_time + the
request fields logged at serving) goes through fe.create_training_set, which joins every feature as of event_time:
Delta feature tables as of their last refresh before the click, session features replayed from the stream's ingestion
table up to the click. The sources sit below the lane, feeding the lookup from underneath without crossing.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402
from make_request_anatomy import band, source_key, table  # noqa: E402

DELTA, TRAIN = "primary-icon-orange-delta-table.svg", "primary-icon-orange-model-training.svg"
CALL = "accent"  # the fe.* call you write: the only red text


def build(theme):
    W = 1400
    d = Diagram(W, 400, theme, flows={"data": "rows"})
    d.header("One training row: the same columns as a request, joined as of the click",
             "fe.create_training_set joins every feature as of event_time, so the model trains on what serving will see")
    source_key(d, W)

    GAP = 35
    T1, H1 = 96, 170
    M1 = T1 + 115
    d.panel(20, T1, W - 40, H1, "")
    d.title(W - 40, T1 + 30, "Training set · built offline", "text", "end")

    inp = table(d, 40, M1, [("session_id", 75), ("user_id", 65), ("product_id", 75), ("event_time", 70),
                            ("cart_ids", 80), ("hour", 45)],
                [["s_8f21", "u_1042", "512", "14:02:11", "[311, 87]", "14"]],
                kinds={0: "request", 1: "request", 4: "request", 5: "request"}, keys=(0, 1, 2))
    d.label((inp[3] + inp[4]) / 2, inp[0] - 12, "a logged click + its request fields")

    LK_W = 170
    full_cols = [("…", 30), ("last_viewed", 95), ("sess_cats", 85), ("bought_90d", 85), ("profile", 95),
                 ("item_attrs", 95)]
    lk_x = inp[4] + GAP
    band(d, lk_x - 8, T1 + 44, LK_W + GAP + sum(w for _, w in full_cols) + 16, H1 - 56,
         title="fe.create_training_set · point-in-time join", color=CALL)
    lk = d.node(None, "As-of lookup", lk_x, centered(M1, node_height(1)), LK_W, "as of each event_time")
    full = table(d, lk[4] + GAP, M1, full_cols,
                 [["…", "[512, 77, …]", "[shoes, …]", "[903, 41, …]", "{west, 25–34}", "{shoes, acme}"]],
                 kinds={1: "realtime", 2: "realtime", 3: "batch", 4: "batch", 5: "batch"})
    d.label((full[3] + full[4]) / 2, full[0] - 12, "what both towers train on")
    tr = d.node(TRAIN, "Train towers", full[4] + GAP, centered(M1, node_height(1)), 160, "user + item")
    d.arrow(f"M{inp[4]} {M1} H{lk[3] - HEAD}", "data")
    d.arrow(f"M{lk[4]} {M1} H{full[3] - HEAD}", "data")
    d.arrow(f"M{full[4]} {M1} H{tr[3] - HEAD}", "data")

    # --- Where the as-of values come from, below the lane ------------------------------------------------------------
    NY = T1 + H1 + 40
    delta = d.node(DELTA, "Delta feature tables", lk[3] - 120, NY, 260, "as of the last refresh before it")
    ingest = d.node(DELTA, "Stream ingestion table", delta[4] + 40, NY, 300, "session events replayed to the click")
    a1, a2 = lk[3] + 50, lk[4] - 40  # where the two arrows enter the lookup's bottom
    d.varrow(a1, delta[0], lk[1], "data")
    jog = T1 + H1 + 20
    ix = ingest[3] + 40
    d.arrow(f"M{ix} {ingest[0]} V{jog} H{a2} V{lk[1] + HEAD}", "data")
    assert delta[3] < a1 < delta[4] and ingest[1] + 15 <= d.H
    return d


if __name__ == "__main__":
    opt = args(Path(__file__).resolve().parent / "training_row.svg")
    build(opt.theme).save(opt.out, png=opt.png, export=opt.export)
