"""Personalization across time scales: the Feature Engineering SDK defines features in three time domains and joins
them into one row per request for the model. Writes feature_freshness.svg next to this script (2x .png with --export).

  uv run --no-project --with fonttools --with brotli python make_feature_freshness.py [--png] [--export]

Layout, three tiers that line up in three columns (one per time domain, tinted by source as in
make_starter_two_tower.py):
  1. a timeline band split into three zones (long-term · this session · this moment), schematic, not to scale;
  2. one Feature Engineering SDK container holding one definition card per zone (source, window, refresh);
  3. the single feature row the model receives, its columns grouped and colored by zone, into the model.
Every arrow runs straight down its column, so the eye reads "time domain -> SDK definition -> one row -> model".
"""

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagramsmith import HEAD, ROW, Diagram, args  # noqa: E402
from make_starter_two_tower import KIND  # noqa: E402

FEATURES, TRAIN = "primary-icon-orange-feature-store.svg", "primary-icon-orange-model-training.svg"

MIN, HOUR, DAY = 60, 3600, 86400
# One entry per time domain, left (oldest) to right (now). win = (newest, oldest) seconds ago the window covers;
# None = a single moment at now.
ZONES = (
    dict(kind="batch", zone="Long-term · daily batch", why="user history and item attributes", win=(DAY, 90 * DAY),
         api="DeltaTableSource", how="SlidingWindow · refreshed daily",
         cols=(("bought_90d", "[903, 41, …]"), ("top_brands", "[acme, …]"), ("profile", "{west, 25–34}"))),
    dict(kind="realtime", zone="This session", why="what they want now", win=(0, HOUR),
         api="StreamSource (Kafka)", how="RollingWindow · updated in < 1 s",
         cols=(("last_viewed", "[512, 77, …]"), ("sess_cats", "[shoes, …]"), ("views_1h", "14"))),
    dict(kind="request", zone="This moment", why="where they are", win=None,
         api="RequestSource", how="sent with each request",
         cols=(("cart_ids", "[311, 87]"), ("page", "pdp/512"), ("hour", "14"))),
)
TICKS = ((90 * DAY, "90 days ago"), (30 * DAY, "30 days"), (7 * DAY, "7 days"), (DAY, "1 day"), (HOUR, "1 h"),
         (MIN, "1 min"), (1, "1 s"))
# Schematic axis: (seconds ago, share of the axis from now). Log inside each segment, but beyond a day gets 60% of
# the width so 90 days reads as long; a plain log scale shrinks it to a sliver.
BREAKS = ((0, 0.0), (1, 0.06), (HOUR, 0.26), (DAY, 0.40), (90 * DAY, 1.0))


def tinted(d, x, y, w, h, kind, rx=8, opacity=0.14):
    c = d.color(KIND[kind])
    d.out.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{c}" '
                 f'fill-opacity="{opacity}" stroke="{c}" stroke-width="2"/>')


def draw_timeline(d, W, M, TT):
    """The three time-domain bars on a shared axis, lanes starting at TT. Returns (bar arrow starts, axis y).
    Shared with make_explainer.py, which draws it at the same spot on every frame of slides 1 and 2."""
    X_FAR, X_NOW = M, W - M

    def x(t):
        """Seconds ago -> x: linear from now to 1 s, log inside each later segment (schematic)."""
        for (t0, f0), (t1, f1) in zip(BREAKS, BREAKS[1:]):
            if t <= t1:
                k = t / t1 if t0 == 0 else math.log(t / t0) / math.log(t1 / t0)
                return X_NOW - (X_NOW - X_FAR) * (f0 + k * (f1 - f0))
        raise ValueError(t)

    BH, BG = 40, 10  # bar height, gap
    AX = TT + 3 * (BH + BG) + 2
    for t, _ in TICKS:  # faint gridlines behind the bars
        d.box(x(t) - 0.5, TT - 6, 1, AX - TT + 6, fill="panel_stroke", stroke="panel_stroke", sw=0, rx=0)
    d.box(X_NOW - 1, TT - 6, 2, AX - TT + 6, fill="text", stroke="text", sw=0, rx=0)
    d.sub(X_NOW, TT - 14, "now: request arrives", color="text", weight=600, anchor="end")
    bars = []
    for i, z in enumerate(ZONES):
        y = TT + i * (BH + BG)
        mid = y + BH / 2
        label = f"{z['zone']}: {z['why']}"
        if z["win"]:
            x0, x1 = x(z["win"][1]), x(z["win"][0])
            tinted(d, x0, y, x1 - x0, BH, z["kind"], rx=8, opacity=0.35)
            if z["win"][0]:  # refreshed in batch: show the gap to now as a faint dashed tail
                c = d.color(KIND[z["kind"]])
                d.out.append(f'<rect x="{x1:.1f}" y="{y}" width="{X_NOW - x1:.1f}" height="{BH}" rx="8" fill="none" '
                             f'stroke="{c}" stroke-width="1.5" stroke-dasharray="5 4" stroke-opacity="0.7"/>')
                d.sub((x1 + X_NOW) / 2, mid + 4, "refreshed daily", color="muted")
            if len(label) * d.body_char * 1.25 <= x1 - x0 - 20:
                d.title((x0 + x1) / 2, mid + 5, label, size=15)
            else:
                d.title(x0 - 12, mid + 5, label, anchor="end", size=15)
            # each entry is the start of the bar's drop arrow: the session bar's leaves from its left side, so it
            # never runs through bar text or the "This moment" label in the lane below
            bars.append(f"M{x0} {mid} H{x0 - 20}" if z["kind"] == "realtime" else f"M{(x0 + x1) / 2} {y + BH}")
        else:  # a single moment at now
            tinted(d, X_NOW - 12, y, 12, BH, z["kind"], rx=3, opacity=0.6)
            d.title(X_NOW - 24, mid + 5, label, anchor="end", size=15)
            bars.append(f"M{X_NOW - 6} {y + BH}")
    d.box(X_FAR, AX, X_NOW - X_FAR, 1.5, fill="line", stroke="line", sw=0, rx=0)
    for t, lab in TICKS:
        d.sub(x(t), AX + 20, lab, color="muted", anchor="start" if t == 90 * DAY else "middle")

    return bars, AX


def draw_sdk(d, W, M, AX, bars, upto=3):
    """The SDK container, then one time domain per step: its card, the arrow from its bar, its columns in the row.
    upto: how many domains to draw (left to right); the row label and the model appear with the last one."""
    ZW = (W - 2 * M) / 3  # one column per time domain
    # --- 2 · Feature Engineering SDK: one definition card per zone ----------------------------------------------
    ST = AX + 70
    SH = 170
    d.container(M - 10, ST, W - 2 * M + 20, SH, "muted", opacity=0.04)
    d.img(FEATURES, M + 8, ST + 12, 24)
    d.title(M + 40, ST + 30, "FEATURE ENGINEERING SDK", "text", "start", size=16)
    d.sub(W - M, ST + 30, "fe.create_feature for all three · materialized to Lakebase · joined automatically per request",
          anchor="end")
    cards = []
    for i, z in enumerate(ZONES[:upto]):
        cx = M + i * ZW + 15
        card = d.node(None, z["api"], cx, ST + 52, ZW - 30, z["how"], "e.g. " + ", ".join(c for c, _ in z["cols"]))
        d.box(card[3], card[0], 6, card[1] - card[0], fill=KIND[z["kind"]], stroke=KIND[z["kind"]], rx=3)
        cards.append(card)
    # each bar drops into its card; jogs sit at different heights in the gap so no two arrows cross
    for start, card, jog in zip(bars, cards, (AX + 34, AX + 30, AX + 44)):  # zip stops at the cards drawn
        cx = (card[3] + card[4]) / 2
        d.arrow(f"{start} V{jog} H{cx} V{card[0] - HEAD}", "data")

    # --- 3 · The one row the model receives: columns grouped by zone, under their card -------------------------------
    RT = ST + SH + 40  # table top
    CW = ZW / 3  # one continuous row: each zone's three columns sit exactly under that zone
    for i, (z, card) in enumerate(zip(ZONES, cards)):
        gx = M + i * ZW
        for j, (name, val) in enumerate(z["cols"]):
            x = gx + j * CW
            tinted(d, x, RT, CW, ROW, z["kind"], rx=0, opacity=0.18)
            d.sub(x + CW / 2, RT + 16, name, color="text", weight=600)
            d.box(x, RT + ROW, CW, ROW, fill="node_fill", stroke="panel_stroke", rx=0)
            d.sub(x + CW / 2, RT + ROW + 16, val, color="text")
            assert len(val) * d.body_char <= CW - 6 and len(name) * d.body_char <= CW - 6, name
        d.varrow((card[3] + card[4]) / 2, card[1], RT, "data")
    if upto < len(ZONES):
        return None
    d.label(M, RT + 2 * ROW + 20, "one row per request, all three time scales side by side", anchor="start")

    # --- Model ---------------------------------------------------------------------------------------------------
    MW = 300
    model = d.node(TRAIN, "Personalization model", (W - MW) / 2, RT + 2 * ROW + 40, MW,
                   "the user tower reads the whole row")
    d.varrow(W / 2, RT + 2 * ROW, model[0], "data")
    return model


def build(theme):
    W, M = 1300, 40
    d = Diagram(W, 720, theme, flows={"data": "features"})
    d.header("One SDK, three time scales, one row for the model",
             "Personalization needs who the user is, what they want now and where they are. "
             "The Feature Engineering SDK defines all three and joins them per request.")
    bars, AX = draw_timeline(d, W, M, TT=110)
    model = draw_sdk(d, W, M, AX, bars)
    assert model[1] + 15 <= d.H, f"canvas too short: need {model[1] + 15}"
    return d

if __name__ == "__main__":
    opt = args(Path(__file__).resolve().parent / "feature_freshness.svg")
    build(opt.theme).save(opt.out, png=opt.png, export=opt.export)
