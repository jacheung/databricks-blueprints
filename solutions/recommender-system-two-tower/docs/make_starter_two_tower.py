"""A hypothetical starter feature set for a personalized two-tower retrieval model, colored by feature source.
Writes starter_two_tower.svg (retrieval only) next to this script, or with_ranker/starter_two_tower.svg with --with-ranker
(the ranker version, stashed); 2x .png with --export.

  uv run --no-project --with fonttools --with brotli python make_starter_two_tower.py [--with-ranker] [--png] [--export]

Concept level, so no layer sizes or product names: buckets at the bottom (tinted by source: request-time slate, Delta
batch yellow, real-time blue) feed each tower's embedding; the vectors meet in a similarity search, which hands 200 candidates up to the ranker panel on top. The item tower is all batch; the user tower mixes real-time session, request-time and batch profile features; fast-moving
item features and user x item crosses live in the ranker.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, node_height  # noqa: E402

KIND = {"request": "flow:0", "batch": "flow:3", "realtime": "flow:2"}
KEY = (("request", "Request-time"), ("batch", "Delta batch (daily)"), ("realtime", "Real-time session"))
LINE = 18


def bucket(d, x, y, w, kind, name, tag, lines, dashed=False, h=None):
    """A feature bucket: tinted box in the source's color, name + source tag, then what's inside. Returns its bottom.
    h: force a taller box (to even out a row in a grid)."""
    h = h or 44 + LINE * len(lines)
    if dashed:
        d.box(x, y, w, h, fill="node_fill", stroke="line", dash=True)
    else:
        d.container(x, y, w, h, KIND[kind], opacity=0.12)
    d.title(x + 16, y + 26, name, "muted" if dashed else "text", "start", size=15)
    d.sub(x + w - 16, y + 26, tag, anchor="end")
    for i, s in enumerate(lines):
        assert len(s) * d.body_char <= w - 32, f"line {s!r} too wide"
        d.sub(x + 16, y + 50 + LINE * i, s, color="muted" if dashed else "text", anchor="start")
    return y + h


# (source, name, tag, lines), top to bottom under each tower's embedding
ITEM = (
    ("batch", "Item ID", "product table key",
     ["product_id → a learned vector per item"]),
    ("batch", "Catalog attributes", "product table",
     ["category L1 · L2 · L3, brand → learned embeddings",
      "log price · price position within category"]),
    ("batch", "Content", "precomputed embeddings",
     ["title + description → text embedding",
      "product image → image embedding (optional)"]),
)
USER = (
    ("realtime", "Session intent", "clickstream · this session",
     ["last 20 viewed items",
      "categories viewed this session → embedding",
      "views · carts · avg price viewed"]),
    ("request", "Request context", "sent by the app",
     ["cart items",
      "current page / product · device · channel",
      "hour of day · day of week → sin / cos"]),
    ("batch", "Purchase history", "orders table · daily",
     ["last 50 purchases",
      "top categories and brands bought, last 90 days",
      "avg order value tier"]),
    ("batch", "Profile", "customer table · daily",
     ["region · age band · tenure · loyalty tier",
      "anonymous visitors: session + request only"]),
)


def bucket_h(spec):
    return 44 + LINE * len(spec[3])


def rows(specs, cols):
    """Buckets laid out cols per row, top to bottom."""
    return [specs[i:i + cols] for i in range(0, len(specs), cols)]


def stack_height(specs, gap, cols=1):
    rs = rows(specs, cols)
    return sum(max(bucket_h(b) for b in r) for r in rs) + gap * (len(rs) - 1)


def draw_ranker(d, W, RT, RH, flow="vec"):
    """Ranker panel: the model in the middle, fresh item features and user x candidate crosses either side.
    Returns the ranker node."""
    d.box(20, RT, W - 40, RH, fill="panel_fill", stroke="panel_stroke", rx=14)
    d.title(40, RT + 30, "RANKER", "text", "start")
    d.sub(W - 40, RT + 30, "run per request on each candidate", anchor="end")
    NW = 300
    ranker = d.node(None, "Ranker: GBDT or DCN", (W - NW) / 2, RT + 48, NW,
                    "one score per candidate → top 10 to the app",
                    "labels: click < cart < purchase")
    BKW = (W - 40 - NW) / 2 - 45  # bucket width either side of the ranker node
    bh = 44 + LINE * 2
    by = ranker[2] - bh / 2
    bucket(d, 40, by, BKW, "batch", "Fresh item features", "online store · daily",
           ["7-day popularity · conversion rate",
            "recency · days since listed"])
    rx = W - 40 - BKW
    bucket(d, rx, by, BKW, "realtime", "User × candidate", "computed per pair",
           ["category viewed this session? · in stock now",
            "price ÷ session avg · already viewed / bought"])
    d.arrow(f"M{40 + BKW} {ranker[2]} H{ranker[3] - HEAD}", flow)
    d.arrow(f"M{rx} {ranker[2]} H{ranker[4] + HEAD}", flow)
    return ranker


W, GAP = 1160, 14
RH = 165  # ranker panel height


def layout(ranker, header, cols=1):
    """Vertical layout: (ranker panel top, similarity search top, tower panel top, tower panel bottom).
    header=False drops the title and key band (80 px) so the diagram can sit under make_slides.py's timeline.
    cols=2 puts each tower's buckets two to a row (make_slides.py: native size, so it fits under the timeline)."""
    RT = 90 if header else 10
    STOP = RT + RH + 40 if ranker else RT + 10
    PT = STOP + node_height(1) + 30
    PB = PT + 15 + node_height(1) + 30 + max(stack_height(ITEM, GAP, cols), stack_height(USER, GAP, cols)) + 50
    return RT, STOP, PT, PB


def size(ranker=False, header=True, width=None, cols=1):
    return width or W, layout(ranker, header, cols)[3] + 30


def build(theme, ranker=True):
    """ranker=False: retrieval only. The ranker panel goes, and its fresh item features with it (the item tower stays
    stable-only, by choice); the similarity search returns the top 10 straight to the app."""
    d = Diagram(*size(ranker), theme, flows={"vec": "embedding"})
    draw(d, ranker)
    return d


PARTS = ("item", "user", "search")


def draw(d, ranker=False, header=True, flow="vec", width=None, cols=1, parts=PARTS):
    """Draw the diagram into d at its own (0, 0). flow: the arrow flow key, so a host canvas can supply its own.
    width / cols: a wider canvas with buckets two to a row (make_slides.py); defaults give the standalone layout.
    parts: which of the item tower, user tower and similarity search to draw (make_slides.py builds them one per
    click); the towers' arrows up to the search appear with the search."""
    W = width or globals()["W"]
    RT, STOP, PT, PB = layout(ranker, header, cols)
    if header:
        d.header("Starter recommender: two-tower retrieval, then a ranker" if ranker
                 else "Starter recommender: two-tower retrieval",
                 "Hypothetical feature set for personalized recommendations; each box is a feature group, "
                 "colored by its source")
        draw_key(d)

    # --- Retrieval: a similarity search hands 200 candidates up to the ranker, or the top 10 to the app -----------
    SW = 380
    sx, smid = (W - SW) / 2, STOP + node_height(1) / 2  # known up front: the towers' arrows aim at it
    if "search" in parts:
        d.node(None, "Similarity search: top 200" if ranker else "Similarity search: top 10 → the app",
               sx, STOP, SW, "nearest item vectors to the user vector")
    if ranker:
        rk = draw_ranker(d, W, RT, RH, flow)
        d.varrow(W / 2, STOP, rk[1], flow)
        d.label(W / 2 + 10, (STOP + RT + RH) / 2 + 4, "200 candidates + retrieval score", anchor="start")

    # --- Towers --------------------------------------------------------------------------------------------------------
    PW = 540 if cols == 1 else (W - 60) / 2
    IX, UX = 20, W - 20 - PW
    BW = PW - 30
    for part, px, name, sub in (("item", IX, "ITEM TOWER", "run in batch → index of item vectors"),
                                ("user", UX, "USER TOWER", "run per request at serving")):
        if part not in parts:
            continue
        d.box(px, PT, PW, PB - PT, fill="panel_fill", stroke="panel_stroke", rx=14)
        d.title(px + 20, PB - 18, name, "text", "start")
        d.sub(px + PW - 20, PB - 18, sub, anchor="end")

    for part, px, specs, emb_name, emb_sub in (("item", IX, ITEM, "Item embedding", "item features → one vector"),
                                               ("user", UX, USER, "User embedding", "user features → one vector")):
        if part not in parts:
            continue
        x = px + 15
        mlp = d.node(None, emb_name, x, PT + 15, BW, emb_sub)
        y = top = mlp[1] + 30
        cw = (BW - GAP * (cols - 1)) / cols
        for row in rows(specs, cols):
            rh = max(bucket_h(b) for b in row)
            for j, (kind, name, tag, lines) in enumerate(row):
                bucket(d, x + j * (cw + GAP), y, cw, kind, name, tag, lines, h=rh if cols > 1 else None)
            y += rh + GAP
        d.varrow(px + PW / 2, top, mlp[1], flow)
        if "search" in parts:
            side = sx - HEAD if px == IX else sx + SW + HEAD
            d.arrow(f"M{px + PW / 2} {mlp[0]} V{smid} H{side}", flow)


def draw_key(d):
    kx = W - 200
    for i, (kind, text) in enumerate(KEY):
        y = 22 + 22 * i
        c = d.color(KIND[kind])
        d.out.append(f'<rect x="{kx}" y="{y}" width="26" height="16" rx="4" fill="{c}" fill-opacity="0.12" '
                     f'stroke="{c}" stroke-width="2"/>')
        d.title(kx + 36, y + 13, text, anchor="start", size=13)


if __name__ == "__main__":
    # Retrieval only by default; --with-ranker regenerates the stashed ranker version into with_ranker/
    with_ranker = "--with-ranker" in sys.argv
    if with_ranker:
        sys.argv.remove("--with-ranker")
    here = Path(__file__).resolve().parent
    opt = args((here / "with_ranker" if with_ranker else here) / "starter_two_tower.svg")
    build(opt.theme, ranker=with_ranker).save(opt.out, png=opt.png, export=opt.export)
