"""What one request to the starter recommender contains, and what the automatic feature lookups add to it.
Writes request_anatomy.svg (retrieval only) next to this script, or with_ranker/request_anatomy.svg with --with-ranker
(the ranker version, stashed); 2x .png with --export.

  uv run --no-project --with fonttools --with brotli python make_request_anatomy.py [--with-ranker] [--png] [--export]

Style follows databricks-blueprints/solutions/scaling-forecasting/docs/make_lookup.py: data tables with the joined
columns highlighted, and a dashed "Automatic join" band around what the feature spec makes the endpoint do. Two lanes,
one per endpoint (the ranker is its own endpoint, so its per-candidate join is automatic too). The top lane reads left
to right; the bottom lane snakes back right to left, so the 200 candidates drop straight down from the user tower and
the one Lakebase store sits between the two lookups with no crossings.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from diagramsmith import HEAD, ROW, Diagram, args, centered, node_height  # noqa: E402
from make_starter_two_tower import KEY, KIND  # noqa: E402

FEATURES, LAKEBASE = "primary-icon-orange-feature-store.svg", "lakebase-icon-full-color.svg"


def table(d, x, mid, cols, rows, kinds=None, keys=()):
    """A table whose columns are tinted by where the value comes from (the same request / batch / real-time colors as
    the other diagrams). kinds: {column index: source}; keys: indices of lookup-key columns, drawn with a dashed header
    (tinted if the key arrives with the request, white if it came from elsewhere, e.g. product_id from Vector Search).
    cols: [(header, width)]. Returns (top, bottom, mid, left, right)."""
    kinds = kinds or {}
    top = mid - ROW * (len(rows) + 1) / 2
    cx = x
    for j, (head, w) in enumerate(cols):
        kind = kinds.get(j)
        for i, val in enumerate([head] + [r[j] for r in rows]):
            assert len(val) * d.body_char <= w - 6, f"table cell {val!r} is too wide for a {w} px column"
            y = top + ROW * i
            if i == 0 and (kind or j in keys):
                c = d.color(KIND[kind]) if kind else d.color("line")
                fill = f'fill="{c}" fill-opacity="0.18"' if kind else f'fill="{d.color("node_fill")}"'
                dash = ' stroke-dasharray="5 3"' if j in keys else ""
                # inset by 1 px so a dashed key header's outline isn't hidden under its neighbours' strokes
                d.out.append(f'<rect x="{cx + 1}" y="{y + 1}" width="{w - 2}" height="{ROW - 2}" {fill} '
                             f'stroke="{c}" stroke-width="2"{dash}/>')
            else:
                # key columns: white header, so the slate request-time tint doesn't blend into a neutral gray one
                d.box(cx, y, w, ROW, fill="node_fill", stroke="panel_stroke", rx=0)
            d.sub(cx + w / 2, y + 16, val, color="text", weight=600 if i == 0 else 400)
        cx += w
    return top, top + ROW * (len(rows) + 1), mid, x, cx


def band(d, x, y, w, h, right=False, title="Automatic join", color="text"):
    """right: title at the band's right end (the lower lane reads right to left, and its table label is on the left)."""
    d.box(x, y, w, h, fill="panel_fill", stroke="line", dash=True)
    d.title(x + w - 10 if right else x + 10, y + 22, title, color, anchor="end" if right else "start", size=14)


def source_key(d, W):
    """Key, top right: one swatch per source, as in the other diagrams, plus the dashed lookup-key style."""
    kx = W - 250
    for i, (kind, text) in enumerate(KEY):
        y = 14 + 19 * i
        c = d.color(KIND[kind])
        d.out.append(f'<rect x="{kx}" y="{y}" width="26" height="14" rx="4" fill="{c}" fill-opacity="0.12" '
                     f'stroke="{c}" stroke-width="2"/>')
        d.title(kx + 36, y + 11, text, anchor="start", size=13)
    y = 14 + 19 * len(KEY)
    d.out.append(f'<rect x="{kx}" y="{y}" width="26" height="14" rx="4" fill="none" stroke="{d.color("line")}" '
                 f'stroke-width="2" stroke-dasharray="4 3"/>')
    d.title(kx + 36, y + 11, "Lookup key (not a model input)", anchor="start", size=13)


def build(theme, ranker=True):
    """ranker=False: retrieval only. One lane and one join; the top 10 drop out of the user tower to the app, and the
    Lakebase store sits below the lookup."""
    W = 1400
    d = Diagram(W, 630 if ranker else 460, theme, flows={"data": "request and rows"})
    if ranker:
        d.header("One request, two automatic joins: once per user, then once per candidate",
                 "Two-tower recommender, ranker as its own endpoint. The app sends keys; the endpoints fetch the rest.")
    else:
        d.header("One request, one automatic join: the app sends keys, the endpoint fetches the rest",
                 "Two-tower recommender, retrieval only (no ranker)")

    # Key, top right: what a highlighted column means
    source_key(d, W)

    LK_W, GAP = 190, 40
    TITLE_Y = 30

    # --- Lane 1: retrieval endpoint (user tower), left to right ----------------------------------------------------
    T1, H1 = 96, 170
    M1 = T1 + 115
    d.panel(20, T1, W - 40, H1, "")
    d.title(W - 40, T1 + TITLE_Y, "Retrieval endpoint · user tower", "text", "end")
    req = table(d, 40, M1, [("session_id", 75), ("user_id", 70), ("cart_ids", 85), ("hour", 45)],
                [["s_8f21", "u_1042", "[311, 87]", "14"]],
                kinds={0: "request", 1: "request", 2: "request", 3: "request"}, keys=(0, 1))
    d.label((req[3] + req[4]) / 2, req[0] - 12, "what the app sends")
    full1_cols = [("session_id", 75), ("…", 30), ("last_viewed", 95), ("sess_cats", 85), ("bought_90d", 85),
                  ("profile", 95)]
    lk1_x = req[4] + GAP
    band(d, lk1_x - 8, T1 + 44, LK_W + GAP + sum(w for _, w in full1_cols) + 16, H1 - 56)
    lk1 = d.node(FEATURES, "Feature lookup", lk1_x, centered(M1, node_height(1)), LK_W,
                 "by session_id + user_id")
    full1 = table(d, lk1[4] + GAP, M1, full1_cols,
                  [["s_8f21", "…", "[512, 77, …]", "[shoes, …]", "[903, 41, …]", "{west, 25–34}"]],
                  kinds={0: "request", 2: "realtime", 3: "realtime", 4: "batch", 5: "batch"}, keys=(0,))
    d.label((full1[3] + full1[4]) / 2, full1[0] - 12, "what the user tower receives")
    ut = d.node(None, "User tower", full1[4] + GAP, centered(M1, node_height(1)), LK_W,
                "→ Vector Search top 200" if ranker else "→ Vector Search top 10")
    d.arrow(f"M{req[4]} {M1} H{lk1[3] - HEAD}", "data")
    d.arrow(f"M{lk1[4]} {M1} H{full1[3] - HEAD}", "data")
    d.arrow(f"M{full1[4]} {M1} H{ut[3] - HEAD}", "data")
    CX = (ut[3] + ut[4]) / 2
    x1 = (lk1[3] + lk1[4]) / 2

    if not ranker:
        # top 10 straight out of the user tower; one store under the lookup
        out_cols = [("product_id", 75), ("score", 55)]
        OM = T1 + H1 + 50 + 2.5 * ROW  # table mid: its label sits 50 px below the lane
        out = table(d, CX - sum(w for _, w in out_cols) / 2, OM, out_cols,
                    [["512", "0.83"], ["77", "0.79"], ["903", "0.77"], ["…", "…"]])
        d.label(CX, out[0] - 12, "top 10 to the app")
        d.varrow(CX, ut[1], out[0] - 24, "data")
        store = d.node(LAKEBASE, "Lakebase online store", x1 + 40, centered(OM, node_height(1)), 240,
                       "session · history · profile")
        d.arrow(f"M{store[3]} {store[2]} H{x1} V{lk1[1] + HEAD}", "data")
        assert out[1] + 15 <= d.H, f"canvas too short: need {out[1] + 15}"
        return d

    # --- Lane 2: ranker endpoint, right to left ---------------------------------------------------------------------
    T2, H2 = 390, 220
    M2 = T2 + 130
    d.panel(20, T2, W - 40, H2, "")
    d.title(W - 40, T2 + TITLE_Y, "Ranker endpoint", "text", "end")
    cand_cols = [("session_id", 75), ("user_id", 65), ("product_id", 75), ("score", 55)]
    cand_x = W - 50 - sum(w for _, w in cand_cols)
    cand = table(d, cand_x, M2, cand_cols,
                 [["s_8f21", "u_1042", "512", "0.83"], ["s_8f21", "u_1042", "77", "0.79"],
                  ["s_8f21", "u_1042", "903", "0.77"], ["…", "…", "…", "…"]],
                 kinds={0: "request", 1: "request"}, keys=(0, 1, 2))
    d.label((cand[3] + cand[4]) / 2, cand[0] - 12, "200 candidate rows")
    full_cols = [("product_id", 75), ("…", 30), ("pop_7d", 65), ("conv_7d", 65), ("sess_cats", 85)]
    lk2_x = cand[3] - GAP - LK_W
    full2_x = lk2_x - GAP - sum(w for _, w in full_cols)
    band(d, full2_x - 8, T2 + 44, lk2_x + LK_W + 8 - (full2_x - 8), H2 - 56, right=True)
    lk2 = d.node(FEATURES, "Feature lookup", lk2_x, centered(M2, node_height(1)), LK_W,
                 "by product_id + session_id")
    full2 = table(d, full2_x, M2, full_cols,
                  [["512", "…", "1,204", "0.031", "[shoes, …]"], ["77", "…", "388", "0.054", "[shoes, …]"],
                   ["903", "…", "2,950", "0.012", "[shoes, …]"], ["…", "…", "…", "…", "…"]],
                  kinds={2: "batch", 3: "batch", 4: "realtime"}, keys=(0,))
    d.label((full2[3] + full2[4]) / 2, full2[0] - 12, "what the ranker receives")
    RK_W = 150
    rk = d.node(None, "Ranker", full2[3] - GAP - RK_W, centered(M2, node_height(1)), RK_W, "crosses, then score")
    out_cols = [("product_id", 75), ("score", 55)]
    out = table(d, rk[3] - GAP - sum(w for _, w in out_cols), M2, out_cols,
                [["77", "0.91"], ["512", "0.88"], ["340", "0.84"], ["…", "…"]])
    d.label((out[3] + out[4]) / 2, out[0] - 12, "top 10 to the app")
    d.arrow(f"M{cand[3]} {M2} H{lk2[4] + HEAD}", "data")
    d.arrow(f"M{lk2[3]} {M2} H{full2[4] + HEAD}", "data")
    d.arrow(f"M{full2[3]} {M2} H{rk[4] + HEAD}", "data")
    d.arrow(f"M{rk[3]} {M2} H{out[4] + HEAD}", "data")

    # --- Between the lanes: candidates drop down; one Lakebase store feeds both lookups --------------------------
    assert cand[3] < CX < cand[4], "candidate table must sit under the user tower"
    d.varrow(CX, ut[1], cand[0] - 24, "data")  # stops above the table's label
    gap_mid = (T1 + H1 + T2) / 2
    store = d.node(LAKEBASE, "Lakebase online store", (lk1[4] + lk2[3]) / 2 - 120,
                   centered(gap_mid, node_height(1)), 240, "session · history · item stats")
    x2 = lk2[3] + 40  # clear of the band title at the right
    d.arrow(f"M{store[3]} {store[2]} H{x1} V{lk1[1] + HEAD}", "data")
    d.arrow(f"M{store[4]} {store[2]} H{x2} V{lk2[0] - HEAD}", "data")
    assert T2 + H2 + 15 <= d.H
    return d


if __name__ == "__main__":
    # Retrieval only by default; --with-ranker regenerates the stashed ranker version into with_ranker/
    with_ranker = "--with-ranker" in sys.argv
    if with_ranker:
        sys.argv.remove("--with-ranker")
    here = Path(__file__).resolve().parent
    opt = args((here / "with_ranker" if with_ranker else here) / "request_anatomy.svg")
    build(opt.theme, ranker=with_ranker).save(opt.out, png=opt.png, export=opt.export)
