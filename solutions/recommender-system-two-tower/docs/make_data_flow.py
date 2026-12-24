"""Where the two-tower data comes from: the ESCI files, the tables real-time search builds from them, what this
blueprint adds, and how they merge into what the towers read. Writes data_flow.svg next to this script (2x .png with
--export).

  uv run --no-project --with fonttools --with brotli python make_data_flow.py [--png] [--export]

Four columns, one row grid: 1 ESCI files, 2 catalog + users, 3 simulated events, 4 what the towers read. Rows are chosen so straight lines pass through empty
cells: products -> item features on row A, users -> user features on row D. Arrows turn only in the buses between
columns; branches that merge into another arrow have no head.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, node_height  # noqa: E402

TOP, H_NODE, PITCH = 90, node_height(2), 100
ROWS = [TOP + 50 + H_NODE / 2 + PITCH * i for i in range(4)]  # row mids A..D
A, B, C, D = ROWS
P1, P2, P3, P4 = (20, 250), (300, 260), (590, 260), (880, 270)  # panel x, width


def col(p):
    return p[0] + 15, p[1] - 30


def table_node(d, p, mid, name, *lines, dashed=False):
    """A table as a node on row `mid` of panel `p`."""
    x, w = col(p)
    return d.node(None, name, x, mid - H_NODE / 2, w, *lines, dashed=dashed, h=H_NODE)


def build(theme):
    bottom = int(D + H_NODE / 2 + 20)
    d = Diagram(P4[0] + P4[1] + 20, bottom + 20, theme,
                flows={"join": "join or derive", "sim": "session simulator", "stream": "Kafka (stage 3)"})
    d.legend()

    BUS12, BUS23, BUS34 = P2[0] - 15, P3[0] - 15, P4[0] - 15
    O = 8  # offset between arrows sharing a bus or an edge

    d.panel(P1[0], TOP, P1[1], bottom - TOP, "1 · ESCI FILES")
    esci_p = table_node(d, P1, A, "ESCI products", "title · brand · color · bullets", "description · locale")
    esci_x = table_node(d, P1, (B + C) / 2, "ESCI judgements", "query · product_id · esci_label",
                        "train / test split")

    d.panel(P2[0], TOP, P2[1], bottom - TOP, "2 · CATALOG + USERS")
    prod = table_node(d, P2, A, "Products", "+ category · synthetic price", "+ launch_date")
    qry = table_node(d, P2, B, "Queries", "query · category (ai_classify)", "10K of ~97K US queries")
    lab = table_node(d, P2, C, "Judgements", "query_id · product_id · label", "~187K rows · C → complements")
    usr = table_node(d, P2, D, "Users", "region · age band · tier · signup", "shift each user's home categories")

    d.panel(P3[0], TOP, P3[1], bottom - TOP, "3 · SIMULATED EVENTS")
    evt = table_node(d, P3, B, "Session events", "search · click · add_to_cart", "+ browse · purchase · 180 days")
    ordr = table_node(d, P3, C, "Orders", "order_id · user_id · basket", "from purchase events")

    d.panel(P4[0], TOP, P4[1], bottom - TOP, "4 · WHAT THE TOWERS READ", tint="cool")
    item_f = table_node(d, P4, A, "Item features", "attributes · title embedding", "7-day views and purchases")
    label_f = table_node(d, P4, B, "Training labels", "purchase / cart, as of event_time",
                         "temporal train / test split")
    sess_f = table_node(d, P4, C, "Session features", "this session's views and carts", "stage 3",
                        dashed=True)
    user_f = table_node(d, P4, D, "User features", "profile · 90-day orders", "top categories · brands · spend")

    # 1 -> 2: products.parquet -> products; examples.parquet -> queries and esci_labels
    d.arrow(f"M{esci_p[4]} {A} H{prod[3] - HEAD}", "join")
    d.arrow(f"M{esci_x[4]} {esci_x[2]} H{BUS12} V{B} H{qry[3] - HEAD}", "join")
    d.arrow(f"M{esci_x[4]} {esci_x[2]} H{BUS12} V{C} H{lab[3] - HEAD}", "join")

    # 2 -> 3: the simulator reads the catalog and users, writes session_events
    d.arrow(f"M{qry[4]} {B} H{evt[3] - HEAD}", "sim")
    d.arrow(f"M{prod[4]} {A + O} H{BUS23} V{B}", "sim", head=False)
    d.arrow(f"M{lab[4]} {C} H{BUS23} V{B}", "sim", head=False)
    d.arrow(f"M{usr[4]} {D - O} H{BUS23} V{B}", "sim", head=False)
    # session_events -> orders
    d.varrow(evt[3] + (evt[4] - evt[3]) / 2, evt[1], ordr[0], "join")

    # 2/3 -> 4: products -> item features (straight through the empty row A of column 3)
    d.arrow(f"M{prod[4]} {A} H{item_f[3] - HEAD}", "join")
    d.arrow(f"M{evt[4]} {B - O} H{BUS34 - O} V{A}", "join", head=False)          # popularity
    d.arrow(f"M{evt[4]} {B} H{label_f[3] - HEAD}", "join")                         # labels
    d.arrow(f"M{evt[4]} {B + O} H{BUS34 + O} V{C} H{sess_f[3] - HEAD}", "stream")  # session features
    # users -> user features (straight through the empty row D), orders join it
    d.arrow(f"M{usr[4]} {D + O} H{user_f[3] - HEAD}", "join")
    d.arrow(f"M{ordr[4]} {C} H{BUS34 - O} V{D + O}", "join", head=False)
    return d


if __name__ == "__main__":
    opt = args(Path(__file__).resolve().parent / "data_flow.svg")
    build(opt.theme).save(opt.out, png=opt.png, export=opt.export)
