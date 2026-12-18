"""Builds docs/destinations.svg: what a Databricks token reaches. Behind AI Gateway: LLMs (a Model Service routing to
partner models (on the provider, Databricks' account) or open-source models (on Databricks), and a Model Provider Service, called on its own or as a Model Service
destination) and MCP services (system.ai built-ins, system.ai
connectors, external MCPs you register); called directly: workspace MCP endpoints and
custom MCPs on Apps. Arrows are colored by whose identity each hop carries.

Run from ai-gateway-auth-patterns/:
  uv run --no-project --with fonttools --with brotli python docs/make_destinations.py [--png] [--export]

Uses the diagramsmith kit (~/.claude/skills/diagramsmith). Flow colors match auth_routes.svg: navy for the token's own
identity, yellow for one shared identity, blue for the user's own account.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
from diagramsmith import HEAD, Diagram, args, centered, node_height  # noqa: E402

SERVING, DELTA, APPS = "primary-icon-orange-productionize.svg", "primary-icon-orange-delta-table.svg", \
    "apps-icon-full-color.svg"
LLM_LOGOS = ["openai", "anthropic", "googlecloud", "microsoftazure", "amazonwebservices"]  # Simple Icons (CC0)
MCP_LOGOS = ["github", "slack", "atlassian"]
LOGO, LOGO_GAP = 18, 14
FLOWS = {  # key -> (index into the theme's flow colors, legend text); indices keep auth_routes.svg's meanings
    "token": (0, "your token's identity (SP or user)"),
    "shared": (3, "one shared identity"),
    "user": (2, "each user's own provider account"),
}


def build(theme):
    W, H = 1280, 985
    d = Diagram(W, H, theme)
    d.flows = {k: (d.theme["flows"][i], text) for k, (i, text) in FLOWS.items()}
    NH = node_height(1)
    ROW = 85  # leaf row pitch
    GROUP_H = 48 + ROW + NH + 18  # a group of two leaves

    # Groups: LLMs and MCPs behind the gateway, then what's called directly. Groups are containers, not panels: the
    # split is the point. Lava and dark navy aren't flow colors here; the direct group is dashed and muted.
    PX, PW = 560, 320
    LX, LW = PX + 15, PW - 30
    FX, FW = 1060, 200  # far-end column
    # LLMs: a Model Service with its destinations nested inside, and a Model Provider Service beside it, which you can
    # call on its own or add to a Model Service as a destination
    MS_H = 44 + ROW + NH + 12
    MPS_GAP = 34
    T1 = 20
    LLM_H = 48 + MS_H + MPS_GAP + NH + 15
    T2 = T1 + LLM_H + 30
    MCP_H = GROUP_H + ROW  # three leaves
    T3 = T2 + MCP_H + 30
    d.container(PX, T1, PW, LLM_H, "flow:1", "LLMs")
    ms_top = T1 + 48
    d.box(LX, ms_top, LW, MS_H)
    d.title(LX + 15, ms_top + 28, "Model Service", anchor="start")
    d.sub(LX + LW - 15, ms_top + 28, "traffic split · fallbacks", anchor="end")
    DX, DW = LX + 15, LW - 30
    dests = [
        d.node(None, "Partner models", DX, ms_top + 44, DW, "Claude · GPT · Gemini"),
        d.node(None, "Open-source models", DX, ms_top + 44 + ROW, DW, "Llama · gpt-oss · Qwen · fine-tuned"),
    ]
    mps = d.node(None, "Model Provider Service", LX, ms_top + MS_H + MPS_GAP, LW, "your key for an external provider")
    rx = LX + LW - 50  # Model Service -> Model Provider Service, as one of its destinations
    d.varrow(rx, ms_top + MS_H, mps[0], "token")
    d.label(rx - 8, ms_top + MS_H + MPS_GAP / 2 + 4, "or route to one", anchor="end")
    d.container(PX, T2, PW, MCP_H, "text", "MCPs")
    d.box(PX, T3, PW, GROUP_H, fill="bg", stroke="muted", sw=2, rx=16, dash=True)
    d.title(PX + 20, T3 + 30, "Called directly", "muted", "start", size=18)
    model_service = (ms_top, ms_top + MS_H, ms_top + MS_H / 2, LX, LX + LW)
    gated = [
        model_service,
        mps,
        d.node(None, "Databricks MCPs", LX, T2 + 48, LW, "system.ai: Genie One · DBSQL · sandbox …"),
        d.node(None, "Databricks connectors", LX, T2 + 48 + ROW, LW, "system.ai: GitHub · Slack · Atlassian …"),
        d.node(None, "External MCP", LX, T2 + 48 + 2 * ROW, LW, "you register it with a UC connection"),
    ]
    direct = [
        d.node(None, "Workspace MCP endpoints", LX, T3 + 48, LW, "Genie Agent · AI Search · UC functions"),
        d.node(APPS, "Custom MCP on Apps", LX, T3 + 48 + ROW, LW, "your code, at the app's URL"),
    ]

    # Caller -> gateway -> every gated leaf
    mid = (T1 + T2 + MCP_H) / 2
    app = d.node(None, "Your app or agent", 20, centered(mid, NH), 170, "any cloud or runtime")
    # The gateway is a runtime, so a container; what it applies to every caller sits inside as chips
    CHIPS, CHIP_H, CHIP_GAP = ["Service policies (Beta)", "Rate limits", "Guardrails", "Usage tracking"], 32, 8
    GX, GW = 310, 220
    GH = 48 + len(CHIPS) * (CHIP_H + CHIP_GAP) - CHIP_GAP + 15
    gw = d.container(GX, centered(mid, GH), GW, GH, "muted")  # (top, bottom, left, right)
    d.img(SERVING, GX + 20, gw[0] + 12, 24)
    d.title(GX + 52, gw[0] + 30, "AI Gateway", anchor="start")
    for i, chip in enumerate(CHIPS):
        y = gw[0] + 48 + i * (CHIP_H + CHIP_GAP)
        d.box(GX + 15, y, GW - 30, CHIP_H)
        d.title(GX + GW / 2, y + 21, chip, size=14)
    d.arrow(f"M{app[4]} {mid} H{gw[2] - HEAD}", "token")
    d.label((app[4] + gw[2]) / 2, mid - 10, "Databricks token")
    BUS = (gw[3] + PX) / 2
    for leaf in gated:
        d.arrow(f"M{gw[3]} {mid} H{BUS} V{leaf[2]} H{LX - HEAD}", "token")

    # Caller -> direct leaves, under the gateway
    ax = (app[3] + app[4]) / 2
    for leaf in direct:
        d.arrow(f"M{ax} {app[1]} V{leaf[2]} H{LX - HEAD}", "token")
    d.label((gw[2] + gw[3]) / 2, direct[0][2] - 8, "same token · no gateway policies")

    # Leaf -> far end. Rows with two arrows offset them by +-12 and label above/below.
    gap = (LX + LW + FX) / 2

    def hop(leaf, far, flow, text, dy=0):
        y = leaf[2] + dy
        d.arrow(f"M{leaf[4]} {y} H{far[3] - HEAD}", flow)
        d.label(gap, y - 8 if dy <= 0 else y + 18, text)

    def logos(node, names, tail=None):
        """A row of brand logos where the node's subheading would be, plus optional trailing text."""
        tail_w = len(tail) * d.body_char + 6 if tail else 0
        x = (node[3] + node[4] - len(names) * (LOGO + LOGO_GAP) + LOGO_GAP - tail_w) / 2
        for name in names:
            d.img(f"logo-{name}.svg", x, node[0] + 39, LOGO)
            x += LOGO + LOGO_GAP
        if tail:
            d.sub(x - LOGO_GAP + 6, node[0] + 52, tail, anchor="start")

    # One provider box for both LLM routes. Partner models run on the provider's platform (Bedrock, Vertex AI,
    # OpenAI) in Databricks-owned accounts; a Model Provider Service uses yours. Open-source models stay in Databricks.
    ph = mps[1] - dests[0][0]
    provider = d.node(None, "Model provider", FX, dests[0][0], FW, " ", h=ph)
    logos((dests[0][0] + (ph - NH) / 2, 0, 0, FX, FX + FW), LLM_LOGOS)  # node() centers content in a taller box
    hop(dests[0], provider, "shared", "Databricks' key & contract")
    hop(mps, provider, "shared", "your key & contract")
    uc = d.node(DELTA, "Unity Catalog", FX, gated[2][0], FW, "grants · row filters · masks")
    hop(gated[2], uc, "token", "as the caller")
    # One provider box for the built-in connectors and your own registrations; only who owns the connection differs
    eh = gated[4][1] - gated[3][0]
    ext = d.node(None, "MCP provider", FX, gated[3][0], FW, " ", h=eh)
    logos((gated[3][0] + (eh - NH) / 2, 0, 0, FX, FX + FW), MCP_LOGOS, "+ your own")
    hop(gated[3], ext, "user", "per-user only")
    hop(gated[4], ext, "shared", "shared connection", -12)
    hop(gated[4], ext, "user", "per-user connection", 12)
    uc2 = d.node(DELTA, "Unity Catalog", FX, direct[0][0], FW, "grants · row filters · masks")
    hop(direct[0], uc2, "token", "as the caller")
    down = d.node(None, "Downstream calls", FX, direct[1][0], FW, "made by your MCP code")
    hop(direct[1], down, "token", "user authorization", -12)
    hop(direct[1], down, "shared", "app authorization (app SP)", 12)

    d.legend()
    return d

if __name__ == "__main__":
    opt = args(Path(__file__).parent / "destinations.svg")
    build(opt.theme).save(opt.out, png=opt.png, export=opt.export)
