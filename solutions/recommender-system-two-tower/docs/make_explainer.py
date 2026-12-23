"""Build explainer.html, a self-contained deck: every slide frame (one SVG per click) is rendered here and inlined
into explainer.template.html as a data: URI, so the one HTML file can be shared on its own. Each frame is drawn at
native size for one fixed content area (CONTENT_W x CONTENT_H) so text is the same size on every slide; the deck
places each frame 1:1 on a fixed 1600 x 900 stage and scales the whole stage to the window, never a frame on its own.

  uv run --no-project --with fonttools --with brotli python make_explainer.py

Slide 1 (the model):    timeline -> model_item -> model_user -> model (the two-tower starter under the timeline,
                        buckets two to a row: the item tower, then the user tower, then the similarity search)
Slide 2 (architecture): arch_1 .. arch_7 (make_architecture.py's build-up steps: the caller, offline training,
                        the user tower endpoint, batch scoring + AI Search, Lakebase, Kafka + Real-Time Mode,
                        the lookup)
Slide 3 (the features): timeline -> sdk_batch -> sdk_stream -> sdk_request (one time domain per click: its SDK card,
                        the arrow from its bar, its columns in the row; the last adds the model)
Slides 4-6:             train_vs_serve, training_row, request_anatomy, built by their own scripts minus the in-SVG
                        title (the slide caption is the title)
Slides 1 and 3 share one canvas, so the timeline sits at the same spot on every frame. The standalone diagrams next to
this script are untouched; they stay as static images to embed elsewhere.
"""

import base64
import re
import sys
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path.home() / ".claude" / "skills" / "diagramsmith" / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagramsmith  # noqa: E402
from diagramsmith import Diagram, load_theme  # noqa: E402
import make_architecture as arch  # noqa: E402
import make_feature_freshness as fresh  # noqa: E402
import make_request_anatomy as request  # noqa: E402
import make_starter_two_tower as starter  # noqa: E402
import make_train_vs_serve as train_serve  # noqa: E402
import make_training_row as training  # noqa: E402

CONTENT_W, CONTENT_H = 1560, 760  # the slide's diagram area; explainer.html has the same numbers
M = 40  # timeline margin
TT = 40  # timeline lane top: identical on every frame of slides 1 and 3
STARTER_Y = TT + 3 * 50 + 2 + 46  # below the timeline's tick labels


def timeline_canvas(theme):
    d = Diagram(CONTENT_W, CONTENT_H, theme, flows={"data": "features"})
    bars, AX = fresh.draw_timeline(d, CONTENT_W, M, TT)
    return d, bars, AX


@contextmanager
def no_title():
    """Build a standalone diagram without its title and subtitle (its key and legend stay)."""
    keep = diagramsmith.Diagram.header
    diagramsmith.Diagram.header = lambda self, *a, **k: None
    try:
        yield
    finally:
        diagramsmith.Diagram.header = keep


def frames(theme):
    out = {}
    d, *_ = timeline_canvas(theme)
    out["timeline"] = d

    _, sh = starter.size(ranker=False, header=False, width=CONTENT_W, cols=2)
    assert STARTER_Y + sh <= CONTENT_H, f"starter needs {STARTER_Y + sh} px, the slide has {CONTENT_H}"
    # one part per click: the item tower, then the user tower, then the similarity search that joins them
    for name, parts in (("model_item", ("item",)), ("model_user", ("item", "user")), ("model", starter.PARTS)):
        d, *_ = timeline_canvas(theme)
        d.out.append(f'<g transform="translate(0,{STARTER_Y})">')
        starter.draw(d, ranker=False, header=False, flow="data", width=CONTENT_W, cols=2, parts=parts)
        d.out.append("</g>")
        out[name] = d

    for upto in range(1, arch.STEPS + 1):  # the architecture, one part per click
        out[f"arch_{upto}"] = arch.build(theme, upto=upto)

    for upto, name in ((1, "sdk_batch"), (2, "sdk_stream"), (3, "sdk_request")):
        d, bars, AX = timeline_canvas(theme)
        fresh.draw_sdk(d, CONTENT_W, M, AX, bars, upto=upto)
        out[name] = d

    with no_title():
        out["train_vs_serve"] = train_serve.build(theme, ranker=False)
        out["training_row"] = training.build(theme)
        out["request_anatomy"] = request.build(theme, ranker=False)
    for name, d in out.items():
        assert d.W <= CONTENT_W and d.H <= CONTENT_H, f"{name} is {d.W} x {d.H}; the slide has {CONTENT_W} x {CONTENT_H}"
    return out


if __name__ == "__main__":
    here = Path(__file__).resolve().parent
    html = (here / "explainer.template.html").read_text()
    for name, d in frames(load_theme("databricks")).items():
        uri = "data:image/svg+xml;base64," + base64.b64encode(d.render().encode()).decode()
        html = html.replace("{{" + name + "}}", uri)
    left = re.findall(r"\{\{(\w+)\}\}", html)
    assert not left, f"no frame for {left}"
    out = here / "explainer.html"
    out.write_text(html)
    print("wrote", out, f"({len(html) // 1024} KB)")
