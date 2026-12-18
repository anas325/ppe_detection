"""Gradio demo: python app.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

import gradio as gr  # noqa: E402

from ppe.config import load_config  # noqa: E402
from ppe.pipeline import PPEPipeline  # noqa: E402

cfg = load_config()
pipeline = PPEPipeline(cfg)

_ICON = {"ok": "✅", "missing": "❌", "unknown": "❔"}
_VERDICT_ICON = {"compliant": "🟢", "non-compliant": "🔴", "unverified": "🟠"}


def infer(image, conf, imgsz):
    if image is None:
        return None, []
    res = pipeline.run(image, conf=conf, imgsz=int(imgsz))
    rows = [
        [
            i,
            f"{_VERDICT_ICON[r.verdict.value]} {r.verdict.value}",
            *[f"{_ICON[r.items[k].value]} {r.items[k].value}" if k in r.items else "-" for k in ("helmet", "vest")],
            f"{r.person.conf:.2f}",
        ]
        for i, r in enumerate(res.reports, 1)
    ]
    return res.annotated, rows


with gr.Blocks(title="PPE Detection") as demo:
    gr.Markdown(
        "# PPE Detection\nUpload a photo. Each person gets a verdict: "
        "🟢 compliant · 🔴 non-compliant (explicit missing item) · 🟠 unverified (item not seen)."
    )
    with gr.Row():
        with gr.Column():
            inp = gr.Image(type="numpy", label="Input", sources=["upload", "webcam"])
            conf = gr.Slider(0.05, 0.9, value=cfg.model.conf, step=0.05, label="Confidence threshold")
            imgsz = gr.Dropdown([320, 416, 512, 640], value=cfg.model.imgsz, label="Inference size (px)")
            btn = gr.Button("Detect", variant="primary")
        with gr.Column():
            out = gr.Image(label="Result")
            table = gr.Dataframe(headers=["#", "Verdict", "Helmet", "Vest", "Person conf"], interactive=False)
    btn.click(infer, [inp, conf, imgsz], [out, table])

if __name__ == "__main__":
    demo.launch()
