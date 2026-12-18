# PPE Detection

Detects people, hard hats and safety vests in images (CPU inference) and reports a
per-person compliance verdict. No fine-tuning: uses community pre-trained weights.

## Pipeline

1. **Preprocess** – image resized (letterboxed) to `imgsz` (default 416) by Ultralytics.
2. **Features + detection** – YOLOv8 backbone/head
   ([killuminati1/construction-ppe-yolov8](https://huggingface.co/killuminati1/construction-ppe-yolov8),
   Apache-2.0, YOLOv8**s**, 19 classes; auto-downloaded to `models/` on first run).
3. **Association** – each PPE box is assigned to the person box containing its center.
4. **Verdict** per person: 🟢 `compliant` (helmet + vest seen) · 🔴 `non-compliant`
   (explicit `No-Helmet` / `No-Vest`) · 🟠 `unverified` (item neither confirmed nor refuted).

## Layout

```
app.py                 Gradio demo
configs/default.yaml   model path/thresholds, class-name roles, required PPE
src/ppe/
  config.py            typed config loader
  weights.py           Hugging Face download
  detector.py          YOLO wrapper -> Detection objects
  compliance.py        detections -> per-person verdicts (pure logic, unit-tested)
  visualize.py         drawing
  pipeline.py          detector + compliance + drawing
  cli.py               command-line entry
tests/                 pytest for compliance logic
```

## Run

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python app.py                                   # demo UI
.venv\Scripts\python -m pytest                                # tests
$env:PYTHONPATH="src"; .venv\Scripts\python -m ppe.cli photo.jpg -o outputs/out.jpg
```

## Notes

- The weights were trained at 640px; 416 is faster but may lose small objects. Try 640 in the UI.
- Using another model: edit `model.path` and the `classes` mapping in `configs/default.yaml`.
- The model is YOLOv8-small, not nano; no nano PPE model with helmet/vest/person classes was
  found with a clear license. Fine-tuning a nano on the Hard Hat Workers dataset is the later step.
