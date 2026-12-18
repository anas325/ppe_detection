"""Command line: python -m ppe.cli image.jpg [-o out.jpg]"""
from __future__ import annotations

import argparse

import cv2

from .config import DEFAULT_CONFIG, load_config
from .pipeline import PPEPipeline


def main() -> None:
    p = argparse.ArgumentParser(description="Detect PPE compliance in an image.")
    p.add_argument("image")
    p.add_argument("-o", "--output", default="outputs/result.jpg")
    p.add_argument("--config", default=str(DEFAULT_CONFIG))
    p.add_argument("--conf", type=float)
    p.add_argument("--imgsz", type=int)
    args = p.parse_args()

    bgr = cv2.imread(args.image)
    if bgr is None:
        raise SystemExit(f"Cannot read image: {args.image}")
    pipe = PPEPipeline(load_config(args.config))
    res = pipe.run(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), args.conf, args.imgsz)

    for i, r in enumerate(res.reports, 1):
        items = ", ".join(f"{k}={v.value}" for k, v in r.items.items())
        print(f"person {i}: {r.verdict.value} ({items})")
    if not res.reports:
        print("no people detected")

    from pathlib import Path
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(args.output, cv2.cvtColor(res.annotated, cv2.COLOR_RGB2BGR))
    print(f"saved {args.output}")


if __name__ == "__main__":
    main()
