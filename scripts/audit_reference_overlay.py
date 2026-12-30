"""Compare a saved passage manifest against visible ink in a later PDF release."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pymupdf
from PIL import Image

from redacted_backend.config import Settings
from redacted_backend.documents.reference_registration import ReferenceRegistration
from redacted_backend.domain.passages import PassageRect
from redacted_backend.models.openai_gateway import (
    OpenAIHttpTransport,
)
from redacted_backend.documents.reference_overlay import grayscale, resize_matrix, panel, read_batch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "reference", "manifest", "baseline", "output"):
        p.add_argument(name, type=Path)
    p.add_argument("--astra", action="store_true", help="Send eligible crops to Astra for transcription")
    p.add_argument("--control", action="append", default=[], help="Also include this previously matched passage label")
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    statuses = json.loads(args.baseline.read_text())
    items = json.loads(args.manifest.read_text())
    results = {}
    pending = []
    cost = 0
    if args.astra:
        settings = Settings()
        if not settings.allow_paid_model_calls or not settings.openai_api_key:
            raise SystemExit("Configured model access unavailable")
        client = OpenAIHttpTransport(settings.openai_api_key.get_secret_value())
    with pymupdf.open(args.source) as source, pymupdf.open(args.reference) as reference:
        reg = ReferenceRegistration(reference)
        for page_num in sorted({p["page_number"] for p in items}):
            rows = [
                (p["label"], [PassageRect(**r) for r in p["rects"]])
                for p in items
                if p["page_number"] == page_num
            ]
            chosen = [
                (k, r)
                for k, r in rows
                if statuses[k] == "needs_review" or k in args.control
            ]
            if not chosen:
                continue
            match = reg.identify(
                source[page_num - 1],
                [r for _, rs in rows for r in rs],
                list(range(1, len(reference) + 1)),
            )
            if match:
                original = grayscale(source[page_num - 1])
                later = grayscale(reference[match.page - 1])
                affine = (
                    resize_matrix(match.reference, later)
                    @ np.vstack([match.transform, [0, 0, 1]])
                    @ resize_matrix(original, match.original)
                )
                aligned = cv2.warpAffine(
                    later,
                    affine[:2],
                    original.shape[::-1],
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderValue=255,
                )
            for key, rects in chosen:
                img = panel(original, aligned, rects) if match else None
                if img is None:
                    results[key] = {"status": "no_contour" if match else "unaligned"}
                    continue
                img.save(args.output / (key + ".png"))
                results[key] = {"status": "outlined"}
                pending.append(key)
    for i in range(0, len(pending), 3) if args.astra else ():
        batch = pending[i : i + 3]
        imgs = []
        for key in batch:
            with Image.open(args.output / (key + ".png")) as im:
                imgs.append((key, im.copy()))
        records, charge = read_batch(client, imgs)
        results.update(records)
        cost += charge
        print(batch, round(cost, 4), flush=True)
        (args.output / "results.json").write_text(
            json.dumps({"cost": cost, "results": results}, indent=2)
        )
    (args.output / "results.json").write_text(
        json.dumps({"cost": cost, "results": results}, indent=2)
    )


if __name__ == "__main__":
    main()
