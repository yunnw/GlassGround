import csv
import json
from pathlib import Path

SPLITS = ("clean", "physical", "resized", "warped", "rectified")


def load_tasks(data_dir="datasets", split="physical"):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    root = Path(data_dir)
    ann = root / "annotations"
    with open(ann / "tasks.json", encoding="utf-8") as f:
        tasks = json.load(f)
    with open(ann / "clean_screens.csv", encoding="utf-8", newline="") as f:
        screens = {r["clean_screenshot"]: r for r in csv.DictReader(f)}
    out = []
    if split == "clean":
        for name, items in tasks.items():
            screen = screens[name]
            for t in items:
                out.append({
                    "sample_id": f"clean/{name}::{t['tid']}",
                    "image_path": str(root / "images" / "clean" / screen["os"] / name),
                    "instruction": t["instruction"],
                    "type": t["type"],
                    "os": screen["os"],
                    "device": "clean",
                    "scene": "clean",
                })
        return out
    with open(ann / "photos.csv", encoding="utf-8", newline="") as f:
        photos = list(csv.DictReader(f))
    images = root / "images"
    for p in photos:
        for t in tasks[p["clean_screenshot"]]:
            if split == "physical":
                sample_id = f"{p['image']}::{t['tid']}"
                image_path = images / "physical" / p["image"]
            elif split == "resized":
                sample_id = f"resized/{p['image']}::{t['tid']}"
                image_path = images / "resized" / Path(p["image"]).with_suffix("") / f"{t['tid']}.jpg"
            else:
                sample_id = f"{split}/{p['image']}::{t['tid']}"
                image_path = images / split / p["image"]
            out.append({
                "sample_id": sample_id,
                "image_path": str(image_path),
                "instruction": t["instruction"],
                "type": t["type"],
                "os": p["os"],
                "device": p["device"],
                "scene": p["scene"],
            })
    return out
