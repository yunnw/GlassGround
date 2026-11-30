import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

CONDITIONS = ("resized", "warped", "rectified")
RESIZED_BACKGROUND = 120
JPEG_QUALITY = 92


def bbox_quad(b):
    x0, y0, x1, y1 = b
    return np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def polygon_area(points):
    p = np.asarray(points, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1))))


def condition_image_path(images_dir, condition, photo, task_id=None):
    if condition == "resized":
        return Path(images_dir) / "resized" / Path(photo).with_suffix("") / f"{task_id}.jpg"
    return Path(images_dir) / condition / photo


def make_warped(photo_img, clean_img, corners):
    hr, wr = photo_img.shape[:2]
    w = int(max(np.linalg.norm(corners[1] - corners[0]), np.linalg.norm(corners[2] - corners[3])))
    h = int(max(np.linalg.norm(corners[3] - corners[0]), np.linalg.norm(corners[2] - corners[1])))
    w, h = max(2, w), max(2, h)
    small = cv2.resize(clean_img, (w, h), interpolation=cv2.INTER_AREA)
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]), corners)
    warped = cv2.warpPerspective(small, m, (wr, hr))
    mask = np.zeros((hr, wr), np.uint8)
    cv2.fillConvexPoly(mask, np.int32(corners), 255)
    alpha = (cv2.GaussianBlur(cv2.erode(mask, np.ones((3, 3), np.uint8)), (0, 0), 2).astype(np.float32) / 255.0)[..., None]
    return (photo_img * (1 - alpha) + warped * alpha).astype(np.uint8)


def make_resized(clean_img, photo_shape, clean_bbox, target_quad):
    hr, wr = photo_shape[:2]
    hc, wc = clean_img.shape[:2]
    rq = np.asarray(target_quad, float)
    rb = [rq[:, 0].min(), rq[:, 1].min(), rq[:, 0].max(), rq[:, 1].max()]
    cb = clean_bbox
    target_area = max(1.0, polygon_area(rq))
    clean_area = max(1.0, (cb[2] - cb[0]) * (cb[3] - cb[1]))
    s = math.sqrt(target_area / clean_area)
    sw, sh = max(1, int(round(wc * s))), max(1, int(round(hc * s)))
    scaled = cv2.resize(clean_img, (sw, sh), interpolation=cv2.INTER_LINEAR if s > 1 else cv2.INTER_AREA)
    ccx, ccy = (cb[0] + cb[2]) / 2 * s, (cb[1] + cb[3]) / 2 * s
    rcx, rcy = (rb[0] + rb[2]) / 2, (rb[1] + rb[3]) / 2
    offx, offy = int(round(rcx - ccx)), int(round(rcy - ccy))
    offx = min(max(offx, 0), wr - sw) if sw <= wr else (wr - sw) // 2
    offy = min(max(offy, 0), hr - sh) if sh <= hr else (hr - sh) // 2
    canvas = np.full((hr, wr, 3), RESIZED_BACKGROUND, np.uint8)
    x0, y0 = max(0, offx), max(0, offy)
    x1, y1 = min(wr, offx + sw), min(hr, offy + sh)
    if x1 > x0 and y1 > y0:
        canvas[y0:y1, x0:x1] = scaled[y0 - offy:y0 - offy + (y1 - y0), x0 - offx:x0 - offx + (x1 - x0)]
    box = [cb[0] * s + offx, cb[1] * s + offy, cb[2] * s + offx, cb[3] * s + offy]
    box = [float(np.clip(box[0], 0, wr)), float(np.clip(box[1], 0, hr)), float(np.clip(box[2], 0, wr)), float(np.clip(box[3], 0, hr))]
    return canvas, box


def make_rectified(photo_img, corners, clean_wh):
    w, h = clean_wh
    m = cv2.getPerspectiveTransform(np.float32(corners), np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
    return cv2.warpPerspective(photo_img, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def process_photo(job):
    data_dir, out_dir, conditions, write_images, item = job
    images = Path(data_dir) / "images"
    photo_img = cv2.imread(str(images / "physical" / item["photo"]))
    clean_img = cv2.imread(str(images / "clean" / item["os"] / item["clean"]))
    if photo_img is None or clean_img is None:
        raise FileNotFoundError(item["photo"])
    hc, wc = clean_img.shape[:2]
    corners = np.float32(item["corners"])
    full = cv2.getPerspectiveTransform(bbox_quad([0, 0, wc, hc]), corners)
    answers = {}

    def save(path, img, params=None):
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), img, params or []):
            raise OSError(f"cannot write {path}")

    if "warped" in conditions and write_images:
        save(condition_image_path(out_dir, "warped", item["photo"]), make_warped(photo_img, clean_img, corners), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    if "rectified" in conditions and write_images:
        save(condition_image_path(out_dir, "rectified", item["photo"]), make_rectified(photo_img, item["corners"], item["clean_wh"]))
    for task_id, clean_bbox in item["tasks"]:
        quad = cv2.perspectiveTransform(bbox_quad(clean_bbox).reshape(-1, 1, 2), full).reshape(-1, 2).round(2).tolist()
        if "warped" in conditions:
            answers[f"warped/{item['photo']}::{task_id}"] = quad
        if "resized" in conditions:
            canvas, box = make_resized(clean_img, photo_img.shape, clean_bbox, quad)
            answers[f"resized/{item['photo']}::{task_id}"] = bbox_quad(box).tolist()
            if write_images:
                save(condition_image_path(out_dir, "resized", item["photo"], task_id), canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    return answers


def load_photos(data_dir):
    with open(Path(data_dir) / "annotations" / "gt" / "gt.json", encoding="utf-8") as f:
        gt = json.load(f)["gt"]
    photos = {}
    for sample_id, e in gt.items():
        if sample_id.startswith("clean/"):
            continue
        item = photos.setdefault(e["image_id"], {"photo": e["image_id"], "clean": e["clean"], "os": e["os"],
                                                 "corners": e["corners"], "clean_wh": e["clean_wh"], "tasks": []})
        item["tasks"].append((e["task_id"], e["clean_bbox"]))
    return [photos[k] for k in sorted(photos)]


def compare_with_annotations(data_dir, answers):
    with open(Path(data_dir) / "annotations" / "gt" / "gt_conditions.json", encoding="utf-8") as f:
        ref = json.load(f)["gt"]
    exact = 0
    worst = 0.0
    missing = 0
    for sample_id, quad in answers.items():
        if sample_id not in ref:
            missing += 1
            continue
        d = float(np.abs(np.asarray(quad, float) - np.asarray(ref[sample_id]["gt_polygon"], float)).max())
        exact += d == 0.0
        worst = max(worst, d)
    print(f"answers compared with gt_conditions.json: {len(answers)} computed, {exact} identical, {missing} not in the file, largest difference {worst:.4f} px")


def main():
    ap = argparse.ArgumentParser(description="Generate the Resized, Warped and Rectified images from the clean screenshots and photos.")
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--condition", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
    ap.add_argument("--out", default=None, help="output images directory (default: <data>/images)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos")
    ap.add_argument("--check-only", action="store_true", help="recompute the answers and compare with gt_conditions.json without writing images")
    args = ap.parse_args()

    out_dir = args.out or str(Path(args.data) / "images")
    photos = load_photos(args.data)
    if args.limit:
        photos = photos[:args.limit]
    jobs = [(args.data, out_dir, tuple(args.condition), not args.check_only, p) for p in photos]
    answers = {}
    with Pool(args.workers) as pool:
        for i, part in enumerate(pool.imap_unordered(process_photo, jobs, chunksize=4), 1):
            answers.update(part)
            if i % 500 == 0 or i == len(jobs):
                print(f"{i} / {len(jobs)} photos", flush=True)
    if answers:
        compare_with_annotations(args.data, answers)


if __name__ == "__main__":
    main()
