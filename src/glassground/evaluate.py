import argparse
import json
import math
from collections import defaultdict
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

SPLITS = ("clean", "physical", "resized", "warped", "rectified")
CONDITION_SPLITS = ("resized", "warped")
DEVICES = ("aria", "aria2", "quest3", "galaxyxr")
LIGHTINGS = ("indoor_dark", "indoor_lamp", "outdoor_shade", "outdoor_sun")
BREAKDOWNS = (("device", "device"), ("lighting", "scene"), ("task type", "type"), ("os", "os"))


def point_in_polygon(point, polygon):
    x, y = point
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


def split_of(sample_id):
    head = sample_id.split("/", 1)[0]
    return head if head in ("clean", "rectified") + CONDITION_SPLITS else "physical"


def solve_linear(a, b):
    n = len(b)
    m = [list(map(float, row)) + [float(v)] for row, v in zip(a, b)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        m[col], m[pivot] = m[pivot], m[col]
        for r in range(col + 1, n):
            f = m[r][col] / m[col][col]
            for c in range(col, n + 1):
                m[r][c] -= f * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))) / m[r][r]
    return x


def homography(src, dst):
    a, b = [], []
    for (x, y), (u, v) in zip(src, dst):
        a.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        b.append(u)
        a.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        b.append(v)
    return solve_linear(a, b) + [1.0]


def apply_homography(h, points):
    out = []
    for x, y in points:
        w = h[6] * x + h[7] * y + h[8]
        out.append([(h[0] * x + h[1] * y + h[2]) / w, (h[3] * x + h[4] * y + h[5]) / w])
    return out


def rectified_ground_truth(physical):
    out = {}
    cache = {}
    for sid, entry in physical.items():
        key = entry["image_id"]
        if key not in cache:
            w, h = entry["clean_wh"]
            cache[key] = homography(entry["corners"], [[0, 0], [w, 0], [w, h], [0, h]])
        mapped = dict(entry)
        mapped["gt_polygon"] = apply_homography(cache[key], entry["gt_polygon"])
        out["rectified/" + sid] = mapped
    return out


def load_ground_truth(data_dir, splits):
    gt_dir = Path(data_dir) / "annotations" / "gt"
    out = {s: {} for s in splits}
    if any(s in ("clean", "physical", "rectified") for s in splits):
        physical = {}
        for sid, entry in json.load(open(gt_dir / "gt.json", encoding="utf-8"))["gt"].items():
            s = split_of(sid)
            if s in out:
                out[s][sid] = entry
            if s == "physical":
                physical[sid] = entry
        if "rectified" in splits:
            out["rectified"] = rectified_ground_truth(physical)
    if any(s in CONDITION_SPLITS for s in splits):
        for sid, entry in json.load(open(gt_dir / "gt_conditions.json", encoding="utf-8"))["gt"].items():
            s = split_of(sid)
            if s in out:
                out[s][sid] = entry
    return out


def load_predictions(path):
    preds = {}
    duplicates = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sid = row["sample_id"]
            if sid in preds:
                duplicates += 1
                continue
            preds[sid] = row.get("point", row.get("point_px"))
    return preds, duplicates


def valid_point(point):
    if not isinstance(point, (list, tuple)) or len(point) != 2:
        return False
    for v in point:
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            return False
    return True


def percent(correct, total, digits=2):
    if total == 0:
        return "n/a"
    x = Fraction(100 * correct, total)
    q = Decimal(1).scaleb(-digits)
    return str((Decimal(x.numerator) / Decimal(x.denominator)).quantize(q, rounding=ROUND_HALF_UP))


def score_split(gt, preds):
    res = {"total": len(gt), "submitted": 0, "missing": 0, "invalid": 0, "correct": 0}
    groups = {name: defaultdict(lambda: [0, 0]) for name, _ in BREAKDOWNS}
    cells = defaultdict(lambda: [0, 0])
    for sid, entry in gt.items():
        hit = False
        if sid in preds:
            res["submitted"] += 1
            point = preds[sid]
            if valid_point(point):
                hit = point_in_polygon(point, entry["gt_polygon"])
            else:
                res["invalid"] += 1
        else:
            res["missing"] += 1
        res["correct"] += hit
        for name, field in BREAKDOWNS:
            g = groups[name][entry.get(field, "")]
            g[0] += hit
            g[1] += 1
        c = cells[(entry.get("device", ""), entry.get("scene", ""))]
        c[0] += hit
        c[1] += 1
    res["accuracy"] = percent(res["correct"], res["total"])
    res["by"] = {name: {k: {"correct": v[0], "total": v[1], "accuracy": percent(v[0], v[1])} for k, v in sorted(g.items())} for name, g in groups.items()}
    res["by_device_lighting"] = {f"{d}|{l}": {"correct": v[0], "total": v[1], "accuracy": percent(v[0], v[1])} for (d, l), v in sorted(cells.items())}
    return res


def evaluate(pred_path, data_dir, splits=None):
    preds, duplicates = load_predictions(pred_path)
    present = sorted({split_of(sid) for sid in preds}, key=SPLITS.index)
    splits = list(splits) if splits else present
    gt = load_ground_truth(data_dir, splits)
    known = set().union(*[set(g) for g in gt.values()]) if gt else set()
    unknown = sum(1 for sid in preds if split_of(sid) in splits and sid not in known)
    return {"predictions": str(pred_path), "duplicates_ignored": duplicates, "unknown_sample_ids": unknown,
            "splits": {s: score_split(gt[s], preds) for s in splits}}


def print_report(report):
    print(f"predictions: {report['predictions']}")
    if report["duplicates_ignored"]:
        print(f"duplicate sample_ids ignored (first one kept): {report['duplicates_ignored']}")
    if report["unknown_sample_ids"]:
        print(f"sample_ids not in the ground truth (ignored): {report['unknown_sample_ids']}")
    for split, r in report["splits"].items():
        print()
        print(f"[{split}]  accuracy {r['accuracy']}  ({r['correct']} / {r['total']})")
        print(f"  submitted {r['submitted']}   missing {r['missing']} (counted as wrong)   invalid {r['invalid']} (counted as wrong)")
        for name, _ in BREAKDOWNS:
            rows = r["by"][name]
            if len(rows) < 2:
                continue
            print(f"  by {name}")
            for k, v in rows.items():
                print(f"    {k:22s} {v['accuracy']:>6s}  ({v['correct']} / {v['total']})")
        cells = r["by_device_lighting"]
        if all(f"{d}|{l}" in cells for d in DEVICES for l in LIGHTINGS):
            print("  by device x lighting")
            print("    " + " " * 10 + "".join(f"{l:>15s}" for l in LIGHTINGS))
            for d in DEVICES:
                print("    " + f"{d:10s}" + "".join(f"{cells[f'{d}|{l}']['accuracy']:>15s}" for l in LIGHTINGS))


def main():
    ap = argparse.ArgumentParser(description="Score GlassGround predictions.")
    ap.add_argument("--pred", required=True, help="JSONL file, one line per instance: {\"sample_id\": ..., \"point\": [x, y]}")
    ap.add_argument("--data", default="datasets", help="dataset directory (contains annotations/ and images/)")
    ap.add_argument("--split", nargs="+", choices=SPLITS, default=None, help="splits to score (default: every split that appears in the prediction file)")
    ap.add_argument("--out", default=None, help="write the full report as JSON")
    args = ap.parse_args()
    report = evaluate(args.pred, args.data, args.split)
    print_report(report)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
