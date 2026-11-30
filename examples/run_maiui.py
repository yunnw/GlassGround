import argparse
import json
import re

from PIL import Image

from glassground import SPLITS, load_tasks

MODEL = "Tongyi-MAI/MAI-UI-8B"
REVISION = "e00a0097abb9cc621cac5172d8c4809f0839c94e"
COORD_SCALE = 1000.0
MIN_PIXELS = 16 * 16 * 4
MAX_PIXELS = 4096 * 32 * 32
MAX_NEW_TOKENS = 512
REGROUND_CROP = 0.5
SYSTEM_PROMPT = """You are a GUI grounding agent.
## Task
Given a screenshot and the user's grounding instruction. Your task is to accurately locate a UI element based on the user's instructions.
First, you should carefully examine the screenshot and analyze the user's instructions,  translate the user's instruction into a effective reasoning process, and then provide the final coordinate.
## Output Format
Return a json object with a reasoning process in <grounding_think></grounding_think> tags, a [x,y] format coordinate within <answer></answer> XML tags:
<grounding_think>...</grounding_think>
<answer>
{"coordinate": [x,y]}
</answer>
## Input instruction
"""


def parse_point(text):
    m = re.findall(r"\((\d+),\s*(\d+)\)", text or "")
    if not m:
        m = re.findall(r"\[(\d+),\s*(\d+)\]", text or "")
    return (int(m[-1][0]), int(m[-1][1])) if m else None


def load_first_pass(path):
    points = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                points.setdefault(row["sample_id"], row.get("point"))
    return points


def reground_crop(image, point):
    w, h = image.size
    cw, ch = max(1, int(w * REGROUND_CROP)), max(1, int(h * REGROUND_CROP))
    x0 = max(0, min(int(point[0] - cw / 2), w - cw))
    y0 = max(0, min(int(point[1] - ch / 2), h - ch))
    return image.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h)), (x0, y0, cw, ch)


def main():
    ap = argparse.ArgumentParser(description="Run MAI-UI-8B on GlassGround and write a prediction file.")
    ap.add_argument("--data", default="datasets")
    ap.add_argument("--split", default="physical", choices=SPLITS)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=48)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reground", default=None, help="single-pass prediction file; crop around each point and ground again (ReGround)")
    args = ap.parse_args()

    tasks = sorted(load_tasks(args.data, args.split), key=lambda t: t["sample_id"])
    if args.limit:
        tasks = tasks[:args.limit]
    first_pass = load_first_pass(args.reground) if args.reground else None

    from transformers import AutoProcessor
    from vllm import LLM, SamplingParams

    llm = LLM(model=MODEL, revision=REVISION, trust_remote_code=True, dtype="bfloat16", seed=args.seed,
              gpu_memory_utilization=0.9, max_model_len=16384, limit_mm_per_prompt={"image": 1},
              mm_processor_kwargs={"min_pixels": MIN_PIXELS, "max_pixels": MAX_PIXELS})
    processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION, trust_remote_code=True)
    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS, seed=args.seed)

    def build_prompt(instruction):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
            {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": instruction}]},
        ]
        return processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for i in range(0, len(tasks), args.batch_size):
            batch = tasks[i:i + args.batch_size]
            images = [Image.open(t["image_path"]).convert("RGB") for t in batch]
            if first_pass is None:
                inputs, boxes, rows = images, [None] * len(batch), list(range(len(batch)))
                points = [None] * len(batch)
            else:
                points = [first_pass.get(t["sample_id"]) for t in batch]
                inputs, boxes, rows = [], [], []
                for j, (im, p) in enumerate(zip(images, points)):
                    if p is not None:
                        crop, box = reground_crop(im, p)
                        inputs.append(crop)
                        boxes.append(box)
                        rows.append(j)
            texts = [None] * len(batch)
            if inputs:
                outputs = llm.generate([{"prompt": build_prompt(batch[j]["instruction"]), "multi_modal_data": {"image": im}}
                                        for j, im in zip(rows, inputs)], sampling)
                for j, box, o in zip(rows, boxes, outputs):
                    texts[j] = o.outputs[0].text
                    xy = parse_point(texts[j])
                    if xy is None:
                        continue
                    if box is None:
                        w, h = images[j].size
                        points[j] = [xy[0] / COORD_SCALE * w, xy[1] / COORD_SCALE * h]
                    else:
                        x0, y0, cw, ch = box
                        points[j] = [x0 + xy[0] / COORD_SCALE * cw, y0 + xy[1] / COORD_SCALE * ch]
            for t, point, text in zip(batch, points, texts):
                f.write(json.dumps({"sample_id": t["sample_id"], "point": point, "response": text}, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{min(i + args.batch_size, len(tasks))} / {len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
