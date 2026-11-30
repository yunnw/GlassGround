<h1 align="center">GlassGround: GUI Grounding Beyond Native Screenshots with Egocentric Wearable Vision</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.33760"><img src="https://img.shields.io/badge/arXiv-2611.33760-b31b1b?logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://huggingface.co/datasets/yunnwa/GlassGround"><img src="https://img.shields.io/badge/Dataset-Hugging%20Face-ffd21e?logo=huggingface&logoColor=black" alt="Dataset"></a>
  <a href="#live-headset-prototype"><img src="https://img.shields.io/badge/Demo-Video-4c72b0" alt="Demo"></a>
</p>

![The same task is grounded correctly on the native screenshot and incorrectly on the wearable camera image](assets/teaser.png)

Wearable assistants that cannot access a phone's screenshots must localize interface elements from camera observations, yet existing GUI grounding benchmarks primarily evaluate native screenshots. GlassGround pairs native screenshots with wearable camera observations of the same screen while holding the GUI state, instruction, and target fixed, so that it measures how the change of observation affects grounding accuracy.

The benchmark contains 3,250 tasks across iOS and Android, captured with four wearable devices under four viewing conditions. Across ten open-source models, mean grounding accuracy drops from 94.8% on native screenshots to 48.5% on camera images.

## Evaluating a Model

### 1. Get the code and data

```bash
git clone https://github.com/yunnw/GlassGround.git
cd GlassGround
pip install -e .
```

The data is hosted on [Hugging Face](https://huggingface.co/datasets/yunnwa/GlassGround). Download it into `datasets/` and extract the images:

```bash
pip install -U huggingface_hub
hf download yunnwa/GlassGround --repo-type dataset --local-dir datasets
cd datasets && unzip -q 'images_*.zip' && cd ..
```

### 2. Generate predictions

For each task, the model receives one image and one instruction and outputs a point on the image.

Load the task list with `load_tasks`. Set `split` to `"physical"` for camera images or `"clean"` for native screenshots:

```python
from glassground import load_tasks

tasks = load_tasks("datasets", split="physical")
```

Each task is a dictionary. Evaluation uses three of its fields:

| Field | Content |
|---|---|
| `image_path` | Path to the input image |
| `instruction` | Instruction, e.g. `"Follow this account"` |
| `sample_id` | Sample ID, written to the prediction file unchanged |

Run your model (`model` below) on each task to obtain pixel coordinates `(x, y)` on the input image, and write one line per task:

```python
import json

with open("predictions.jsonl", "w") as f:
    for task in tasks:
        x, y = model(task["image_path"], task["instruction"])
        f.write(json.dumps({"sample_id": task["sample_id"], "point": [x, y]}) + "\n")
```

The prediction file is in JSONL format, one sample per line:

```json
{"sample_id": "ios/aria/indoor_lamp/aria0906_lamp_IMG_6806.jpg::IMG_6806_1", "point": [760, 710]}
```

A complete example with vLLM and MAI-UI-8B:

```bash
pip install -r examples/requirements.txt
python examples/run_maiui.py --data datasets --split physical --out predictions.jsonl
```

### 3. Score

Scoring depends only on the Python standard library:

```bash
python -m glassground.evaluate --pred predictions.jsonl --data datasets
```

Output for MAI-UI-8B:

```text
[physical]  accuracy 46.10  (23972 / 52000)
  submitted 52000   missing 0 (counted as wrong)   invalid 13 (counted as wrong)
  by device
    aria                    15.32  (1991 / 13000)
    aria2                   41.98  (5457 / 13000)
    galaxyxr                58.08  (7551 / 13000)
    quest3                  69.02  (8973 / 13000)
  by lighting
    indoor_dark             51.51  (6696 / 13000)
    indoor_lamp             58.48  (7603 / 13000)
    outdoor_shade           47.79  (6213 / 13000)
    outdoor_sun             26.62  (3460 / 13000)
```

A prediction is correct if the point falls inside the target region. Missing samples and invalid coordinates count as incorrect.

## Baseline Results

<p align="center"><img src="assets/baseline_results.png" width="760" alt="Grounding accuracy of each model on native screenshots (Clean) and wearable camera images (Physical); the length of each line is the gap"></p>

Single-pass accuracy. Results for the intermediate observation stages and for each device and viewing condition are given in Table 1 and the supplementary material of the paper.

## Intermediate Observations

![The same task at each observation stage](assets/observation_stages.png)

To analyze where the gap comes from, the paper constructs intermediate observations between native screenshots and camera images. Mean accuracy of the open-source models is 94.8% on Clean, 85.4% on Resized, 77.7% on Warped, and 48.5% on Physical; Rectified reaches 63.1%.

- **Resized** scales the screenshot so that the target area matches the camera image.
- **Warped** projects the screenshot into the camera image with a homography from the human-verified screen corners, keeping the real background.
- **Rectified** warps the screen in the camera image back to a front-facing view using the screen corners. The screen content is still camera-captured.

### Evaluating on intermediate observations

These observations are generated locally, and their ground truth is already included in the annotations. Once generated, they are evaluated in the same way; only `split` changes.

**Generate the images**

```bash
pip install -e ".[conditions]"
python -m glassground.conditions --data datasets --condition resized warped rectified
```

The images are written under `datasets/images/`:

| Folder | Images | Note |
|---|---|---|
| `resized/` | 52,000 (about 6.4 GB) | One per sample |
| `warped/` | 8,576 | One per camera image |
| `rectified/` | 8,576 | One per camera image |

To generate only one of them, pass a single condition, e.g. `--condition warped`.

**Generate predictions**

Set `split` to `"resized"`, `"warped"`, or `"rectified"`; the rest of the code is unchanged. Coordinates refer to the generated image:

```python
tasks = load_tasks("datasets", split="warped")
```

The same applies to the example script:

```bash
python examples/run_maiui.py --data datasets --split warped --out predictions_warped.jsonl
```

**Score**

The command is unchanged; the observation type is identified from the sample IDs:

```bash
python -m glassground.evaluate --pred predictions_warped.jsonl --data datasets
```

## ReGround

ReGround is the two-pass inference strategy used in the paper. It crops a region half the width and height of the original image, centered on the first-pass prediction, resizes the crop back to the original image size, grounds again, and maps the result back to the original coordinates. If the second pass gives no valid coordinate, the first-pass prediction is kept.

The example script reads a first-pass prediction file with `--reground` and writes the second-pass predictions:

```bash
python examples/run_maiui.py --data datasets --split physical --out single_pass.jsonl
python examples/run_maiui.py --data datasets --split physical --out reground.jsonl \
    --reground single_pass.jsonl
```

Scoring is unchanged.

## Dataset

<p align="center"><img src="assets/paired_observations.jpg" width="720" alt="A complete pairing for one GUI state: the native screenshot with its tasks, and 16 camera images from 4 devices under 4 viewing conditions"></p>

| Item | Details |
|---|---|
| GUI states | 536 (303 iOS, 233 Android) from 102 applications |
| Grounding tasks | 3,250 |
| Camera images | 8,576 (16 per GUI state) |
| Physical instances | 52,000 |
| Devices | Meta Project Aria Gen 1, Meta Project Aria Gen 2, Meta Quest 3, Samsung Galaxy XR |
| Viewing conditions | Indoor-Dark, Indoor-Lamp, Outdoor-Shade, Outdoor-Sun |

```
datasets/
├── images/
│   ├── clean/<os>/                      native screenshots
│   └── physical/<os>/<device>/<scene>/  wearable camera images
└── annotations/
    ├── tasks.json            tasks on each screenshot: instruction, type, target box
    ├── photos.csv            device, viewing condition and paired screenshot of each camera image
    ├── clean_screens.csv     application, category and OS of each screenshot
    └── gt/
        ├── gt.json               target regions and screen corners for Clean and Physical
        └── gt_conditions.json    target regions for Resized and Warped
```

<details>
<summary>Annotation fields, sample IDs, and scoring details</summary>

**Sample IDs.** A camera-image sample is `<image path>::<task ID>`, e.g. `ios/aria/indoor_lamp/aria0906_lamp_IMG_6806.jpg::IMG_6806_1`. Samples of the other observations add the prefix `clean/`, `resized/`, `warped/`, or `rectified/`.

**Main fields of `gt.json`.** `gt_polygon` is the target polygon in image pixel coordinates. `corners` are the human-verified screen corners (top-left, top-right, bottom-right, bottom-left). `clean_bbox` is the target box on the screenshot. `geom` is the source of the polygon: `homography`, `mesh`, or `clean_rect`.

**Folder names.** Devices are `aria`, `aria2`, `quest3`, and `galaxyxr`. Viewing conditions are `indoor_dark`, `indoor_lamp`, `outdoor_shade`, and `outdoor_sun`.

**Scoring.** A point inside the polygon is correct. Missing samples and invalid coordinates are incorrect. If a sample ID appears more than once, the first occurrence is used. Accuracy is reported with two decimals.

**Reproducibility.** The open-source models in the paper were run with vLLM (bfloat16, temperature 0, at most 512 generated tokens, seed 42). Batched inference can change a few individual predictions between runs; accuracy differs by less than 0.1 points. Running `examples/run_maiui.py` with MAI-UI-8B on the released data gives 95.54 on Clean and 46.10 on Physical, compared with 95.45 and 45.80 in the paper. The difference on Physical comes mainly from the privacy processing applied before release (see [Privacy](#privacy)).

</details>

## Live Headset Prototype



https://github.com/user-attachments/assets/42f54e41-5aac-4230-b5c6-d9a2067c1c5b



![Frames from the demo video: (a) spoken request, (b) grounding overlay and rectified view, (c) step verification](assets/prototype.png)

The video shows a prototype running live on a Samsung Galaxy XR headset. The user states a task by voice, and the assistant, which observes the phone screen only through the headset camera, highlights the element to operate at each step. The video illustrates the application setting that GlassGround targets and is not an evaluation result. See Sec. 14 of the paper for details.

## Privacy

The camera images were captured by members of the research team. Before release, personal information in the screenshots was redacted and bystanders in the outdoor captures were pixelated; all tasks were kept. As a result, some images differ locally from the version used for the evaluations reported in the paper.

If you find a person who was not processed, or content that concerns you, please contact us at Yun.Wang1@uga.edu.

GlassGround is intended for research on GUI grounding, visual robustness, and wearable vision understanding. It is not intended for personal identification or the analysis of individual behavior.

## Citation

```bibtex
@article{wang2026glassground,
  title   = {GlassGround: GUI Grounding Beyond Native Screenshots with Egocentric Wearable Vision},
  author  = {Wang, Yun and Sun, Siyue and Du, Jiaying and Wei, Xinyi and Zhai, Xiaoming and An, Zhenlin and Liu, Ninghao},
  journal = {arXiv preprint arXiv:2611.33760},
  year    = {2026}
}
```

## License

The code is released under the [MIT License](LICENSE). The dataset (screenshots, camera images, and annotations) is released under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) for non-commercial research use; see [LICENSE-DATA](LICENSE-DATA).

Third-party application interfaces, trademarks, and content that appear in the screenshots and camera images remain the property of their respective owners and are included for research purposes only.
