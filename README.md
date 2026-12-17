# Costa Rica dummy plates

Generates dummy Costa Rica licence plates (format ABC-123), blurs them like GeoGuessr does, and tests how much of the number can be recovered from the blur by template matching. All plates are invented and drawn with a stand-in font (Arial on Windows, DejaVu Sans on Linux).

## Files

| File | Purpose |
|---|---|
| `gen_plates.py` | Dummy plates, sharp and blurred, named after their number |
| `sim_photos.py` | Turns dummy plates into simulated photos: perspective, dirt, uneven light, loose crop box (levels easy, medium, hard) |
| `recover_plate.py` | Recovers the number from a blurred plate; `--photo` for simulated photos |
| `eval_recover.py` | Runs the recovery on plates with known numbers and reports accuracy and confidence calibration |
| `report.txt` | Results of the last full evaluation run |

`plates/`, `photos/` and `results/` are generated and not tracked in git.

## Setup

```
pip install pillow opencv-python numpy
```

## Usage

```
python gen_plates.py --count 2000 --out plates
python sim_photos.py --count 20 --level easy --out photos

python recover_plate.py plates/blurred/<number>.jpg --top 10
python recover_plate.py photos/blurred/<number>.jpg --photo --top 10

python eval_recover.py run --n 10
python eval_recover.py run --n 5 photo_calib photo_easy_new photo_easy_old
python eval_recover.py report
```

Photo mode takes about a minute per plate, longer on slower machines.

## Results (from report.txt)

| Test | Exact number | Characters correct |
|---|---|---|
| Flat plate, known layout | 95% | 98% |
| Flat plate, unknown blur and offset | 60% | 86% |
| Flat plate, heavy blur (sigma 24) | 72% | 89% |
| Flat plate, other font | 10% | 63% |
| Simulated photo, easy | 40% | 78% |
| Simulated photo, medium | 35% | 72% |
| Simulated photo, hard | 5% | 39% |

The method needs the exact font and layout of the plates it reads. With a different font it fails, which also holds for real plates.
