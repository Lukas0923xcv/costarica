# Plate blur lab

Generates dummy Costa Rica licence plates (format ABC-123), places them into car photos, blurs them like GeoGuessr does, and tests two ways of reading the number back from the blur: a neural network and a template matcher. Everything runs locally; the heavy parts use an NVIDIA GPU.

All plates are invented and drawn with DejaVu Sans as a stand-in font, not the font real plates use.

The previous Python-only version is on the branch `v1` (`git checkout v1`, back with `git checkout main`).

## Parts

| Folder | What it does |
|---|---|
| `platesim/` | Rust generator: renders plates, composes them into scenes with perspective, dirt and lighting, applies the blur, writes datasets in parallel |
| `app/scenes.py` | Car scenes from a local SDXL model, and an optional pass that blends the plate edges without touching the plate itself |
| `app/nn.py` | ResNet-style network with one head per character, trained on generated data |
| `app/matcher.py` | Template matcher in PyTorch: fits plate pose, blur strength and lighting, then searches the characters |
| `app/evaluate.py` | Both methods on the same fixed test sets, plus a blur-strength sweep |
| `app/server.py`, `app/static/` | Local web app |

## Setup (Linux)

Needs an NVIDIA GPU with a current driver (`nvidia-smi` must work), Rust (`curl https://sh.rustup.rs -sSf | sh`), and Python 3.10 or newer with `venv`.

```
git clone https://github.com/Lukas0923xcv/costarica.git
cd costarica
./setup.sh
./run.sh
```

Then open http://localhost:8000. `setup.sh` builds the generator, creates `.venv` with PyTorch and the other packages, and checks that PyTorch sees the GPU. Run it again after a `git pull` that changes `platesim/` or `requirements.txt`.

Disk space: about 7 GB for the SDXL model (downloaded on first scene generation), and 1-2 GB per 300,000 training images.

## Usage

From the web app: Overview has a quick test (a few minutes) and an overnight run. Pipeline runs single steps and shows progress and logs. Try a plate picks a random test plate or takes an upload and shows both methods' answers. Results shows the evaluation tables, the blur sweep and how well the confidence matches the hit rate.

Same steps from the command line, inside `.venv`:

```
python -m app quicktest                  # small data, short training, quick evaluation
python -m app overnight                  # 2000 scenes, 300k plates, 20 epochs, full evaluation
python -m app scenes --n 200             # SDXL scenes into data/scenes
python -m app data --train 300000        # training and validation data
python -m app train --epochs 20
python -m app eval --mode quick          # or --mode full
python -m app recover some_blurred.jpg
```

The generator also works on its own:

```
./platesim/target/release/platesim dataset --out data/x --count 1000 --level medium --scenes data/scenes
./platesim/target/release/platesim plate --number KTR-402 --out plate.png
```

Levels: `flat` (plate fills the crop), `easy`, `medium`, `hard` (strong tilt, dirt, shadows), `mixed` (all four).

## How the two methods work

The network sees the blurred crop at 192 x 96 px. Six classifier heads read a 2 x 12 feature grid, so each head can focus on where its character sits. Its probabilities are calibrated on validation plates.

The template matcher uses the fact that blur is linear: the blurred plate equals the blurred background plus one blurred template per character, shifted to its place in the layout. It first finds the plate's pose (position, size, rotation, keystone, shear) and the blur strength with a model that doesn't depend on the characters, then searches the six characters, scoring whole batches of candidates at once. Lighting is a smooth gain and offset across the plate, fitted in closed form for every candidate.

## Limits

Both methods only know the stand-in font and the dummy layout. On a plate with another font they fail; an earlier test with a real plate photo found 2 of 6 characters.
