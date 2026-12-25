![Recyclables Image Classifier](docs/banner.svg)

# Recyclables Image Classifier

**Python · TensorFlow/Keras · Pillow · computer vision · CNN**

Can a small convolutional network sort photos of recyclables into seven materials, and which design choices help?

**Answer:** a 110,663-parameter network trained from scratch reached **73.3% accuracy** and a **macro F1 of 0.734** on 1,318 held-out photos. Depth helped. Extra width did not. It is a baseline, not yet good enough for unattended sorting.

![F1 score by material](reports/figures/class_scores.png)

## Results

| Held-out test images | Original run | Re-run with a new seed |
| --- | --- | --- |
| Accuracy | 0.733 | 0.728 |
| Macro F1 | 0.734 | 0.729 |
| 95% interval for macro F1 | 0.710 to 0.758 | 0.703 to 0.752 |

The new seed also changes which images are in the test set, so the close match suggests the result does not hang on one lucky split.

- **Green glass is easy** (F1 0.93, then 0.90). **Plastic is hard** (0.66, then 0.61). The most common mistake in both runs was plastic labelled as metal.
- **A third convolutional block was the best single change.** The best network is also 232 times smaller than the flatten-layer version, which scored lower.
- **None of the five tuning changes helped.** All of them lowered validation F1, so the original settings were kept.

![Model size against validation score](reports/figures/size_vs_score.png)

## What I did

Individual project. I audited 4,407 images for corrupt files, wrong extensions and duplicates, built a split that no image can cross, compared five architectures one change at a time, ran five tuning experiments, and analysed errors by class. I used an AI assistant to review the audit, diagnose an image-decoding failure and check my reasoning. I rejected its suggestion of transfer learning because the aim was to compare networks built from scratch.

For this repository the notebook was refactored into a tested pipeline, with AI assistance. The selected model was then retrained from scratch on a CPU ([`reports/rerun/`](reports/rerun)). The other architecture and tuning results come from the original GPU run ([`reports/original_run/`](reports/original_run)) and were not repeated.

## Skills shown

| Skill | Where to see it |
| --- | --- |
| Data auditing and pixel-level de-duplication | `audit_images` and `clean` in [`src/pipeline.py`](src/pipeline.py) |
| Preventing leakage between splits | `split` in [`src/pipeline.py`](src/pipeline.py), [tests](tests/test_pipeline.py) |
| Controlled architecture comparison | [`architecture_comparison.csv`](reports/original_run/architecture_comparison.csv) |
| Reporting negative results | [`tuning_comparison.csv`](reports/original_run/tuning_comparison.csv) |
| Class-level error analysis | [`test_per_class.csv`](reports/original_run/test_per_class.csv) |

## Data

4,407 photos in seven folders: cardboard, paper, metal, plastic, green glass, clothes and shoes. **The images are not included**, because they came without a source or licence. [`data/README.md`](data/README.md) explains the folder layout for your own images.

## Method

1. Decode every file by content and hash its pixels.
2. Remove 15 repeats, then split 56% training, 14% validation, 30% test, keeping class proportions.
3. Resize to 224×224 and scale to 0 to 1. Flip, rotate and zoom training images only.
4. Compare five architectures, then five training changes, on validation macro F1.
5. Score the chosen model on the test images once.

## Validation

- Tests confirm that repeats are caught across file formats, that one image with two labels stops the run, and that splits share nothing.
- Intervals come from resampling test images within each class.

## Limitations

- Near-identical photos of one object may still sit on both sides of the split. Only exact repeats are removed.
- Three architectures were still improving at the 50-epoch limit, so the ranking could change with longer training.
- Architectures were compared with one seed. Only the winner was repeated.
- Clothes and shoes look like product photos rather than waste, so real sorting-line images would be harder.
- A pretrained network would be the natural next step and would probably score higher.

## Run it

Supply your own images first (see [`data/README.md`](data/README.md)).

```bash
git clone https://github.com/Yusuf047/recyclables-image-classifier.git
cd recyclables-image-classifier
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python train.py --images path/to/images
```

Tested on Python 3.13. No API keys are needed. To run the checks:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python -m ruff check .
```

Training the selected model takes close to an hour on two CPU cores, and much less on a GPU. Results are saved to `reports/rerun/`, replacing the ones there.

## Files

| Path | Purpose |
| --- | --- |
| `src/pipeline.py` | Audit, cleaning, splitting, input pipeline, networks |
| `train.py` | Trains one architecture and scores it |
| `reports/original_run/` | All results from the original GPU run |
| `reports/rerun/` | Selected model, retrained with a new seed |
| `docs/methodology.md` | Architectures and tuning in detail |

## Licence

The code is released under the [MIT licence](LICENSE).

This is a postgraduate coursework project, not a production sorting system.
