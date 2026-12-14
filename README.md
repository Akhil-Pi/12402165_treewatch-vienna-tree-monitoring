# TreeWatch Vienna

**Street-level tree monitoring with deep learning**

Akhil Pillai (12402165), Applied Deep Learning, TU Wien, WS2026. Project type: *bring your own data*.

## Idea

Take an ordinary phone photo of a street or park tree in Vienna and have a model fill in its "passport": genus, trunk circumference and height class. Vienna publishes an open tree register (Baumkataster) with species and size for about 230,000 trees, so each photographed tree is matched to its register entry (`BAUM_ID`) and inherits that entry's attributes as labels. The dataset is new: phone photos and short videos from walks through Vienna, linked to the register. The headline task is genus classification per tree, compared against non-deep-learning baselines.

**Motivation:** the EU Nature Restoration Law (Reg. (EU) 2024/1991, Art. 8) requires no net loss of urban tree canopy by 2030 vs. 2024. Cities need a cheap way to monitor their trees.

## Status

The data pipeline runs from raw files to a labelled dataset with a fixed test split, grouped cross-validation folds and baselines, as CLI commands with tests and CI. A training layer (PyTorch Lightning + Hydra) trains classifier heads on frozen backbone features with the same folds and metric. Reports: [dataset](reports/dataset.md), [results](reports/results.md) (baselines and models). Fine-tuning and the final test evaluation are next.

## Architecture

Every box is one CLI command that reads files and writes one output file. Files written by hand (`visit_overrides.csv`, `tree_matches.csv`) are only read by code, never written. Solid boxes exist; dashed boxes come later.

```mermaid
flowchart LR
    subgraph raw [data/ - never committed]
        R[register CSV]
        M[photos and videos]
    end
    R --> CR[clean-register] --> RC[(register_clean.parquet)]
    M --> IM[inventory-media<br/>exiftool] --> MC[(media.csv)]
    MC --> GV[group-visits] --> VC[(visits.csv)]
    VO[visit_overrides.csv<br/>by hand] --> GV
    VC --> RV[review-visits] --> VR[(visit_review.html)]
    VC --> MP[match-candidates] --> MR[(match_review.html)]
    RC --> MP
    VC --> TT[tree-matches-template]
    MR --> TM[(tree_matches.csv<br/>by hand)]
    MC --> EF[extract-frames] --> FR[(frames.csv)]
    TM --> BD[build-dataset] --> LS[(labelled_samples.csv)]
    FR --> BD
    RC --> BD
    LS --> BL[baselines] --> MT[(runs/baselines/metrics.csv)]
    MT --> RR[report-results] --> RES[(reports/results.md)]
    LS --> RD[report-dataset] --> DS[(reports/dataset.md)]
    LS --> EM[embed<br/>frozen ResNet-50, DINOv2] --> EC[(embedding cache)]
    EC --> TR[training.train<br/>Lightning + Hydra] --> TM2[(runs/experiment/metrics.csv)]
    LS --> TR
    TM2 --> RR
    TM2 --> PR[plot-results] --> FG[(reports/figures)]
    TR -.-> FT[fine-tuning, test evaluation]

    classDef later stroke-dasharray: 5 5
    class FT later
```

| Module | Role |
|---|---|
| `geo.py` | Flat-Earth distance for Vienna, bounding box |
| `register.py` | Load the register, six cleaning rules, genus |
| `media.py` | Parse exiftool output; photo and video time to UTC; lens |
| `visits.py` | Group files into visits (`VisitGroupingRules`), overrides, review flags |
| `matching.py` | Visit position, candidate register trees within 50 m, `tree_matches.csv` template |
| `review_pages.py` | Thumbnail cache, visit and match review pages (folium maps) |
| `frames.py` | Sharpest video frames (Laplacian variance, 8 per video) as extra training images |
| `dataset.py` | Labelled samples: labels from the register via `BAUM_ID`, genus classes |
| `splits.py` | Sticky test split (hash of `BAUM_ID`), 5 grouped, stratified folds |
| `evaluation.py` | Per-tree aggregation, macro-F1, top-3, MAE, within-one, bootstrap intervals |
| `baselines.py` | B0 majority, B1 register statistics, B2 colour + texture random forest |
| `reports.py` | `reports/dataset.md` and `reports/results.md` |
| `features.py` | Frozen timm backbones (ResNet-50, DINOv2-small), embedding cache per backbone |
| `training/` | Lightning data module and classifier module; `train.py` runs all 5 folds in one Hydra call |
| `plots.py` | Learning curves and confusion matrix for `reports/figures/` |
| `cli.py` | `treewatch <command>` |

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and, for `inventory-media`, [exiftool](https://exiftool.org/) on the PATH.

```powershell
uv sync                                 # Python 3.12 and locked dependencies
uv run pytest                           # tests use synthetic data only
```

The data stays local. Put the register export at `data/register/BAUMKATOGD.csv` and the media at `data/raw/photos/<YYYY-MM-DD>/` and `data/raw/videos/<YYYY-MM-DD>/` (see [data/README.md](data/README.md)). Then, from the repository root:

```powershell
uv run treewatch clean-register         # -> data/interim/register_clean.parquet
uv run treewatch inventory-media        # -> manifests/media.csv (add --exif-csv manifests/exif_raw.csv to skip exiftool)
uv run treewatch group-visits           # -> manifests/visits.csv, reads manifests/visit_overrides.csv
uv run treewatch review-visits          # -> data/interim/visit_review.html
uv run treewatch match-candidates       # -> data/interim/match_review.html (form, pre-filled from tree_matches.csv)
uv run treewatch tree-matches-template  # -> data/interim/tree_matches_template.csv
uv run treewatch check-matches          # validates manifests/tree_matches.csv, writes nothing
uv run treewatch extract-frames         # -> manifests/frames.csv, images in data/interim/frames
uv run treewatch build-dataset          # -> manifests/labelled_samples.csv (splits and folds)
uv run treewatch baselines              # -> runs/baselines/metrics.csv (never reads the test split)
uv run treewatch report-dataset         # -> reports/dataset.md
uv run treewatch embed                  # -> data/interim/features/<backbone>/embeddings.parquet (no test images)
uv run python -m treewatch.training.train experiment=m2_dinov2_linear   # -> runs/m2_dinov2_linear/<time>/
uv run treewatch report-results         # -> reports/results.md (latest runs/*/metrics.csv per experiment)
uv run treewatch plot-results           # -> reports/figures/ (learning curves, confusion matrix)
```

Experiments are Hydra configs in `configs/experiment/` (`m0_overfit`, `m1_resnet_linear`, `m2_dinov2_linear`, `m4_frames`); any key can be overridden on the command line, for example `model.optimizer.lr=0.003`, and unknown keys fail. On Windows with Smart App Control, run the tests as `uv run python -m pytest`.

Each command has `--help`. Re-running a stage after adding photos regenerates everything downstream.

**Visits.** A visit is all files of one tree. A new visit starts after a gap over 120 s, with a photo after a video (capture routine: photos first, then one video), or after a photo-to-photo GPS jump over 60 m. Visits are flagged, never split, when their photos spread over 25 m, they have no video or no photo, more than 4 photos, or last over 5 minutes. Wrong splits are fixed in `manifests/visit_overrides.csv` (`media_id, action, note, join_media_id`; action is `new_visit`, `same_visit`, `exclude`, or `join`, which puts a file into the visit of `join_media_id` when two trees were photographed alternately). The manual review found that a closing photo after the video was common, which the rule splits off; 129 overrides from that review give 135 visits.

**Matching.** The match review page is an offline form with one card per visit: thumbnails (click to open the original), the genera within 50 m of the median photo position, the candidate register trees, and a map with street and satellite layers whose numbered markers match the table. For each visit, pick a tree or type another `BAUM_ID`, and set the confidence:

| Confidence | Meaning |
|---|---|
| `sure` | This is the tree |
| `genus_only` | The genus is certain but not which tree; only the genus is used as a label |
| `unsure` | A best guess; not used for training |
| `no_tree` | No register tree fits (for example, trees not in the city register) |

For a `no_tree` visit, **owner genus** records the genus identified by hand, spelled as in the register. Scores are computed only on register-matched trees; trees with an owner genus may only add training data.

Choices are saved in the browser. **Download tree_matches.csv** writes all visits. Save the download as `manifests/tree_matches.csv` and run `treewatch check-matches`.

**Dataset.** Each photo and each kept video frame of a matched tree is one sample. Register trees (`sure` and `genus_only` matches) take their genus from the register; trunk circumference and height class only from `sure` matches. Genus classes are the genera with at least 5 register trees; the rest is Other. A tree is evaluated from its photos (its frames only if it has no photo), so adding frames to training never changes the evaluation set.

**Splits.** About 20% of register trees are test trees, chosen by a hash of `BAUM_ID`, so adding trees never moves an existing one. The test split is used once, for the final model. The other register trees are split into 5 folds stratified by genus class; all images of a tree stay in one fold. Trees with only an owner genus are added to training in every fold and never validated.

**Metric.** Genus macro-F1 per tree (mean of the class probabilities over a tree's images), mean ± standard deviation over the 5 folds, plus the pooled value over all validation trees with a 95% bootstrap interval over trees. Also accuracy and top-3 accuracy; for size, MAE (circumference) and exact and within-one-class accuracy (height).

**Classes and target.** Six genus classes: Acer, Celtis, Fraxinus, Platanus, Populus and Other. Target: pooled genus macro-F1 per tree of at least **0.42**, the best baseline (B2 colour + texture forest with the owner-genus trees, 0.32) plus 0.10. See [baseline results](reports/results.md).

**Models.** Each experiment trains a classifier head on frozen image embeddings, on all 5 folds in one call, with class-balanced cross-entropy. Owner-genus trees are in every training fold, as in the best baseline. Each fold keeps the epoch with the best validation per-tree macro-F1 (early stopping and checkpointing). Results are reported per tree and per image. Experiments: M0 overfits 8 images as a sanity check; M1 ResNet-50 + linear head; M2 DINOv2-small + linear head; M3 compares per-tree and per-image scores of the same runs; M4 adds the video frames to M2's training data (evaluation stays on photos).

| | |
|---|---|
| ![Learning curves M2](reports/figures/m2_dinov2_linear_learning_curves.png) | ![Confusion matrix](reports/figures/confusion_matrix.png) |

All learning curves are in [reports/figures](reports/figures); numbers in [results](reports/results.md).

## Data

- **Register:** Baumkataster Wien (Stadt Wien, data.wien.gv.at, CC BY 4.0), 233,398 rows. Cleaning drops placeholder rows ("Jungbaum wird gepflanzt") and trees outside Vienna, treats `0` as missing in planting year, circumference, height and crown, drops crown classes whose code and text disagree, and takes the genus as the first word of the species name. Result: 229,606 trees in 109 genera.
- **Own media:** 245 photos and 103 videos from 2 walks (5 and 8 Nov 2026), Samsung Galaxy F54.
- **Not in Git:** photos, videos, register CSV, thumbnails and other derived images. `manifests/` holds small CSV tables with GPS positions, so the repository stays private until the dataset is anonymised.

## Changes since the proposal

| Proposal said | Now | Why |
|---|---|---|
| 1,500 to 3,000 photos of 800 to 1,500 trees, 20 genera | 135 visits (245 photos + 103 videos): 68 register trees, plus 53 trees outside the register with a genus identified by hand; classes = genera with at least 5 register trees | Lecturer's A1 feedback: start with about 100 trees |
| Labels automatic from GPS + compass, ambiguous photos discarded | Visits matched by hand from a GPS shortlist; register labels from `sure` matches (all labels) and `genus_only` matches (genus only); evaluation on register trees only | The phone stores no compass heading; the nearest register tree was wrong for the first test photo (10th nearest), and photo GPS jumps 25 to 60 m in parks. The proposal's risk section already planned hand checks; they became the main method |
| Mapillary summer images | Not used in A2 | Only needed for the vitality stretch goal |
| Split by tree and by area (one district held out) | Split by tree; grouped cross-validation | Two walks are too few for a district hold-out; planned again once more walks exist |
| Fine-tuned backbone with multi-task heads (genus, species, circumference, height, crown, age) | Frozen features first, then fine-tuning; genus is the headline, circumference and height secondary; species, crown and age later | About 100 trees are too few to fine-tune many heads at once (overfitting); one change at a time (L05) |
| Top-1 and top-5 accuracy | Macro-F1 (primary), accuracy, top-3 | Unbalanced genera; with about 8 classes, top-5 says little |
| Baselines: register-only, classical RF, Pl@ntNet | Register-only (B1), classical RF (B2), majority (B0); Pl@ntNet or BioCLIP in A3 | Time; B0 added as the floor |
| Multi-photo fusion as a stretch goal (averaging first) | Per-tree probability averaging is part of the core evaluation | Cheapest gain, matches how the demo is used; attention-based fusion stays a stretch goal |
| Vitality via U-Net segmentation | Future work | Photos are from November, mostly leaf-off; no summer images |
| Grad-CAM for interpretability | Saliency in A2 if time, Grad-CAM and LIME in A3 | Kept, moved later (L10) |
| Blur faces and plates before storing or publishing | Raw photos stay local and are never committed; blurring and GPS stripping happen before any publication | Blurring at capture time adds no protection for files that never leave the laptop; the repo stays private until then |
| Not in the proposal | A short video per tree | Lecturer's A1 feedback; used for extra training frames now, a possible 3D baseline in A3 |

## Work-breakdown structure (estimate from the proposal)

| Task | Hours |
|---|---|
| Literature research and planning | 8 |
| Dataset collection (register, photo walks, Mapillary) | 25 |
| Data pipeline (GPS matching, cleaning, anonymisation, splits) | 15 |
| Network(s) and baselines | 15 |
| Training, fine-tuning, experiments | 25 |
| Web application | 15 |
| Final report | 10 |
| Presentation | 6 |
| **Core total** | **119** |
| Stretch: vitality labelling and segmentation | 10 |
| **Total incl. stretch** | **129** |

Actual hours per task follow with Assignment 2.

## AI use

Claude and Claude Code were used; AI-assisted commits carry a `Co-Authored-By` trailer. A detailed record of what was generated and what is my own work will be added with the final documentation.

## Deadlines

- Assignment 1 (Initiate): 27.10.2026
- Assignment 2 (Hacking): 15.12.2026
- Assignment 3 (Deliver): 12.01.2027

## References

1. Regulation (EU) 2024/1991 on nature restoration, OJEU, 2024.
2. Branson et al., "From Google Maps to a fine-grained catalog of street trees," *ISPRS J. Photogramm. Remote Sens.*, 135, 2018.
3. Beery et al., "The Auto Arborist dataset," *CVPR*, 2022.
4. Fatima et al., "Integrated deep learning framework for automating tree health assessment using ground-based images," *Urban Forestry & Urban Greening*, 118, 2026, doi:10.1016/j.ufug.2026.129345.

*The Assignment 1 report (PDF) is in this repository.*
