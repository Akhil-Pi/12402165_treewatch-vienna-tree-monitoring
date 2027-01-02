# TreeWatch Vienna

**Street-level tree monitoring with deep learning**

Akhil Pillai (12402165), Applied Deep Learning, TU Wien, WS2026

## Idea

Take an ordinary phone photo of a street or park tree in Vienna and have a model fill in its "passport": genus, trunk circumference and height class. Vienna publishes an open tree register (Baumkataster) with species and size for about 230,000 trees, so each photographed tree is matched to its register entry (`BAUM_ID`) and inherits that entry's attributes as labels. The dataset is new: phone photos and short videos from walks through Vienna, linked to the register. The headline task is genus classification per tree, compared against non-deep-learning baselines.

**Motivation:** the EU Nature Restoration Law (Reg. (EU) 2024/1991, Art. 8) requires no net loss of urban tree canopy by 2030 vs. 2024. Cities need a cheap way to monitor their trees.

## Status

The data pipeline runs from raw files to a labelled dataset with a fixed test split, grouped cross-validation folds and baselines, as CLI commands with tests and CI. A training layer (PyTorch Lightning + Hydra) trains heads on frozen backbone features, fine-tunes a backbone and runs hyperparameter sweeps, all on the same folds and metric. The chosen configuration is evaluated once on the held-out test split. Reports: [dataset](reports/dataset.md), [results](reports/results.md), [sweep](reports/sweep.md), [serving](reports/serving.md). A local web demo predicts the genus from uploaded photos. Next (Assignment 3): more trees, the marker-based size baseline and the final report.

## Architecture

Every box is one CLI command that reads files and writes one output file. Files written by hand (`visit_overrides.csv`, `tree_matches.csv`) are only read by code, never written.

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
    LS --> EM[embed<br/>frozen ResNet-50, DINOv2, PlantCLEF, BioCLIP 2] --> EC[(embedding cache)]
    EC --> FS[fair-scores<br/>whole places held out] --> FSR[(reports/fair_scores.md)]
    EC --> TR[training.train<br/>Lightning + Hydra] --> TM2[(runs/experiment/metrics.csv)]
    TM2 --> RR
    TM2 --> PR[plot-results] --> FG[(reports/figures)]
    LS --> TR
    TR --> SW[sweep-summary] --> SWR[(reports/sweep.md)]
    TM2 --> EX[explain<br/>Grad-CAM, SHAP] --> FG
    TM2 --> FTS[training.final_test<br/>test split, once] --> TT2[(runs/final_test/metrics.csv)]
    TT2 --> RR
    TM2 --> XP[training.export_model<br/>same refit, ONNX] --> OX[(runs/deploy/)]
    OX --> CE[check-export] --> SV[(reports/serving.md)]
    OX --> APP[predict, demo]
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
| `places.py` | Groups trees into places (linked by steps of at most 100 m) |
| `fair_scores.py`, `fair_score_runs.py` | Practice scores with whole places held out; logistic regression on frozen features; the fixed recipe list and the rule for changing the recipe |
| `baselines.py` | B0 majority, B1 register statistics, B2 colour + texture random forest |
| `reports.py` | The tables in `reports/` |
| `features.py` | Frozen backbones (ResNet-50, DINOv2-small and -base, PlantCLEF 2024, BioCLIP 2) at fixed versions, embedding cache per backbone |
| `training/` | Lightning data modules (embeddings, images with augmentation) and modules (genus heads, fine-tuning, size regression); `train.py` runs all 5 folds in one Hydra call; `final_test.py` evaluates the chosen configuration once on the test split; `export_model.py` saves that model as ONNX |
| `explain.py` | Worst mistakes, coverage curve, Grad-CAM (ported from pytorch-cnn-visualizations), SHAP for the B2 forest |
| `inference.py` | Predict a tree from its photos with the exported model (numpy and onnxruntime, no PyTorch) |
| `demo.py` | Local web page around `inference.py` (Gradio) |
| `plots.py` | Learning curves, confusion matrices and explanation figures for `reports/figures/` |
| `cli.py` | `treewatch <command>` |

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and, for `inventory-media`, [exiftool](https://exiftool.org/) on the PATH.

```powershell
uv sync                                 # Python 3.12 and locked dependencies
uv run pytest
```

Without uv: `pip install -r requirements.txt` (exported from `uv.lock`, CPU builds of PyTorch), then `pip install -e .`.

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
uv run python -m treewatch.training.train experiment=m5_mlp_adamw hparams_search=head_grid   # S1 sweep, 36 points
uv run treewatch embed --photos-only --backbone dinov2_base --backbone plantclef_base --backbone bioclip2 --backbone dinov2_base_448   # downloads about 2.4 GB once
uv run treewatch fair-scores            # -> reports/fair_scores.md (held-out places; needs the M2 and S1 runs)
uv run treewatch sweep-summary          # -> reports/sweep.md
uv run treewatch report-results         # -> reports/results.md (latest runs/*/metrics.csv per experiment)
uv run treewatch plot-results           # -> reports/figures/ (learning curves, confusion matrices)
uv run treewatch explain                # -> reports/figures/ (worst mistakes, coverage, Grad-CAM, SHAP)
```

Predict the genus of a tree from its photos:

```powershell
uv sync --group serving --group demo    # onnxruntime, gradio
uv run python -m treewatch.training.export_model experiment=s1_best   # -> runs/deploy/s1_best/ (once)
uv run treewatch predict photo1.jpg photo2.jpg   # top-3 genera for one tree
uv run treewatch demo                   # the same as a web page on http://127.0.0.1:7860
uv run treewatch check-export           # -> reports/serving.md (PyTorch vs ONNX vs int8)
```

Optional extras, each in its own dependency group so the core install stays small:

```powershell
uv sync --group reconstruction          # pycolmap, for the 3D probe
uv run treewatch rank-videos            # -> data/interim/video_motion.csv (parallax per video, no test trees)
uv run treewatch reconstruct-probe --video <media_id> --video <media_id> --video <media_id>   # -> reports/reconstruction_probe.md
uv run treewatch field-kit              # -> data/interim/field_kit/ (ArUco marker sheet, field log, checklist)
uv sync --group fastai                  # fastai, for the M6b comparison only
uv run python experiments/fastai_recipe.py   # -> runs/m6b_fastai/<time>/ (add --smoke for a quick dry run)
```

The test split is read only by the final evaluation, once, after cross-validation has chosen the configuration:

```powershell
uv run treewatch embed --include-test
uv run python -m treewatch.training.final_test experiment=<chosen>   # refuses to run a second time
```

Experiments are Hydra configs in `configs/experiment/` (`m0_overfit`, `m1_resnet_linear`, `m2_dinov2_linear`, `m4_frames`, `m5_mlp_adamw`, `m5_mlp_sgd`, `m6_finetune`, `m7_circumference`, `s1_best`); any key can be overridden on the command line, for example `model.optimizer.lr=0.003`, and unknown keys fail. On Windows with Smart App Control, run the tests as `uv run python -m pytest`; if the `treewatch` launcher is blocked, `python -m treewatch <command>` runs the same commands.

Each command has `--help`. Re-running a stage after adding photos regenerates everything downstream.

**Visits.** A visit is all files of one tree. A new visit starts after a gap over 120 s, with a photo after a video (capture routine: photos first, then one video), or after a photo-to-photo GPS jump over 60 m. Visits are flagged, never split, when their photos spread over 25 m, they have no video or no photo, more than 4 photos, or last over 5 minutes. Wrong splits are fixed in `manifests/visit_overrides.csv` (`media_id, action, note, join_media_id`; action is `new_visit`, `same_visit`, `exclude`, or `join`, which puts a file into the visit of `join_media_id` when two trees were photographed alternately). The manual review found that a closing photo after the video was common, which the rule splits off; 129 overrides from that review give 135 visits.

**Matching.** The match review page is an offline form with one card per visit: thumbnails (click to open the original), the genera within 50 m of the median photo position, the candidate register trees, and a map with street and satellite layers whose numbered markers match the table. For each visit, pick a tree or type another `BAUM_ID`, and set the confidence:

| Confidence | Meaning |
|---|---|
| `sure` | This is the tree |
| `genus_only` | The genus is certain but not which tree; only the genus is used as a label |
| `unsure` | A best guess; not used for training |
| `no_tree` | No register tree fits (for example, trees not in the city register) |

For a `no_tree` visit, the genus can be identified by hand (column `owner_genus`, spelled as in the register). Scores are computed only on register-matched trees; trees with a hand-identified genus only add training data.

Choices are saved in the browser. **Download tree_matches.csv** writes all visits. Save the download as `manifests/tree_matches.csv` and run `treewatch check-matches`.

**Dataset.** Each photo and each kept video frame of a matched tree is one sample. Register trees (`sure` and `genus_only` matches) take their genus from the register; trunk circumference and height class only from `sure` matches. Genus classes are the genera with at least 5 register trees; the rest is Other. A tree is evaluated from its photos (its frames only if it has no photo), so adding frames to training never changes the evaluation set.

**Splits.** About 20% of register trees are test trees, chosen by a hash of `BAUM_ID`, so adding trees never moves an existing one. The test split is used once, for the final model. The other register trees are split into 5 folds stratified by genus class; all images of a tree stay in one fold. Trees with a hand-identified genus are added to training in every fold and never validated.

**Metric.** Genus macro-F1 per tree (mean of the class probabilities over a tree's images). Two practice scores, both without the test split:

- **New place (main score):** trees linked by steps of at most 100 m form a place. Each of the 10 places is held out once, the model learns from the others, and all 52 trees are then scored together.
- **Split by tree:** 5 folds, repeated with 20 shuffles. Neighbours of a held-out tree can be in training.

All settings are chosen inside the training trees. The results of the single experiments below still use the first version of the split by tree: mean ± standard deviation over 5 folds, and the pooled value with a 95% bootstrap interval over trees. Also accuracy and top-3 accuracy; for size, MAE (circumference) and exact and within-one-class accuracy (height).

**Classes and target.** Six genus classes: Acer, Celtis, Fraxinus, Platanus, Populus and Other. Target: pooled genus macro-F1 per tree of at least **0.42**, the best baseline (B2 colour + texture forest with the hand-identified trees, 0.32) plus 0.10. See [baseline results](reports/results.md).

**Models.** Each experiment trains on all 5 folds in one call, with class-balanced cross-entropy; hand-identified trees are in every training fold, as in the best baseline. Each fold keeps the epoch with the best validation per-tree macro-F1 (early stopping and checkpointing). Results are reported per tree and per image.

| Rung | What changes | Config |
|---|---|---|
| M0 | Overfit 8 images: is the loop wired correctly? | `m0_overfit` |
| M1 | Frozen ResNet-50 embeddings + linear head, SGD with momentum | `m1_resnet_linear` |
| M2 | The same head on frozen DINOv2-small embeddings | `m2_dinov2_linear` |
| M3 | Per-tree vs per-image scoring of the same runs | (all runs) |
| M4 | M2 plus video frames as training images | `m4_frames` |
| M5 | MLP head with dropout and weight decay, AdamW vs SGD | `m5_mlp_adamw`, `m5_mlp_sgd` |
| S1 | Grid over learning rate, weight decay, dropout and frames (36 points, Hydra multirun) | `hparams_search=head_grid`, best point `s1_best` |
| M6 | Fine-tune DINOv2-small's last block: augmentation, `lr_find`, one-cycle schedule | `m6_finetune` |
| M6b | fastai's default recipe on the same backbone and folds: `vision_learner`, `lr_find`, `fine_tune` (unweighted cross-entropy, fastai's default) | `experiments/fastai_recipe.py` |
| M7 | Trunk circumference regression on DINOv2-small embeddings | `m7_circumference` |

**Metric, target and achieved** (genus macro-F1 per tree; details in [fair scores](reports/fair_scores.md), [results](reports/results.md) and [sweep](reports/sweep.md)):

| | New place | Split by tree |
|---|---|---|
| Target (best baseline 0.32 + 0.10) | | 0.42 |
| Nearest training tree by GPS, no photo | 0.215 [0.101, 0.260] | 0.404 ± 0.037 |
| Best baseline (B2 + hand-identified trees) | 0.261 [0.150, 0.312] | 0.331 ± 0.032 |
| Chosen model (S1) | 0.353 [0.230, 0.398] | 0.513 ± 0.043 |
| Linear head (M2) | 0.420 [0.240, 0.539] | 0.513 ± 0.043 |
| Logistic regression on DINOv2-small (P1) | 0.331 [0.190, 0.386] | 0.495 ± 0.033 |
| Logistic regression on DINOv2-base, 448 px (P7), new recipe | 0.546 [0.393, 0.596] | 0.604 ± 0.035 |
| **Chosen model (S1), test split (evaluated once)** | | **0.550 [0.244, 0.784]**, 16 trees; accuracy 0.625, top-3 0.812 |

**Why not 0.736?** The first practice score of S1 was 0.736. It was too high: each fold kept the epoch that scored best on the same trees that were then scored. With a fixed number of epochs, S1 reaches 0.513. That split also lets neighbouring trees into training, and trees of one genus often stand together: copying the genus of the nearest training tree, without looking at the photo, already scores 0.404. In a new place it scores 0.215.

**Larger and plant-trained models.** The same photos and the same logistic regression, with a different frozen model that turns each photo into numbers:

| Recipe | Model | Trained on | Licence | Size | Seconds per photo (laptop CPU) | New place | Split by tree |
|---|---|---|---|---|---|---|---|
| P1 | DINOv2-small, 224 px | general photos | Apache-2.0 | 87 MB | 0.5 | 0.331 | 0.495 |
| P4 | [DINOv2-base](https://huggingface.co/timm/vit_base_patch14_reg4_dinov2.lvd142m), 224 px | general photos | Apache-2.0 | 343 MB | 0.7 | 0.481 | 0.507 |
| P5 | [PlantCLEF 2024](https://huggingface.co/PlantNet/vit_base_patch14_reg4_dinov2_lvd142m.pc24_all), 224 px | 7,806 plant species | Apache-2.0 | 343 MB | 0.6 | 0.416 | 0.514 |
| P6 | [BioCLIP 2](https://huggingface.co/imageomics/bioclip-2), 224 px | animals, plants and fungi | MIT | 1,216 MB | 1.9 | 0.559 | 0.632 |
| P7 | DINOv2-base, 448 px | general photos | Apache-2.0 | 345 MB | 4.0 | 0.546 | 0.604 |

The list of models and the rule for changing the recipe were fixed before any of these scores: a later recipe replaces the current one only if it scores higher in a new place and wins in at least 80% of 2,000 redraws of the places. DINOv2-base replaced DINOv2-small (wins 100%), and its one planned repeat with sharper photos replaced it in turn (89%). BioCLIP 2 has the highest score but just missed the limit against DINOv2-base (79%). Against each other, P6 and P7 are too close to call. P7 was picked from several recipes on the same 52 trees, so its score is slightly flattering; the next step is one test on new trees. The demo still uses S1.

S1 was chosen by the highest mean fold macro-F1 of the first practice score, before the test split was read. The final model is refit on all development trees for the median best epoch of its folds (28 epochs) and evaluated once; `runs/final_test/` holds the run. The test split contains no Celtis tree; two Other trees predicted as Celtis count as a Celtis F1 of 0.

| Learning curves (S1) | Test confusion matrix |
|---|---|
| ![Learning curves S1](reports/figures/s1_best_learning_curves.png) | ![Test confusion matrix](reports/figures/test_confusion_matrix.png) |

Diagnostics and explanations (cross-validation predictions of S1): [worst mistakes](reports/figures/worst_mistakes.png), [coverage curve](reports/figures/coverage_curve.png), [Grad-CAM](reports/figures/grad_cam.png), [SHAP for B2](reports/figures/shap_b2.png). All learning curves are in [reports/figures](reports/figures).

**3D feasibility probe.** Structure from motion (COLMAP via pycolmap) on three existing videos, chosen from a ranking of sideways camera motion (parallax from optical flow; test-tree videos excluded). The existing videos have no scale marker, so the reconstructions have no metric scale. The rule for going ahead with a marker-based geometric baseline (G1) was fixed before running: at least 2 of 3 clips register at least 60% of their frames and show a visible trunk. Numbers in [reconstruction probe](reports/reconstruction_probe.md). COLMAP's incremental mapping is not deterministic: in a first run the Pyrus clip registered 2 of 34 frames, in the run reported here all 34.

| Acer (identified by hand) | Celtis australis (register) |
|---|---|
| ![Reconstruction Acer](reports/figures/reconstruction_20261105_112855.png) | ![Reconstruction Celtis](reports/figures/reconstruction_20261108_112656.png) |

**Prediction and demo.** The exported model is the one evaluated on the test split: the export repeats the same training and stops if the training loss differs. `predict` and `demo` average the class probabilities over all photos of a tree, as in the evaluation. The demo shows each photo's own guess next to the combined answer. It runs only on the local computer and deletes uploaded photos within about two hours. Size, speed and agreement with PyTorch are in [serving](reports/serving.md). The model weights are not in Git.

![How the demo turns tree photos into a genus](reports/figures/demo_flow.svg)

Each photo is cropped to its middle square and gets its own probabilities for the six classes. Their mean gives the tree's top 3 genera. Without photos, or with an unreadable file, the page shows an error message and makes no prediction.

**Insights.**

- Self-supervised DINOv2 features work much better than ImageNet ResNet-50 features: 0.615 vs 0.381 macro-F1 over folds (M2 vs M1).
- Picking the best epoch on about 10 validation trees per fold is optimistic. Averaged over epochs 5 and later, validation macro-F1 is 0.53 (M2), 0.50 (S1) and 0.48 (M6), and the test result (0.550) is below the cross-validated 0.736.
- Fine-tuning the last backbone block (M6) did not beat frozen features with this little data.
- Video frames gave mixed results (M4 vs M2: pooled score up, fold mean down); the best sweep point (S1) uses them.
- Trunk circumference from a photo without a scale reference is hard: M7 reaches an MAE of 62 cm vs 73 cm for the per-genus register median (B1), on 14 trees.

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
| Split by tree and by area (one district held out) | Main practice score holds out whole places (trees within 100 m); split by tree next to it; test split by tree | Two walks are too few for a district hold-out, but enough for 10 separate places |
| Fine-tuned backbone with multi-task heads (genus, species, circumference, height, crown, age) | Frozen features first, then fine-tuning; genus is the headline, circumference and height secondary; species, crown and age later | About 100 trees are too few to fine-tune many heads at once (overfitting); one change at a time (L05) |
| Top-1 and top-5 accuracy | Macro-F1 (primary), accuracy, top-3 | Unbalanced genera; with about 8 classes, top-5 says little |
| Baselines: register-only, classical RF, Pl@ntNet | Register-only (B1), classical RF (B2), majority (B0); Pl@ntNet or BioCLIP in A3 | Time; B0 added as the floor |
| Multi-photo fusion as a stretch goal (averaging first) | Per-tree probability averaging is part of the core evaluation | Cheapest gain, matches how the demo is used; attention-based fusion stays a stretch goal |
| Vitality via U-Net segmentation | Future work | Photos are from November, mostly leaf-off; no summer images |
| Grad-CAM for interpretability | Saliency in A2 if time, Grad-CAM and LIME in A3 | Kept, moved later (L10) |
| Blur faces and plates before storing or publishing | Raw photos stay local and are never committed; blurring and GPS stripping happen before any publication | Blurring at capture time adds no protection for files that never leave the laptop; the repo stays private until then |
| Not in the proposal | A short video per tree | Lecturer's A1 feedback; used for extra training frames now, a possible 3D baseline in A3 |

## Work-breakdown structure: estimate and actual time

| Task | Estimated hours (A1) | Actual hours (A2) |
|---|---|---|
| Literature research and planning | 8 | 6 |
| Dataset collection (register, photo walks, Mapillary) | 25 | 16 |
| Data pipeline (GPS matching, cleaning, anonymisation, splits) | 15 | 5 |
| Network(s) and baselines | 15 | 8 |
| Training, fine-tuning, experiments | 25 | 29 |
| Web application | 15 | (A3) |
| Final report | 10 | (A3) |
| Presentation | 6 | (A3) |
| **Core total** | **119** | |
| Stretch: vitality labelling and segmentation | 10 | |
| **Total incl. stretch** | **129** | |

## AI use

Claude and Claude Code were used to help with the implementation of the assignment. `docs/AI_USAGE.md` records, per stage, what the tools generated and what I decided, changed and verified.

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
