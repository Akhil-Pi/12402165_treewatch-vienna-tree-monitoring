# Use of AI tools
 
**Tools:** Claude for writing the code.
 
## Who did what
 
| Area | Me | AI tools |
|---|---|---|
| Data | Collected all photos and videos; defined the capture routine (photos, then one video per tree) | None |
| Labels | Reviewed every visit; made every tree match in `manifests/tree_matches.csv` (the gold labels) | Built the review and matching pages I used |
| Design and algorithms | Chose the approach: the pipeline stages, per-tree evaluation with grouped cross-validation, the baselines, frozen backbones before fine-tuning, the metric and target. Chose to adopt Lightning + Hydra and fastai, to add the 3D-from-video baseline, and to build in several pushes | Proposed options, trade-offs and time estimates |
| Structure | Approved the repository layout and each push's plan before implementation | Proposed the layout and the plans |
| Code | Wrote the skeleton code and defined the overall architecture and the unit test scenarios | Claude Code implemented the code and the unit tests |
| Testing and validation | Ran the tests and CI; ran every stage on the real data and checked the outputs against my photos, the exploration notebooks and the register | Wrote the unit tests |
| Results | Chose the final configuration for the single test-set evaluation; interpreted the results and wrote the insights | Produced tables and figures |
| Prediction and demo (31 Dec 2026) | | |
| Fair practice scores (1 Jan 2027) | | Claude Code found that the old practice score was too high, proposed holding out whole places, and wrote the plan, the code (`places.py`, `fair_scores.py`, `fair_score_runs.py`, `fixed_epoch_heads.py`, the `fair-scores` command), the tests and the report |
