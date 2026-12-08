# IMC2025: GV-Cluster SfM (FAST-NUCES Computer Vision project)

Laiba Bint-e-Zia (23K-0006) · Layyana Junaid (23K-0056) · Alisha Zaidi (23K-0025)

Kaggle [Image Matching Challenge 2025](https://www.kaggle.com/competitions/image-matching-challenge-2025): cluster mixed-scene
image sets, reject outliers and estimate camera poses. We reproduce the common top-10 pipeline
(DINOv2 retrieval, ALIKED+LightGlue, COLMAP) and propose **GV-Cluster SfM**: MAGSAC++ verification, scene clustering on a
strong-edge view graph, an ALIKED+SuperPoint ensemble and a second mapping pass over unregistered images.

**Result (4 IMC2025 train datasets, our re-implementation of the metric):** score 39.7 (baseline) to **50.2** (ours, +26 % relative);
clustering precision 62.3 to 78.4, mAA 33.8 to 39.3. Bonus: on NVS-NAR-IQA, aligning renders to the non-aligned reference with
the same matcher is evaluated against expert preferences (see `results/nvs_iqa_summary.csv`).

## Files

| Path | What |
|---|---|
| `kaggle/weight-input-cv.ipynb` | Notebook 01 (executed): downloads pycolmap/LightGlue wheels and ALIKED/SuperPoint/LightGlue/DINOv2 weights for offline use (Internet ON, run once) |
| `kaggle/imc25-pipeline.ipynb` | Notebook 02 (executed, with all outputs): baseline + proposed method, 7-config ablation, local metric, figures, extra figures, `submission.csv` |
| `kaggle/extra_figures_cell.py` | The "8b. Extra figures" cell on its own (view graph, inlier histograms, cameras vs GT, galleries...) |
| `kaggle/03_bonus_nvs_iqa.py` | Bonus: NVS-NAR-IQA experiment (runs locally on CPU) |
| `results/` | Raw numbers: ablation per dataset / summary, NVS-IQA per triplet / per scene / summary, bonus figures |
| `report/` + `report_overleaf.zip` | CVPR-template LaTeX report with all figures (upload the zip to Overleaf, compiler pdfLaTeX) |
| `tests/test_pipeline_cpu.py` | Synthetic CPU check of verification, clustering, COLMAP export and metric, run against notebook 02 |
| `Project_Walkthrough.docx` | Full start-to-end write-up of the project |

## Reproduce

1. Join the competition (accept rules) and verify your phone number on Kaggle (needed for GPU + internet).
2. **Notebook 01**: import `weight-input-cv.ipynb`, Internet **ON**, Save Version → Save & Run All (~5 min).
3. **Notebook 02**: import `imc25-pipeline.ipynb`. Add Input: the competition data and the output of notebook 01.
   Accelerator **GPU T4 x2**, Internet **OFF**. Save Version → Save & Run All. The ablation (~2 h) prints the score table and
   `BEST CONFIG`; figures go to `/kaggle/working` and `/kaggle/working/extra_figs`.
4. **Submit**: competition page → Submit Prediction → this notebook version. During the hidden-test re-run the ablation is
   skipped automatically (`RUN_ABLATION = not IS_RERUN`) and `SUBMIT_CFG = 'B4 + leftover second pass'` is used.
5. **Bonus**: request NVS-NAR-IQA from LIVE (Google Form on the dataset page), extract `nar_nvs_qa.tar.gz` and `scores.json` into
   `NAR_NVS_QA/`, then `python kaggle/03_bonus_nvs_iqa.py --root NAR_NVS_QA --limit 300` (needs torch, lightglue, scikit-image;
   ~9 s per triplet on an 8-core CPU; omit `--limit` for all 1,035 triplets).
6. **Self-check**: `python tests/test_pipeline_cpu.py` (needs pycolmap 3.13) prints `ALL OK`.
