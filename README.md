# Automated Neonatal Vermis Height Measurement on Midsagittal Cranial Ultrasound

Code for

> V. Langer, Z. Reinke, E. Gastreich-de Llanes, A.-L. Behr, S. Tüchert-Knoll, G. Hanslik, F. Laub,
> F. B. Fahlbusch, T. Wendler. *Automated Neonatal Vermis Height Measurement on Midsagittal Cranial
> Ultrasound.* Bildverarbeitung für die Medizin (BVM) 2027.

Vermis height (VH) is measured fully automatically in two steps:

1. a 2D **nnU-Net** segments the cerebellar vermis on the midsagittal cranial ultrasound image;
2. the parameter-free **centroid chord** rule measures VH on that mask: the length of the line
   through the mask centroid along its first principal axis that lies inside the mask, with the
   axis restricted to ±20° from the image vertical.

A landmark-based **statistical shape model** (SSM; 100 landmarks, VH = distance between landmarks
15 and 60) is included as the comparator, together with all statistics and figures of the paper.

## Measure vermis height on your own masks

The measurement rule has no trained parameters and works on any vermis segmentation (NIfTI with a
correct affine, or a DICOM segmentation with pixel spacing):

```bash
pip install -e .
python scripts/04_measure_centroid_chord.py --input path/to/masks/ --label 1 --output-csv vh.csv
```

`height_mm` in `vh.csv` is VH. From Python:

```python
from vermis_height.chord import largest_component_filled, measure_vermis
from vermis_height.io import load_label_2d

label, A, t = load_label_2d("001.nii.gz")          # A, t: pixel (row, col) -> world (mm)
mask, _, _ = largest_component_filled(label == 1)  # largest component, holes filled
vh_mm = measure_vermis(mask, A, t)["height_mm"]    # centroid chord, axis within ±20°
```

The trained nnU-Net weights and the shape model are not part of this repository (they were trained on
patient data; see *Data* below).

## Installation

```bash
git clone https://github.com/Clinical-Computational-Medical-Imaging/vermis_height.git
cd vermis_height
conda env create -f environment.yml      # exact versions used for the paper (Python 3.11)
conda activate vermis-height
# or: pip install -e ".[nnunet,test]"
pytest                                   # synthetic checks of the measurement rule and statistics
```

nnU-Net and PyTorch are only needed for steps 2 and 3 (training and inference).

## Data

The ultrasound images, manual outlines, observer measurements and trained models contain patient data
and are **not** included. To run the pipeline you need:

| Input | Format |
|---|---|
| Plane-review CSV | columns `image_path` (one DICOM instance) and `user_label` (midsagittal = `mid_saggital`) |
| Ultrasound DICOMs | `<DICOM_ROOT>/<patient>/…`; `SeriesDescription` = `<patient>_<id>`; original `PatientID` contains the gestational age at birth as `SSW<weeks>+<days>` |
| Manual vermis outlines | `<LABELS_ROOT>/<patient>/<SeriesDescription>.nii[.gz]`, vermis = label 2 |
| Observer measurements | one ImFusion Suite workspace (`.iws`) per observer, one straight line per study image |

## Pipeline

```bash
cp configs/paths.example.sh configs/paths.sh   # set the paths
./run_pipeline.sh                              # all steps, or e.g. ./run_pipeline.sh 4 5 9
```

| Step | Script | Paper | What it does |
|---|---|---|---|
| 0 | `00_sample_study_images.py` | 2.1 | Draws the 100 study images (2-week GA-at-birth bins, round-robin, seed 42) and writes de-identified copies `001.dcm …` plus the manual outline as `001_seg.dcm`. The observers measure these files in ImFusion. |
| 1 | `01_prepare_nnunet_dataset.py` | 2.3 | nnU-Net raw dataset: all midsagittal images with a manual vermis outline (739 images, 98 infants), each image written onto the grid of its label; random 80/20 split **at image level** (seed 42). |
| 2 | `02_train_nnunet.sh` | 2.3 | `nnUNetv2_plan_and_preprocess` + `nnUNetv2_train <id> 2d all` (default 2D configuration). |
| 3 | `03_segment_nnunet.py` | 2.3 | Inference on the study images (`checkpoint_best.pth`, fold `all`). |
| 4 | `04_measure_centroid_chord.py` | 2.4, 3.3 | Centroid chord (and variants) on the nnU-Net masks, on the manual outlines, and for axis windows of 10–90°. |
| 5 | `05_collect_measurements.py` | 2.2 | Reads the observers' lines, joins all measurements, infant ID, GA at birth, postmenstrual age, nnU-Net split, Dice and HD95 into `per_image.csv`; keeps the images measured by every observer (96). |
| 6 | `06_build_shape_model.py` | 2.5 | SSM: crop + resize to 224 × 224, CPD correspondence (100 landmarks, 400 border points, α = 4, β = 2, residual ≤ 1 px), GPA + PCA. |
| 7 | `07_fit_shape_model.py` | 2.5 | Fits the SSM to the nnU-Net masks (rigid CPD from 12 start rotations, deformable CPD, ASM fit with ±3 SD), VH = landmarks 15–60. |
| 8 | `08_ssm_landmark_bias.py` | 3.3 | Landmark pair vs centroid chord on the manual correspondence landmarks (origin of the SSM bias). |
| 9 | `09_statistics.py` | 2.6, 3 | All numbers: Tab. 1, inter-observer benchmark (mean pairwise, leave-one-out, pairwise), variants, axis window, age, area. Writes `tables/*.csv` and `summary.md`. |
| 10 | `10_figures.py` | Fig. 1, 2 | Paper figures and supplementary figures (PNG + PDF). |

### Statistics in brief

Differences are in percent of the mean of the two compared values. Bias = mean difference; 95 % limits
of agreement for repeated images per infant (Bland & Altman 2007); ICC(2,1). Confidence intervals and
two-sided p-values come from a cluster bootstrap over infants (2000 resamples, seed 0). The infant is
the full original patient ID (`NB-Pat.xxx-SSWyy+z-LTn`).

## Package layout

```
src/vermis_height/
    chord.py           centroid-chord rule and variants
    io.py              DICOM / NIfTI reading, spacing, affine conventions
    imfusion.py        observer lines from ImFusion workspaces
    metrics.py         Dice, HD95
    stats.py           repeated-measures LoA, ICC, cluster bootstrap
    plotting.py        figure helpers
    ssm/               preprocess, correspondence (CPD), pca, fit
scripts/               numbered pipeline steps (see above)
tests/                 synthetic checks
```

## Reproducibility notes

* **Determinism.** The centroid chord is deterministic. Re-running step 4 on the nnU-Net masks of the
  paper reproduces all centroid-chord values exactly (verified on the 99 study masks).
* **Known deviation (`--legacy-reach`).** The version used for the paper walked each measurement line
  only up to the largest single coordinate of the mask (+1 mm) from the centroid. For axes far from the
  vertical this could cut a line short. Within the ±20° window of the paper the centroid chord is not
  affected (identical results on all study images). It is fixed in this repository; it changes the
  "longest line parallel to the axis" variant for one study image (+0.17 mm) and, in the axis-window
  analysis, the centroid chord of 2 images at ±30°/±33° and 4 images at ±45°/free axis (by at most
  0.35 mm). `LEGACY=1 ./run_pipeline.sh` (or `--legacy-reach` in step 4) reproduces the paper version
  bit for bit.
* **Study image selection** (step 0) is deterministic given the review CSV and the outline folder;
  it changes if either of them changes (new images or outlines alter the candidate pools of the GA
  bins).
* **Shape model.** The SSM of the paper was built from the manual outlines available in September 2026
  (688 of 694 shapes kept). Rebuilding it from a different set of outlines changes the landmark
  numbering and the fitted values slightly.
* **Image-level split.** As stated in the paper, the nnU-Net split is at image level, so every infant of
  the analysis set contributed training images. Step 4 on the manual outlines isolates the measurement
  rule from this overlap.

## Citation

```bibtex
@inproceedings{langer2027vermis,
  title     = {Automated Neonatal Vermis Height Measurement on Midsagittal Cranial Ultrasound},
  author    = {Langer, Valentin and Reinke, Zoe and Gastreich-de Llanes, Elina and Behr, Anna-Lena and
               T{\"u}chert-Knoll, Stefanie and Hanslik, Gregor and Laub, Florentine and
               Fahlbusch, Fabian B. and Wendler, Thomas},
  booktitle = {Bildverarbeitung f{\"u}r die Medizin 2027},
  year      = {2027}
}
```

## License

MIT, see [LICENSE](LICENSE).
