# When 99% Is Not Attainable — code and results

Code, result files and table/figure generators for the paper

> **When 99% Is Not Attainable: Leakage, Duplicates and Label Ambiguity in IoTID20-Based Intrusion Detection**
> Monalisa Kisan and Amiya Kumar Sahu, P.G. Department of Computer Science and Applications, Sambalpur University.

The repository contains:

* a reimplementation of the CNN-GRU + FW-SMOTE intrusion detection pipeline of Qaddos et al., *Scientific Reports* 14:21789 (2024);
* three evaluation protocols that differ only in what can leak from training into test data;
* the **label-ambiguity ceiling**: the highest accuracy any classifier can reach on IoTID20 for a given feature set;
* all result files (`results/*.json`) and the scripts that turn them into the paper's tables and figures.

## Main findings

| Task | Reported by Qaddos et al. | RF, original protocol (5 seeds) | Accuracy ceiling, 76 flow features | Ceiling + ports & protocol |
|---|---|---|---|---|
| Normal vs. attack | 99.60 | 98.18 ± 0.03 | 99.26 | ≈100 |
| Attack type (5 classes) | 98.15 | 88.76 ± 0.04 | 89.48 | 99.95 |
| Attack subtype (9 classes) | 86.76 | 64.91 ± 0.09 | 69.11 | 80.83 |

Two evaluation choices inflate macro-F1 (Random Forest, mean of 5 seeds):

* **Oversampling before the split (A − B):** +6.6 / +8.8 / +9.9 points for binary / type / subtype.
* **Duplicate feature vectors shared by training and test data (B − D):** +3.4 / +11.0 / +4.7 points.

See `summary/A_vs_B.md` for the full table.

## Evaluation protocols

| Protocol | What happens | What it measures |
|---|---|---|
| **A** (original) | FW-SMOTE on all rows, then an 80/10/10 split | Reproduces the published setup; the test set is partly synthetic |
| **B** (split first) | Split real rows, then FW-SMOTE on the training fold only | Removes oversampling leakage |
| **D** (grouped) | As B, but all rows with an identical feature vector go to the same fold | Also removes duplicate leakage |

Protocol **C** (de-duplication that also drops label-conflicting vectors) is included for completeness but is not used in the paper. Removing ambiguous rows makes it easier than B.

## Getting the data

IoTID20 is **not redistributed here**. Download `IoT Network Intrusion Dataset.csv` from the
[IEEE DataPort page](https://ieee-dataport.org/open-access/iot-network-intrusion-dataset) or the
[HCRL dataset page](https://ocslab.hksecurity.net/Datasets/iot-network-intrusion-dataset), and put it in `data/`.

## Setup

Tested with Python 3.11.16, TensorFlow 2.21.0, Keras 3.15.1, scikit-learn 1.9.1 and imbalanced-learn 0.14.2, on Windows 11 with an Intel Core i7-11700 (CPU only).

```
conda create -n iotid20 python=3.11 -y
conda activate iotid20
pip install -r requirements.txt
```

## Reproducing the paper

```
python check_dataset.py               # 625,783 -> 625,415 rows, 51/51 features (~1 min)
python label_conflicts.py             # ambiguity and ceiling for the paper's 51 features
python ceiling_by_featureset.py       # ceilings for 51 / 76 flow features, + ports, + IPs
python run_all.py --stages rf,dedup_rf,grouped_rf,seeds_rf      # Random Forest, all protocols, 5 seeds
python run_all.py --stages cnngru_binary,cnngru_multi           # CNN-GRU on a 20% sample (hours on CPU)
python summarize.py                   # summary/*.csv and A_vs_B.md
cd paper && python gen_tables.py && python make_figures.py      # LaTeX tables and figures
```

* `run_all.py` is resumable: experiments that already have a file in `results/` are skipped.
* Use `--dl_frac 1.0` for full-scale CNN-GRU runs. A GPU is recommended.
* `paper/numbers.json` is the aggregate of `results/` that the table and figure scripts read.

## Files

| File | Purpose |
|---|---|
| `config.py` | Feature list (paper Fig. 6), hyperparameters, and every assumption we had to make |
| `data.py` | Loading, cleaning (paper Fig. 2) and splitting |
| `fwsmote.py` | FW-SMOTE (Maldonado et al., 2022) |
| `models.py` | CNN-GRU (parallel and serial wiring) and a lightweight Conv1D CNN |
| `run_experiment.py` | One experiment; writes `results/<task>_P<protocol>_<model>_..._s<seed>.json` |
| `run_all.py` | The experiment plan, in stages |
| `summarize.py` | Collects results into `summary/` |
| `check_dataset.py` | Checks the CSV against the paper's counts |
| `label_conflicts.py` | Label-ambiguity statistics and ceilings (51 features) |
| `ceiling_by_featureset.py` | Ceilings for different feature sets |
| `paper/` | Generators for the paper's tables and figures |

## Assumptions

The original paper does not specify several details: the FW-SMOTE parameters, the PSO settings, the exact CNN layout and how the CNN and GRU branches are wired. Our choices are listed in `config.py` and in Sect. 4.1 of the paper.

## Citation

See `CITATION.cff`. Please also cite the IoTID20 dataset (Ullah & Mahmoud, 2020) and Qaddos et al. (2024).

## License

MIT. See `LICENSE`.
