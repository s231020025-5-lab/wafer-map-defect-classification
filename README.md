# Wafer Map Defect Pattern Classification

Deep learning models that recognise defect patterns on semiconductor wafer maps, with a live dashboard.
Three models are trained and compared on the same test set: a **Custom CNN**, **MobileNetV2** and **ResNet50**.

Individual project by Waleed Khaled Bin Helabi for IMJ41203 Artificial Intelligence, Computer Engineering Programme, UniMAP.

- **Dashboard:** _add link after deployment_
- **Trained models:** see [models/MODELS.md](models/MODELS.md)

## Problem

Every die on a wafer is tested, and the failed dies often form a pattern. The pattern points to the cause: a line suggests a scratch, a ring at the edge suggests an etching or temperature problem. Engineers usually read these maps by eye, which is slow. This project classifies each map into one of nine classes:

`Center, Donut, Edge-Loc, Edge-Ring, Loc, Near-full, Random, Scratch, none`

## Results

All models were tested on the same 25,452 unseen wafers.

| Model | Accuracy | Macro precision | Macro recall | Macro F1 | Weighted F1 | CPU time per image | GPU time per image | Size | Parameters |
|---|---|---|---|---|---|---|---|---|---|
| **Custom CNN (deployed)** | **0.948** | **0.766** | **0.904** | **0.823** | **0.953** | **5.6 ms** | **1.4 ms** | **1.6 MB** | 391,593 |
| MobileNetV2 | 0.902 | 0.634 | 0.870 | 0.716 | 0.917 | 17.2 ms | 5.7 ms | 9.7 MB | 2,269,513 |
| ResNet50 | 0.863 | 0.640 | 0.865 | 0.705 | 0.890 | 42.4 ms | 9.1 ms | 95.1 MB | 23,606,153 |

Times were measured one image at a time on Google Colab (2 CPU cores, Tesla T4 GPU). Macro F1 is the main score: 85% of the wafers are `none`, so a model could reach 85% accuracy without finding a single defect.

**Why the Custom CNN is deployed:** it has the best validation macro F1 (0.813, against 0.732 and 0.703) and is also the fastest and smallest.

![F1-score per class](results/per_class_f1.png)

![Confusion matrix of the Custom CNN](results/confusion_matrix_custom_cnn.png)

### Limitations

- About 4% of normal wafers are flagged as a defect. For `Loc` and `Scratch`, the model finds about 80% of the wafers, but only about half of these predictions are correct.
- No identical map is shared between the splits, but 98.4% of the test wafers come from a production lot that also appears in training. Scores on completely new lots may be lower.
- ResNet50 reached its best validation score in its last epoch, so it might improve with longer training.
- `Near-full` has only 21 test wafers, so its score is uncertain.

## Dataset

**WM-811K** (`LSWMD.pkl`, about 2.1 GB), licence CC0: https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map

The dataset is not stored in this repository. Notebook 01 downloads it automatically. To download it yourself:

```python
import kagglehub
kagglehub.dataset_download("qingyi/wm811k-wafer-map")
```

If Kaggle asks for a login, run `kagglehub.login()` and enter your own API token. Never commit the token.

| Step | What is done | Why |
|---|---|---|
| Filter | Keep labelled wafers only | Supervised learning needs labels |
| Resize | 64×64, nearest-neighbour | Keeps the values exactly 0 (outside), 1 (good die), 2 (defective die) |
| Remove duplicates | Identical maps are removed before splitting | Prevents data leakage |
| Split | 70/15/15, stratified, seed 42 | Same class proportions in every split |
| Leakage check | Hashes of all maps are compared between splits | Proves that no identical map is shared |
| Imbalance | Class weights; at most 20,000 `none` maps in the training set | Rare defects are not ignored; validation and test sets are unchanged |
| Augmentation | Random flips and 90° turns (training only) | The defect class does not change when the wafer is turned |

## Run the training (Google Colab)

1. Upload this whole folder to Google Drive as `MyDrive/AI_Assignment2/wafer-map-defect-classification`.
2. Open the notebooks from Drive and use *Runtime → Run all*, in this order:

| Notebook | Runtime | Output |
|---|---|---|
| `01_wm811k_dataset_prep` | CPU | `wm811k_64.npz` (next to the project folder), dataset figures |
| `02_train_custom_cnn` | T4 GPU | `models/custom_cnn.keras`, training history |
| `03_train_mobilenetv2` | T4 GPU | `models/mobilenetv2.keras`, training history |
| `04_train_resnet50` | T4 GPU | `models/resnet50.keras`, training history |
| `05_evaluate_and_compare` | T4 GPU | All metrics and figures in `results/`, `models/best_model.keras`, `app/samples.npz` |

Notebooks 02–05 can also be run as scripts (`pip install -r requirements-train.txt` first):

```
python -m src.train --config configs/custom_cnn.json --data ../wm811k_64.npz
python -m src.evaluate --data ../wm811k_64.npz
```

## Run the dashboard

```
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The dashboard accepts `.npy`, `.png` and `.jpg` wafer maps, runs the model live and shows the predicted class, the confidence and the inference time. It also includes unseen test wafers, so it can be tried without any file. Invalid files give a clear message.

Test the input checks with `pip install pytest` and `python -m pytest`.

## Project structure

```
configs/     hyperparameters, one file per model
notebooks/   the five steps, in order
src/         data.py (shared preprocessing), prepare.py (dataset), models.py, train.py,
             evaluate.py, plots.py, inference.py (timed prediction), inputs.py (upload checks)
app/         Streamlit dashboard and unseen sample wafers
models/      deployed model and download links
results/     tables and figures
tests/       tests for the upload checks
```

## Reproducibility

- Seed 42 is used for the split, the training and the sample selection. Training on a GPU can still give slightly different numbers from run to run.
- `results/training_<model>.json` records the hyperparameters, class weights, training time, GPU and software versions.
- All models use the same split and the same test set.
- Each model was trained twice. The settings of the second run were chosen from the validation curves, before the test set was used. The first runs are kept in `results/first_run_<model>/`.
- The model to deploy is chosen with **validation** scores and CPU speed, so the test set stays independent.

## References

- M.-J. Wu, J.-S. R. Jang and J.-L. Chen, "Wafer Map Failure Pattern Recognition and Similarity Ranking for Large-Scale Data Sets," *IEEE Trans. Semicond. Manuf.*, vol. 28, no. 1, pp. 1–12, Feb. 2015.
- M. Sandler, A. Howard, M. Zhu, A. Zhmoginov and L.-C. Chen, "MobileNetV2: Inverted Residuals and Linear Bottlenecks," in *Proc. IEEE/CVF Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2018, pp. 4510–4520.
- K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," in *Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR)*, 2016, pp. 770–778.
- Pretrained ImageNet weights: [Keras Applications](https://keras.io/api/applications/).
