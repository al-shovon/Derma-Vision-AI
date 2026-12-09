<div align="center">

# 🩺 DermaVision AI

### Explainable deep learning for skin-lesion screening from dermoscopic images

Upload a dermoscopy image and get a predicted lesion type, a confidence score, and a heatmap of *where the model looked*.

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://derma-vision-ai.streamlit.app/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/al-shovon/Derma-Vision-AI/blob/main/DermaVision_Colab.ipynb)
![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EfficientNet--B0-EE4C2C?logo=pytorch&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-web%20app-FF4B4B?logo=streamlit&logoColor=white)
![Dataset: HAM10000](https://img.shields.io/badge/Dataset-HAM10000-1F6F8B)
![License: MIT](https://img.shields.io/badge/License-MIT-2E8B57)
![Status: research prototype](https://img.shields.io/badge/Status-research%20prototype-C77700)

[Live demo](https://derma-vision-ai.streamlit.app/) · [Try it](#try-it) · [How it works](#how-it-works) · [Results](#results) · [Run locally](#run-it-on-your-computer) · [Train your own](#train-your-own-model) · [FAQ](#faq) · [Limitations](#limitations-and-responsible-use)

</div>

> [!WARNING]
> **Not a medical device.** DermaVision AI is a research and learning project. It cannot diagnose skin cancer, and its output must never be used to decide whether to seek medical care. If a mole or skin spot worries you, see a dermatologist.

## What is this?

Skin cancer is most treatable when it is found early. Dermatologists examine suspicious spots with a *dermatoscope*, a lighted magnifier that reveals structures the naked eye cannot see. This project explores a question: **can a neural network learn to recognise common skin-lesion types from those images, and can it show its reasoning well enough for a person to question it?**

Give the app one dermoscopic image. It first checks that the upload really looks like a dermoscopic skin-lesion image and rejects anything else (objects, animals, documents, screenshots, ordinary photos). If the image passes, it returns:

- **A predicted lesion class** (one of seven) with a risk group: benign, pre-malignant or malignant. The prediction combines several networks (an ensemble) for higher accuracy.
- **A confidence score** and the full probability table, so you can see how sure or unsure the model is.
- **A Grad-CAM heatmap** showing which parts of the image pushed the model toward its answer.
- **Warnings** when the confidence is low or the image is very small.

## Try it

| I want to… | Go here |
|---|---|
| try the live app in my browser | [derma-vision-ai.streamlit.app](https://derma-vision-ai.streamlit.app/) |
| run the app on my computer | [Run it on your computer](#run-it-on-your-computer) |
| train the model myself, free, in the browser | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/al-shovon/Derma-Vision-AI/blob/main/DermaVision_Colab.ipynb) |
| understand how it works | [How it works](#how-it-works) |
| see how well it performs | [Results](#results) |
| know what it cannot do | [Limitations and responsible use](#limitations-and-responsible-use) |

The fastest start (needs Python 3.10 or newer):

```bash
git clone https://github.com/al-shovon/Derma-Vision-AI.git
cd Derma-Vision-AI
pip install -r requirements.txt
streamlit run app.py
```

Then open <http://localhost:8501>, pick one of the built-in sample images or upload your own dermoscopic image, and explore the result.

<details>
<summary><b>What you will see in the app</b></summary>

| App element | What it means |
|---|---|
| Coloured bar and risk group | Whether the predicted class is benign, pre-malignant or malignant |
| Confidence | The model's softmax score for its top class. It is **not** a calibrated probability of disease |
| Runner-up | The second most likely class and its score |
| Suspicious classes | Combined probability of melanoma, basal cell carcinoma and actinic keratosis / intraepithelial carcinoma |
| Probability table | The score for all seven classes |
| Grad-CAM panels | The input, the heatmap and an overlay. Warm colours mark regions that raised the score of the selected class |
| Low-confidence warning | Appears when the top score is below the threshold you set in the sidebar |
| Rejection message | Shown instead of a prediction when the upload does not look like a dermoscopic skin-lesion image (see [Input check](#input-check)) |

</details>

## How it works

```mermaid
flowchart LR
    A["Uploaded image"] --> Q["Quick checks<br/>size and blank-image test"]
    Q --> B["Resize to 224 x 224<br/>and normalise"]
    B --> C["EfficientNet-B0<br/>fine-tuned on HAM10000"]
    C --> G{"Skin-image check<br/>close to the training images?"}
    G -- "no" --> R["Rejected with<br/>an explanation"]
    G -- "yes" --> D["Ensemble of networks<br/>(+ test-time augmentation)<br/>7 class probabilities"]
    D --> E["Predicted class<br/>and confidence"]
    G -- "yes" --> F["Grad-CAM"]
    F --> H2["Heatmap overlay"]
    E --> S["Streamlit app"]
    H2 --> S
    R --> S
```

1. **Quick checks.** Images that are tiny or blank are rejected immediately.
2. **Preprocess and extract features.** The image is resized and normalised exactly as during training and passed through EfficientNet-B0, a small convolutional network pre-trained on ImageNet and fine-tuned on HAM10000.
3. **Skin-image check.** The app measures how far the image's features are from those of the training images. Images that are too far away (objects, animals, documents, screenshots, ordinary photos) are rejected. See [Input check](#input-check).
4. **Classify.** An ensemble of networks (see [Ensemble learning](#ensemble-learning)) separates seven lesion types. Their class probabilities are averaged, optionally over flipped and rotated copies of the image.
5. **Explain.** Grad-CAM takes each network's last convolutional feature maps, weights each one by how much it raised the predicted class's score, averages the maps of the networks, and paints the result over the image.
6. **Present.** The Streamlit app shows the prediction, confidence, probability table and heatmap, with plain-language warnings.

<details>
<summary><b>How the model was trained</b></summary>

```mermaid
flowchart TD
    A["HAM10000<br/>10,015 images, 7 classes"] --> B["Split by lesion<br/>70% train, 15% validation, 15% test"]
    B --> C["Augment training images<br/>flips, rotation, colour jitter"]
    C --> D["Fine-tune EfficientNet-B0<br/>class-weighted loss, AdamW, cosine schedule"]
    D --> E["Keep the epoch with the<br/>best validation macro-F1"]
    E --> F["Evaluate once on the test split"]
    F --> G["Save weights, metrics and plots"]
```

| Setting | Value |
|---|---|
| Backbone | EfficientNet-B0 (ImageNet weights), dropout 0.3, linear head with 7 outputs |
| Input size | 224 x 224 by default (`--img_size`) |
| Optimiser | AdamW, learning rate 3e-4, weight decay 1e-4, cosine annealing |
| Loss | Cross-entropy with label smoothing 0.05 and class weights (square-root inverse frequency) |
| Augmentation | Horizontal and vertical flips, rotation up to 30 degrees, small colour jitter |
| Model selection | Best validation macro-F1, early stopping after 6 epochs without improvement |
| Precision | Mixed precision on GPU |

</details>

## Input check

A classifier will happily give a confident answer for *any* image, even a photo of a cat. DermaVision AI therefore checks every upload before predicting anything:

1. **Quick checks** reject images that are too small (under 64 pixels on the short side) or blank.
2. **Skin-image check.** The network's internal features of the upload are compared with those of the HAM10000 training images using the Mahalanobis distance, a standard out-of-distribution test ([Lee et al., 2018](https://arxiv.org/abs/1807.03888)). If the image is too far from every lesion class, it is rejected and no prediction is shown.

The sidebar offers three strictness levels. Each limit is set so that a fixed share of held-out dermoscopic images passes: 99.5% (Lenient), 99% (Standard, the default) and 95% (Strict). How many non-skin test images the released model rejects is measured and stored in [`models/gate_report.json`](models/gate_report.json).

> [!NOTE]
> The check asks "does this look like the dermoscopic images the model was trained on?", which is stricter than "is there skin in the picture?". Ordinary phone photos of skin are rejected on purpose, because the classifier is unreliable on them. A dermoscopic image from a very different device may be rejected too; the Lenient setting helps, and the check can be refitted with more data.

<details>
<summary><b>Refit the check for your own model</b></summary>

The check is fitted on the training images of the model it protects, so refit it whenever you retrain.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/al-shovon/Derma-Vision-AI/blob/main/DermaVision_Gate_Colab.ipynb)

Or from the command line, after training:

```bash
python fit_gate.py --data_dir /path/to/HAM10000 --ckpt models/dermavision_best.pt --out_dir gate_out
```

It writes `gate.npz` and `gate_report.json` to `gate_out/`; copy both into `models/`. The script also downloads two small sets of everyday photos (CIFAR-10 and Flowers102) and generates synthetic images (noise, gradients, text pages) to measure how many non-skin images the check rejects.

</details>

## Ensemble learning

One network can be confidently wrong in a way another network is not. DermaVision AI therefore combines several networks, which usually improves accuracy and macro-F1 over any single one:

| Network | Why it is included |
|---|---|
| EfficientNet-B0 (224 px) | The original model. It also provides the features for the input check |
| DenseNet-121 (224 px) | A different architecture, so its mistakes differ |
| EfficientNet-B2 (260 px) | A larger EfficientNet that sees the image at a higher resolution |

- **Soft voting.** The app averages the class probabilities of the networks, using weights chosen on the validation split.
- **Test-time augmentation (TTA).** Each network's prediction is averaged over flipped (4 views) or flipped and rotated (8 views) copies of the image. Dermoscopic images have no canonical orientation, so every copy is a valid view of the same lesion. The sidebar lets visitors switch it off, because more views are slower.
- **No peeking at the test set.** The weights and the TTA mode are chosen on the validation split only. The test split is used once, for the numbers in [`models/ensemble_metrics.json`](models/ensemble_metrics.json).
- **Ensemble Grad-CAM.** The heatmap in the app is the average of the networks' Grad-CAM maps.

![Single networks and the ensemble on the test set](models/ensemble_comparison.png)

<details>
<summary><b>Build the ensemble yourself</b></summary>

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/al-shovon/Derma-Vision-AI/blob/main/DermaVision_Ensemble_Colab.ipynb)

Or from the command line, with HAM10000 downloaded (see [Train your own model](#train-your-own-model)):

```bash
python train.py --data_dir /path/to/HAM10000 --arch densenet121 --out_dir ensemble_work/densenet121
python train.py --data_dir /path/to/HAM10000 --arch efficientnet_b2 --img_size 260 --out_dir ensemble_work/efficientnet_b2
python eval_ensemble.py --data_dir /path/to/HAM10000 --out_dir ensemble_out --member EfficientNet-B0=models/dermavision_best.pt --member DenseNet-121=ensemble_work/densenet121/dermavision_best.pt --member EfficientNet-B2=ensemble_work/efficientnet_b2/dermavision_best.pt
```

`train.py --arch` accepts `efficientnet_b0` to `efficientnet_b3` and `densenet121`. `eval_ensemble.py` writes `ensemble.json`, an `ensemble/` folder with the checkpoints, `ensemble_metrics.json` and two figures to `--out_dir`; copy them into `models/`. The first `--member` is the primary network, the one the input check was fitted on. Without `models/ensemble.json` the app simply uses `models/dermavision_best.pt` alone.

</details>

## The seven classes

| Code | Lesion type | Risk group | Images in HAM10000 |
|---|---|---|---|
| `nv` | Melanocytic nevus (common mole) | Benign | 6,705 |
| `mel` | Melanoma | Malignant | 1,113 |
| `bkl` | Benign keratosis-like lesion | Benign | 1,099 |
| `bcc` | Basal cell carcinoma | Malignant | 514 |
| `akiec` | Actinic keratosis / intraepithelial carcinoma | Pre-malignant | 327 |
| `vasc` | Vascular lesion | Benign | 142 |
| `df` | Dermatofibroma | Benign | 115 |

The classes are very unbalanced: about two thirds of the images are common moles. A model that always answered "nevus" would score about 67% accuracy but only about 14% balanced accuracy. That is why this project reports balanced accuracy, macro-F1 and per-class recall instead of plain accuracy.

## Results

The model is evaluated **once**, on a held-out test split made of lesions it never saw during training or model selection.

| Training curves | Confusion matrix (test set) |
|---|---|
| ![Training and validation loss and macro-F1 per epoch](models/training_curves.png) | ![Confusion matrix on the test set](models/confusion_matrix.png) |

The exact numbers (accuracy, balanced accuracy, macro-F1, macro-AUC and per-class precision, recall and F1) are in [`models/metrics.json`](models/metrics.json). When you read them, look first at the recall of the three cancer-related classes (`mel`, `bcc`, `akiec`) and at how often melanoma is mistaken for a common mole. The ensemble is evaluated in the same way; its numbers are in [`models/ensemble_metrics.json`](models/ensemble_metrics.json) and its confusion matrix is `models/ensemble_confusion_matrix.png`.

## Run it on your computer

<details open>
<summary><b>Step by step</b></summary>

1. Install [Python 3.10-3.12](https://www.python.org/downloads/) and [Git](https://git-scm.com/downloads).
2. Get the code and create a virtual environment:

   ```bash
   git clone https://github.com/al-shovon/Derma-Vision-AI.git
   cd Derma-Vision-AI
   python -m venv .venv
   # Windows:      .venv\Scripts\activate
   # macOS/Linux:  source .venv/bin/activate
   ```

3. Install the dependencies. The first line is optional (Windows/Linux): it installs the smaller CPU-only build of PyTorch.

   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install -r requirements.txt
   ```

4. Start the app:

   ```bash
   streamlit run app.py
   ```

5. Open <http://localhost:8501>. Press `Ctrl+C` in the terminal to stop it.

</details>

<details>
<summary><b>Something went wrong?</b></summary>

- **`ModuleNotFoundError`**: the virtual environment is not activated, or the install did not finish. Activate it and run the install again.
- **"Model file not found"**: the app expects `models/dermavision_best.pt` next to `app.py`. Train a model (next section) or restore that file.
- **A `torch.classes` message in the terminal**: harmless. Start the app with `streamlit run app.py --server.fileWatcherType none` to hide it.

</details>

## Train your own model

**One click, free GPU:**

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/al-shovon/Derma-Vision-AI/blob/main/DermaVision_Colab.ipynb)

Open the notebook, choose **Runtime > Change runtime type > T4 GPU**, and run the cells from top to bottom (about 30-60 minutes). It downloads this repository and the HAM10000 dataset, explores the data, runs a 1-epoch smoke test, trains for 20 epochs, and saves the results to your Google Drive.

> [!NOTE]
> Free Colab does not guarantee a GPU or a session length, so keep the tab open while training. `train.py` cannot resume an interrupted run; if the session dies, start the training cell again.

After training, fit the [input check](#input-check) with the second notebook. To raise accuracy further, build an [ensemble](#ensemble-learning) with the third.

<details>
<summary><b>Run training from the command line</b></summary>

Download HAM10000 (see [Acknowledgements](#acknowledgements-and-citations)) so that `HAM10000_metadata.csv` and the `.jpg` images are somewhere under one folder, then:

```bash
python train.py --data_dir /path/to/HAM10000 --out_dir models --epochs 20
```

A quick check that everything runs, even without a GPU:

```bash
python train.py --data_dir /path/to/HAM10000 --epochs 1 --img_size 64 --batch_size 8 --workers 0 --no_pretrained
```

| Option | Default | Meaning |
|---|---|---|
| `--data_dir` | required | Folder containing the metadata CSV and the images (subfolders are searched) |
| `--out_dir` | `models` | Where weights, metrics and plots are written |
| `--epochs` | 20 | Maximum number of epochs |
| `--batch_size` | 32 | Images per training step |
| `--lr` | 3e-4 | Learning rate |
| `--img_size` | 224 | Input resolution |
| `--patience` | 6 | Early-stopping patience in epochs |
| `--workers` | 2 | Data-loading processes |
| `--seed` | 42 | Random seed |
| `--no_pretrained` | off | Skip the ImageNet weights (offline debugging only) |

Outputs in `--out_dir`: `dermavision_best.pt`, `metrics.json`, `history.json`, `confusion_matrix.png`, `training_curves.png` and `samples/` (a few held-out test images the app offers as demos).

</details>

<details>
<summary><b>Deploy your own copy</b></summary>

[Streamlit Community Cloud](https://streamlit.io/cloud) can host the app for free; CPU is enough.

1. Fork this repository.
2. Add `--extra-index-url https://download.pytorch.org/whl/cpu` as the first line of `requirements.txt` to get the small CPU-only PyTorch, and pin the versions you tested.
3. Sign in at [share.streamlit.io](https://share.streamlit.io) with GitHub, choose **New app**, select your fork and `app.py`, and deploy.

</details>

## Project structure

```text
Derma-Vision-AI/
├── app.py                           # Streamlit app: upload, input check, ensemble prediction, Grad-CAM
├── train.py                         # lesion-level split, training (--arch), evaluation, plots
├── dermavision.py                   # shared code: classes, networks (EfficientNet, DenseNet), Grad-CAM
├── ensemble.py                      # ensemble inference: loading, test-time augmentation, averaged Grad-CAM
├── ensembling.py                    # chooses ensemble weights and augmentation on validation data
├── eval_ensemble.py                 # evaluates the networks and builds the ensemble
├── skingate.py                      # input check: quick tests and the out-of-distribution gate
├── fit_gate.py                      # fits the input check on the trained model
├── DermaVision_Colab.ipynb          # one-click Colab notebook for training
├── DermaVision_Ensemble_Colab.ipynb # Colab notebook that trains the extra networks and builds the ensemble
├── DermaVision_Gate_Colab.ipynb     # Colab notebook that fits the input check
├── requirements.txt
├── .streamlit/config.toml           # theme and server settings
└── models/
    ├── dermavision_best.pt          # primary network (EfficientNet-B0)
    ├── ensemble.json                # ensemble members, weights and test-time augmentation
    ├── ensemble/                    # checkpoints of all ensemble members
    ├── ensemble_metrics.json        # ensemble results on the test set
    ├── ensemble_comparison.png
    ├── ensemble_confusion_matrix.png
    ├── gate.npz                     # fitted input check
    ├── gate_report.json             # how well the input check works
    ├── metrics.json                 # test-set results of the primary network
    ├── history.json                 # per-epoch loss and F1
    ├── training_curves.png
    ├── confusion_matrix.png
    └── samples/                     # a few held-out test images for the demo
```

## Design decisions

<details>
<summary><b>Why the project is built this way</b></summary>

- **Split by lesion, not by image.** HAM10000 contains several photos of many lesions. Splitting by image would put near-duplicates in both training and test sets and inflate the score. Here every lesion lives in exactly one split (stratified by class), so the test score reflects lesions the model has never seen.
- **Handle imbalance on purpose.** Class-weighted loss, augmentation, and choosing the best epoch by validation macro-F1 rather than accuracy.
- **Transfer learning.** About ten thousand images is small for training from scratch, so the network starts from ImageNet weights. EfficientNet-B0 is also light enough to run on a CPU inside the web app.
- **Metrics that match the problem.** Balanced accuracy, macro-F1, macro-AUC and per-class recall, plus the confusion matrix, because the cost of missing a melanoma is not the cost of mislabelling a mole.
- **Honest explanations.** Grad-CAM is shown as "where the model looked", not as proof that its reasoning is right.
- **Safety by default.** The app always shows the disclaimer, warns on low confidence, and adds a "cannot rule out skin cancer" note even to benign predictions.
- **Reject what the model was not built for.** A classifier answers confidently for any input, so uploads that do not resemble the training images are refused before any prediction is made.
- **Combine networks, and choose on validation data.** An ensemble of different architectures reduces the chance that one network's blind spot decides the answer. The weights and the test-time augmentation mode are picked on the validation split, and a cheaper option is kept unless a costlier one clearly helps.

</details>

## Limitations and responsible use

- **One dataset.** The model learned from HAM10000 only. HAM10000 was collected mostly at two sites (Austria and Australia) and probably under-represents darker skin tones, so performance on other populations, cameras and clinics is unknown.
- **Dermoscopy only.** Ordinary phone photos look very different and give unreliable results.
- **Ensembles cost time and share biases.** Networks trained on the same data can share the same blind spots, and the ensemble is slower than a single network on a CPU.
- **The input check is a filter, not a guarantee.** It can wrongly reject unusual dermoscopic images, and it can accept an odd image that happens to look similar to the training data.
- **Confidence is not probability.** The score is a softmax output, not a calibrated chance of disease.
- **Heatmaps can mislead.** Grad-CAM can highlight artefacts such as rulers, ink marks or image borders. It shows correlation, not causation.
- **No clinical validation.** There has been no prospective or clinical evaluation of any kind.
- **Do not use it for real decisions.** Use it to learn, to teach, and to build better research.

## Privacy and security

- Images you upload are processed in memory and are not saved or logged by this code. Even so, **do not upload images of real patients or identifiable people to a public demo**.
- The page loads two fonts from Google Fonts, so a visitor's browser contacts Google. Delete the `@import` line near the top of `app.py` if you want zero third-party requests.
- Model weights are loaded with `torch.load(..., weights_only=True)`. Never load `.pt` files from untrusted sources without that option.
- No keys or secrets belong in this repository. If you use a Kaggle API token in Colab, store it as a Colab secret, never in code.
- Found a problem? Please open an [issue](https://github.com/al-shovon/Derma-Vision-AI/issues) without posting sensitive details.

## FAQ

<details>
<summary><b>Can it tell me whether my mole is cancer?</b></summary>

No. It is a learning project trained on a single dataset and has never been clinically validated. Only a doctor can assess a skin lesion. If something looks new, changing, bleeding or different from your other moles, book a dermatology appointment.

</details>

<details>
<summary><b>Why did my phone photo get a low-confidence warning?</b></summary>

The model has only ever seen dermoscopic images, taken with a dermatoscope. Ordinary photos look very different, so its answers on them are unreliable. The warning is there on purpose.

</details>

<details>
<summary><b>Why was my skin photo rejected?</b></summary>

The app does not just look for skin; it checks whether the upload resembles the dermoscopic images the model was trained on. Ordinary photos of skin look very different, and the classifier would be unreliable on them, so they are refused. Use a close-up dermoscope image of one lesion. If you are sure the image is dermoscopic, try the **Lenient** setting in the sidebar.

</details>

<details>
<summary><b>What do the heatmap colours mean?</b></summary>

Warm colours (red, yellow) mark regions that raised the score of the selected class; cool colours (blue) had little influence. Use it as a visual sanity check. If the model is "looking" at a ruler or a border instead of the lesion, treat the prediction with suspicion.

</details>

<details>
<summary><b>How accurate is it?</b></summary>

See [Results](#results) and `models/metrics.json`. Because two thirds of the images are common moles, read balanced accuracy and per-class recall rather than accuracy alone.

</details>

<details>
<summary><b>Can I use it commercially?</b></summary>

The code is MIT-licensed, but the HAM10000 dataset is CC BY-NC 4.0, which allows non-commercial use only. Treat the trained weights and the sample images as derived from that data and use them for non-commercial research and learning.

</details>

<details>
<summary><b>Can I train it on my own dataset?</b></summary>

`train.py` expects HAM10000's layout: a metadata file with `lesion_id`, `image_id` and `dx` columns plus the image files. For another dataset, adapt `load_metadata` and the class list in `dermavision.py`, and keep the split grouped by lesion or patient.

</details>

## Roadmap

- [x] Lesion-level data split with no leakage
- [x] EfficientNet-B0 transfer learning with class-weighted loss
- [x] Grad-CAM explanations
- [x] Streamlit app with safety messaging
- [x] One-click Colab training notebook
- [x] Public live demo
- [x] Input check that rejects non-skin images
- [ ] Calibrated confidence (temperature scaling)
- [x] Ensemble of networks with test-time augmentation
- [ ] Ablations: image size and more backbones
- [ ] Evaluation on external data and across skin tones

## Acknowledgements and citations

- **Dataset:** HAM10000, by Tschandl, Rosendahl and Kittler. Available on [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000) and on the [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T). Licence: CC BY-NC 4.0, so credit the authors and use it non-commercially.
- **EfficientNet:** Tan and Le, [*EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks*](https://arxiv.org/abs/1905.11946), ICML 2019.
- **Grad-CAM:** Selvaraju et al., [*Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization*](https://arxiv.org/abs/1610.02391), ICCV 2017.
- **DenseNet:** Huang et al., [*Densely Connected Convolutional Networks*](https://arxiv.org/abs/1608.06993), CVPR 2017.
- Built with PyTorch, torchvision, scikit-learn, Matplotlib and Streamlit, and trained on Google Colab.

<details>
<summary><b>BibTeX for the dataset</b></summary>

```bibtex
@article{tschandl2018ham10000,
  title   = {The {HAM10000} dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions},
  author  = {Tschandl, Philipp and Rosendahl, Cliff and Kittler, Harald},
  journal = {Scientific Data},
  volume  = {5},
  pages   = {180161},
  year    = {2018},
  doi     = {10.1038/sdata.2018.161}
}
```

</details>

## License

The code is released under the [MIT License](LICENSE). The HAM10000 data, and anything derived from it (including the trained weights and sample images in `models/`), stays under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).

Maintained by [@al-shovon](https://github.com/al-shovon). Suggestions and issues are welcome. If this project helped you learn something, a ⭐ is always appreciated.
