# Plant Disease Detection

A beginner-friendly, production-ready deep learning project that detects plant diseases from leaf images using:

- **MobileNetV2** — lightweight, pre-trained CNN (Transfer Learning)
- **TensorFlow / Keras** — model training and inference
- **Grad-CAM** — visual explanation of model decisions
- **Streamlit** — interactive web app (no React/JS needed!)

---

## Project Structure

```
plant-disease-detection/
│
├── dataset/                  ← your image data goes here
│   ├── train/
│   │   ├── Apple___Apple_scab/
│   │   ├── Apple___healthy/
│   │   └── ...
│   └── val/
│       ├── Apple___Apple_scab/
│       └── ...
│
├── models/                   ← auto-created by train.py
│   ├── plant_disease_model.h5
│   ├── class_names.json
│   ├── training_curves.png
│   └── training_log.csv
│
├── utils/
│   └── preprocess.py         ← shared preprocessing helpers
│
├── train.py                  ← model training script
├── app.py                    ← Streamlit web app
├── gradcam.py                ← Grad-CAM implementation
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1. Clone & install dependencies

```bash
git clone <your-repo-url>
cd plant-disease-detection

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Download the dataset

We use the **PlantVillage** dataset (38 classes, ~87 000 images).

**Option A — Kaggle CLI (recommended)**
```bash
pip install kaggle
kaggle datasets download -d emmarex/plantdisease
unzip plantdisease.zip -d dataset_raw
```

**Option B — Direct browser download**  
→ https://www.kaggle.com/datasets/emmarex/plantdisease

### 3. Prepare the folder structure

```bash
# The dataset usually comes as a single flat folder.
# Split it into train/val (80/20) with the helper below:

python - <<'EOF'
import os, shutil, random, pathlib

src   = "dataset_raw/PlantVillage"    # adjust if needed
dst   = "dataset"
split = 0.8
random.seed(42)

for cls in os.listdir(src):
    imgs = list(pathlib.Path(src, cls).glob("*.*"))
    random.shuffle(imgs)
    cut  = int(len(imgs) * split)
    for phase, subset in [("train", imgs[:cut]), ("val", imgs[cut:])]:
        out = pathlib.Path(dst, phase, cls)
        out.mkdir(parents=True, exist_ok=True)
        for p in subset:
            shutil.copy(p, out / p.name)

print("Done!")
EOF
```

After running the script, your `dataset/` should look like:
```
dataset/
  train/
    Apple___Apple_scab/   ← ~560 images
    Apple___healthy/
    ...
  val/
    Apple___Apple_scab/   ← ~140 images
    ...
```

### 4. Train the model

```bash
python train.py
```

Training takes ~15–30 min on a GPU, longer on CPU.  
Results are saved to `models/`.

### 5. Launch the web app

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser, upload a leaf image, and get instant results!

---

## How It Works

### Transfer Learning with MobileNetV2

```
Input Image (224×224×3)
        ↓
  MobileNetV2 Backbone          ← pre-trained on ImageNet
  (feature extractor, frozen)
        ↓
  Global Average Pooling
        ↓
  Dense(256) + Dropout(0.4)     ← our custom head
        ↓
  Dense(128) + Dropout(0.3)
        ↓
  Dense(38, softmax)            ← 38 disease/healthy classes
        ↓
  Predicted Class + Confidence
```

**Phase 1** — Only the custom head is trained (fast, ~5 epochs).  
**Phase 2** — Upper backbone layers are unfrozen for fine-tuning (lower LR).

### Grad-CAM Explained

```
Image → Forward Pass → Predicted Class Score
                              ↓
                 Gradients w.r.t. last Conv layer
                              ↓
                  Global Average Pool (per channel)
                              ↓
                  Weight feature maps × grad weights
                              ↓
                   ReLU + Normalise → Heatmap
                              ↓
                  Upsample + Overlay on image
```

---

## Dataset Classes (PlantVillage — 38 classes)

| Plant     | Diseases included                            |
|-----------|----------------------------------------------|
| Apple     | Apple scab, Black rot, Cedar rust, Healthy   |
| Corn      | Cercospora, Common rust, Blight, Healthy     |
| Grape     | Black rot, Esca, Blight, Healthy             |
| Tomato    | Blight, Spot, Mosaic virus, Yellow curl, … |
| Potato    | Early blight, Late blight, Healthy           |
| + 10 more plant types                                       |

---

## Configuration

All training hyperparameters live at the top of `train.py` in the `CONFIG` dict:

| Parameter        | Default | Description                         |
|------------------|---------|-------------------------------------|
| `img_size`       | 224×224 | Input resolution                    |
| `batch_size`     | 32      | Lower if you run out of memory      |
| `epochs`         | 20      | Total fine-tuning epochs            |
| `learning_rate`  | 1e-4    | Initial LR (Phase 2 uses LR/10)     |
| `fine_tune_at`   | 100     | Unfreeze backbone from this layer   |

---

## Expected Results

| Metric       | Approx. Value |
|--------------|---------------|
| Val Accuracy | ~94–97%       |
| Val Loss     | ~0.10–0.20    |
| Model Size   | ~14 MB        |
| Inference    | ~50 ms/image  |

*(Results vary by hardware and exact dataset split.)*

---

## Screnshots
### Home Page
<img width="839" height="399" alt="Screenshot 2026-06-04 064930" src="https://github.com/user-attachments/assets/b0f43ad9-2b9c-4ec1-8878-3b030ea46caf" />
##
### Disease Detection Result
<img width="1919" height="822" alt="Screenshot 2026-06-04 065012" src="https://github.com/user-attachments/assets/d4cfa0d5-a538-4500-91f8-a00ee2f38de1" />
##
### Grad-CAM Heatmap
<img width="1919" height="821" alt="Screenshot 2026-06-04 065035" src="https://github.com/user-attachments/assets/718f1513-47e2-4135-bcf3-5717e88c647b" />
##
### General Treatment Tips
<img width="1901" height="819" alt="Screenshot 2026-06-04 065054" src="https://github.com/user-attachments/assets/587017c9-c214-4313-aca5-521c171f5de6" />





---

## Troubleshooting

| Problem | Fix |
|---|---|
| `OOM` during training | Reduce `batch_size` to 16 |
| `No Conv2D layer` Grad-CAM error | The model has no conv layer; use a different architecture |
| App shows "No model found" | Run `python train.py` first |
| Low accuracy (<85%) | Add more data, increase epochs, or reduce dropout |
| Slow CPU training | Use Google Colab (free GPU) |

---

## Next Steps

- [ ] Add more plant species / diseases
- [ ] Export to TensorFlow Lite for mobile deployment
- [ ] Build a REST API with FastAPI
- [ ] Add LIME explanations alongside Grad-CAM
- [ ] Integrate weather data for disease risk prediction

---

## License

MIT License — free to use, modify, and distribute.

---

## Acknowledgements

- [PlantVillage Dataset](https://www.kaggle.com/datasets/emmarex/plantdisease) — Hughes et al.
- [MobileNetV2](https://arxiv.org/abs/1801.04381) — Sandler et al., Google
- [Grad-CAM](https://arxiv.org/abs/1610.02391) — Selvaraju et al.
