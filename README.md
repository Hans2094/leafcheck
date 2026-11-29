# LeafCheck: Plant Disease Diagnosis with an Efficient Vision Transformer

LeafCheck is a Streamlit app that diagnoses plant leaf diseases from a photo. It uses a DeiT-Small Vision Transformer
with **attention-guided token pruning**, which cuts the computation per photo by about 35 percent while keeping
accuracy close to the full model. The app compares the pruned model with the full model live and shows which image
patches the pruned model kept.

This is the CAC project (Phases 1 to 4): [Your Name], [Register No.], [Course / Institution].

![LeafCheck screenshot](docs/screenshots/diagnosis.png)

## Problem
Vision Transformers classify leaf images accurately, but every image patch goes through every layer, and the cost of
self-attention grows with the square of the number of patches. This makes them expensive for the low-cost phones many
farmers use.

## Approach
- **Baseline:** DeiT-Small (ImageNet-pretrained), fine-tuned on PlantVillage (38 classes).
- **Improvement:** after layers 3, 6 and 9, patches are ranked by how much the [CLS] token attends to them. The top
  70 percent are kept, and the rest are merged into one score-weighted token. The pruned model is fine-tuned with the
  full model as a teacher (knowledge distillation).
- **Demo:** a Streamlit interface for photo upload, diagnosis, model comparison and a kept-patch picture.

## Results (PlantVillage test split, 8,036 images)

| Model | Accuracy | Macro F1 | Compute | CPU time (1 thread) |
|---|---|---|---|---|
| Baseline DeiT-Small | 99.60% | 99.52% | 4.599 GMACs | 118.8 ms |
| Pruned model (proposed) | 99.66% | 99.54% | 2.994 GMACs (34.9% less) | 92.6 ms (about 22% faster) |

- Accuracy is **maintained**, not improved. A second run with the same settings differed by about 0.15 points, so
  small differences between the models are within run-to-run noise.
- Parameters (21.68M) and model size (about 87 MB) are unchanged, because pruning removes patches, not weights.
- The saved weights used by the demo come from the second run (baseline 99.75%, pruned 99.60%).
- "Low-end device" is simulated with a single CPU thread and batch size 1. The model was not run on a phone.

## Repository structure
```
streamlit_app.py            the app (model code, helpers, interface)
requirements.txt            Python packages
.streamlit/config.toml      colour theme
examples/                   sample leaves from the test split
notebooks/                  Phase 3 notebook (training and benchmarking)
docs/                       screenshots and reports
```

## Getting started

1. **Install the packages**
   ```
   pip install -r requirements.txt
   ```
2. **Download the model weights.** They are too large for the repository. Download `pruned_vit_plant.pt` and
   `baseline.pt` from the [Releases page]([link to your release]) and place them next to `streamlit_app.py`.
   You can also recreate them by running the notebook in `notebooks/`.
3. **Run the app**
   ```
   streamlit run streamlit_app.py
   ```
   On Windows you can use `py -m streamlit run streamlit_app.py`. Open `http://localhost:8501`. The first start
   takes 10 to 20 seconds while the models load.

### Opening it on a phone (optional)
The model keeps running on your computer, and the phone acts as the screen. One way is a temporary HTTPS tunnel with
[Cloudflare Tunnel](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/):
```
cloudflared tunnel --url http://localhost:8501
```
Open the `trycloudflare.com` address it prints in the phone's browser. The address stops working when you close the
tunnel.

## Sample leaves
The images in `examples/` come from the PlantVillage test split.

| File | True class |
|---|---|
| leaf_1 | Apple, apple scab |
| leaf_2 | Potato, early blight |
| leaf_3 | Soybean, healthy |
| leaf_4 | Tomato, target spot |
| leaf_5 | Peach, bacterial spot |
| leaf_6 | Tomato, Septoria leaf spot |

Only `leaf_2` and `leaf_3` were checked in the interface. [Update if you test the others.]

## Limitations
- Trained on PlantVillage (single leaves on plain backgrounds). Accuracy on cluttered field photos was not measured.
- Covers 14 crops and 38 classes. Other plants are not supported.
- Confidence rarely exceeds about 90 percent because of label smoothing, so it is not a calibrated probability.
- Timings are measured live and vary by a few milliseconds between runs.
- A decision-support demo, not a replacement for expert diagnosis. No treatment advice is given.

## Data and credits
- Dataset: PlantVillage (Hughes and Salathe, 2015), obtained from the Hugging Face copy
  `geraldmc/plantvillage-full` (54,304 images, 38 classes). Check the dataset page for its licence terms.
- Models: DeiT (Touvron et al., 2021) through the `timm` library. Token pruning follows ideas from EViT
  (Liang et al., 2022).

## License
[Choose a licence, for example MIT, or remove this section.]