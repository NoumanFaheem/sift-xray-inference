# Region-aware SIFT Chest X-ray Demo

## 1. Add your trained model
Copy these two files from your training/export output into `models/`:
- `sift_inference_model.joblib`
- `model_metadata.json`

The model artifact should contain the trained classifiers and the 100 visual-word centres. The app does not need the NIH dataset, training images, cached images, or training masks.

## 2. Run locally on Windows
Open Command Prompt in this folder and run:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

If `py` is not recognized, use `python` instead.

## 3. Deployment
Push this folder to a GitHub repository and deploy it with Streamlit Community Cloud. Add the two model files under `models/`.

## Notes
- The first inference may download/load pretrained PSPNet weights through TorchXRayVision and can take time.
- SIFT feature vector has 6 × 100 = 600 values.
- SVM decision scores are not probabilities.
- This is a research demonstration, not a clinical diagnostic system.
