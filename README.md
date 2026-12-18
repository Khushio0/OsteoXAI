# OsteoXAI

Explainable three-class bone X-ray image classification research prototype.

## Pipeline

1. Upload a JPEG/PNG bone X-ray.
2. Convert to RGB and resize with padding to 224 × 224.
3. Run an ImageNet-pretrained EfficientNetB0 classifier.
4. Display Normal, Benign, or Malignant model scores.
5. Generate Grad-CAM for the predicted class.

## Important: add your trained model

Place the exported Keras model in the repository root with this exact filename:

`osteoxai_best.keras`

The model must be the trained three-class EfficientNetB0 model, with output order:

`[Normal, Benign, Malignant]`

The app assumes the same preprocessing used during training: `tf.image.resize_with_pad(..., 224, 224)` and float pixel values in the 0–255 range. Do **not** divide by 255 if your training pipeline also passed 0–255 values to Keras EfficientNet.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy with Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. Ensure `app.py`, `requirements.txt`, and `osteoxai_best.keras` are in the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select the repository and branch, and set the main file to `app.py`.
5. Deploy and test the public app URL with representative images.

A hosted app is not a permanent clinical service; availability and free-tier limits are controlled by the hosting provider.

## Model evaluation checklist before public demo

- Select the checkpoint using validation macro-F1 and class-wise malignant recall.
- Evaluate the selected checkpoint on the untouched test set only after model selection.
- Report per-class precision, recall, F1, confusion matrix, balanced accuracy, and multiclass ROC-AUC where appropriate.
- Inspect Grad-CAM for shortcuts such as labels, borders, markers, or acquisition artifacts.
- Document dataset source, split strategy, limitations, and class order.

## Safety and research limitations

This is a research prototype, not a medical device. Softmax scores are not automatically calibrated probabilities. The low-score threshold in `app.py` is a provisional UI flag, not a validated uncertainty method. Grad-CAM is an interpretability aid, not proof of clinical reasoning. Do not use this application for diagnosis or treatment decisions.
