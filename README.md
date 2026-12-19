# OsteoXAI

**Explainable Three-Class Bone X-ray Image Classification Research Prototype**

OsteoXAI is a deep learning-based research prototype developed to classify bone X-ray images into three categories: **Normal, Benign, and Malignant**. It integrates transfer learning, fine-tuning, and Grad-CAM-based explainability.

## Pipeline

1. Upload a bone X-ray image (JPEG/PNG).
2. Convert the image to RGB format.
3. Resize to 224 × 224 pixels using padding.
4. Process the image using the EfficientNetB0 classifier.
5. Display classification scores for all three categories.
6. Generate Grad-CAM heatmaps to visualize regions contributing to the prediction.

## Model Architecture and Training

- **Architecture:** EfficientNetB0
- **Approach:** ImageNet-based Transfer Learning and Fine-Tuning
- **Input Size:** 224 × 224 × 3
- **Classes:** Normal, Benign, Malignant
- **Explainability:** Grad-CAM

The model was trained using an ImageNet-pretrained EfficientNetB0 backbone, followed by task-specific fine-tuning, achieving **85%+ training accuracy and 82%+ testing accuracy**.

## Explainability

Grad-CAM provides visual interpretations of model predictions by highlighting image regions contributing to the predicted classification.

## Limitations and Disclaimer

OsteoXAI is an experimental research prototype requiring further independent validation. It is developed strictly for **academic and research purposes** and is not intended for clinical diagnosis or medical decision-making.
