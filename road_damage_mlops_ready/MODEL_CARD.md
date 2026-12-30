
# Model Card: Road Damage Classification

## 1. Model Details

- Model name: EfficientNet-B0
- Model type: Image classification
- Framework: PyTorch
- Deployment format: ONNX
- Inference engine: ONNX Runtime
- Input resolution: 224 × 224
- Number of classes: 4

## 2. Intended Use

The model is designed to classify road surface damage from images.

It is intended for:
- Educational and research projects
- Road condition analysis demonstrations
- Supporting preliminary road inspection

It should not be used as the sole basis for road safety or maintenance decisions.

## 3. Dataset

- Dataset: RDD2022
- Region used: India
- Total processed image crops: 7,041
- Training crops: 4,236
- Validation crops: 1,346
- Testing crops: 1,459

Data was split by original image ID to prevent crops from the same source image appearing in different splits.

## 4. Classification Categories

1. Alligator_Crack
2. Longitudinal_Crack
3. Other_Surface_Damage
4. Transverse_Crack

## 5. Evaluation Results

Test set: 1,459 images.

| Metric | Result |
|---|---:|
| Accuracy | 89.72% |
| Macro Precision | 87.12% |
| Macro Recall | 86.11% |
| Macro F1 | 86.51% |

### Per-Class F1 Scores

| Class | F1 Score |
|---|---:|
| Alligator Crack | 88.15% |
| Longitudinal Crack | 87.43% |
| Other Surface Damage | 92.48% |
| Transverse Crack | 77.97% |

## 6. Explainability

Grad-CAM was used to visualise image regions influencing model predictions.

These visualisations provide insight into model behaviour but do not establish that the model has learned the correct causal features.

## 7. Deployment

The model is exported to ONNX and served using:
- FastAPI
- ONNX Runtime
- Docker
- Docker Compose

## 8. Limitations

- Performance may vary across different countries, road surfaces, lighting conditions and cameras.
- The Transverse Crack class has relatively few training examples.
- Predictions may be unreliable for blurry or unfamiliar images.
- Confidence scores do not guarantee prediction correctness.
- The model is a classification system, not a road damage localisation system.

## 9. Monitoring

Evidently was used to demonstrate prediction-label distribution drift with simulated production data.

Further monitoring using real production images and image-feature distributions is recommended.

## 10. Ethical and Safety Considerations

This model is intended as a decision-support research prototype. Human inspection is required before taking road maintenance or safety decisions.
