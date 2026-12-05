# Day 7 – Transfer Learning with MobileNetV2

## Objective
Replace the Day-6 CNN with a pretrained MobileNetV2 model and compare its performance on the same classification task.

## Implementation
- Loaded the Fashion Product Images dataset from `Day6/src/data`.
- Used ImageNet-pretrained MobileNetV2 with `include_top=False`.
- Froze the pretrained layers.
- Added a classification head using Global Average Pooling, Dense, Dropout, and Softmax.
- Trained the classification head and evaluated the model.
- Saved the trained model and class names in `src/models/`.

## Model Performance

| Model | Accuracy |
|---|---:|
| Day-6 CNN | 93.21% |
| Day-7 MobileNetV2 | 98.75% |

**Improvement:** +5.54 percentage points.

## Saved Files
- `src/models/retailmind_vision_mobilenetv2.keras`
- `src/models/retailmind_vision_classes.json`

## Outcome
MobileNetV2 achieved **98.75% accuracy**, outperforming the Day-6 CNN by 5.54 percentage points. Transfer learning improved the image classification performance while using a pretrained backbone.
## Day 8 – Grad-CAM Explainability

### Objective
Add explainability to the Day-7 MobileNetV2 product classifier using Grad-CAM (Gradient-weighted Class Activation Mapping).

### Implementation
- Reused the trained Day-7 MobileNetV2 model without retraining.
- Loaded product images from the Day-6 dataset.
- Used GradientTape to calculate gradients of the predicted class.
- Generated Grad-CAM heatmaps using the last convolutional layer (`out_relu`).
- Applied ReLU and normalization to create heatmaps.
- Used Matplotlib to overlay heatmaps on original product images.
- Visualized predictions and highlighted image regions for multiple product images.

### Output
- Original product image.
- Standalone Grad-CAM heatmap.
- Heatmap overlay showing important image regions.
- Predicted product category and confidence score.

### Outcome
Successfully added visual explainability to the RetailMind product classifier. Grad-CAM helps understand which image regions contribute to the model's predictions.

### Scope
This increment completes Phase 2: **Explainable Product Classification**.

Image segmentation and background removal remain conceptual topics and are not implemented in this increment.