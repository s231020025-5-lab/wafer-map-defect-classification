# Trained models

| Model | File | Where |
|---|---|---|
| Deployed model | `best_model.keras` | In this folder |
| Custom CNN | `custom_cnn.keras` | In this folder |
| MobileNetV2 | `mobilenetv2.keras` | In this folder |
| ResNet50 | `resnet50.keras` | _Add a public Google Drive link_ (too large for a normal GitHub upload) |

All models take input of shape `(N, 64, 64, 1)` with values 0, 0.5 or 1 (map value divided by 2) and return 9 class probabilities in the order of `CLASSES` in `src/data.py`.

```python
import keras
model = keras.models.load_model("models/best_model.keras", compile=False)
```
