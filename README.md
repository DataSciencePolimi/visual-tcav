# visual-tcav

[![Python](https://img.shields.io/badge/python-%3E%3D3.10-blue)](#requirements)
[![PyTorch](https://img.shields.io/badge/PyTorch-%3E%3D2.0-orange)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A PyTorch package for concept-based attribution and saliency maps in Explainable AI.

Given a test image and a human-understandable concept (e.g. *"stripes"*), **visual-tcav** produces:
- A **concept map** — a heatmap showing *where* a CNN detected that concept in the image
- An **attribution score** — measuring *how much* the concept influenced the model's prediction

> Antonio De Santis\*, Riccardo Campi\*, Matteo Bianchi, Marco Brambilla, *Visual-TCAV: Concept-based Attribution and Saliency Maps for Post-hoc Explainability in Image Classification*, **Transactions on Machine Learning Research (TMLR), 2026**. [OpenReview](https://openreview.net/forum?id=SLh00W5rhu)
>
> \*equal contribution

---

## Installation

**From source**:
```bash
git clone https://github.com/DataSciencePolimi/visual-tcav.git
cd visual-tcav
pip install -e .
```

**Run from the checkout**:
```bash
git clone https://github.com/DataSciencePolimi/visual-tcav.git
cd visual-tcav
pip install -r requirements.txt
```

From the checkout, use `python -m visual_tcav` to run the CLI.

---

## Requirements

- Python >= 3.10
- PyTorch >= 2.0.0
- torchvision >= 0.15.0

---

## Quick start

```python
from visual_tcav import available_layers, LocalVisualTCAV

# Step 1 — inspect available layers before configuring
available_layers("resnet50")

# Step 2 — instantiate with full configuration
tcav = LocalVisualTCAV(
    model="resnet50",
    test_image_path="./data/test_images/zebra.jpg",
    concept_names=["striped", "dotted"],
    concept_base_dir="./data/concept_images",
    random_dir="./data/concept_images/random",
    layer_names=["layer1", "layer2", "layer3", "layer4"],
    cache_dir="./.cache",
)

# Step 3 — explain and visualize
tcav.explain()
tcav.plot()
```

---

## Concept image folder structure

```
data/
├── concept_images/
│   ├── striped/striped_01/   ← concept images
│   ├── dotted/dotted_01/     ← concept images
│   └── random/random_01/     ← random reference images
└── test_images/
    ├── zebra.jpg              ← local input
    └── zebra/                 ← global input images
```

Paths are configurable. Each concept folder and the random reference folder
must contain at least one image subfolder, as required by torchvision's
`ImageFolder`.

---

## Key features

| Feature | Usage |
|---|---|
| Inspect layers before instantiating | `available_layers("resnet50")` |
| Load model from string | `LocalVisualTCAV(model="resnet50", ...)` |
| Load model from nn.Module | `LocalVisualTCAV(model=my_model, model_name="resnet50", ...)` |
| Skip explicit predict() | `explain()` calls it automatically |
| Use cache (default) | `tcav.explain()` |
| Force full recompute | `tcav.explain(force_recompute=True)` |
| Clear cache | `tcav.clear_cache()` |
| Disable cache entirely | `LocalVisualTCAV(..., cache_dir=None)` |
| Analyze multiple layers | `layer_names=["layer2", "layer3", "layer4"]` |
| Limit concept and random images per folder | `max_examples=100` |
| Custom CAV function | `LocalVisualTCAV(cav_fn=my_function, ...)` |
| Global explanation | `GlobalVisualTCAV(test_images_dir=..., target_class="zebra", ...)` |
| Save figures | `plot(save_path="./output.png")` |
| Command-line interface | `visual-tcav local --model resnet50 --image ...` |

---

## GlobalVisualTCAV

Fixed-class analysis is the default. Supply a target class to score that
class across all test images.

```python
from visual_tcav import GlobalVisualTCAV

tcav = GlobalVisualTCAV(
    model="resnet50",
    test_images_dir="./data/test_images/zebra",
    concept_names=["striped", "dotted"],
    concept_base_dir="./data/concept_images",
    random_dir="./data/concept_images/random",
    layer_names=["layer4"],
    target_class="zebra",
    max_test_images=50,
)

tcav.explain()
tcav.statsInfo()
tcav.plot()
```

For ranked analysis, pass `mode="ranked"` and omit `target_class`.
The statistics table groups scores by prediction rank across images.

---

## Custom CAV function

Activation and CAV caches are keyed by model weights, preprocessing, and
the selected image files. Custom CAV functions only write CAV entries when
you supply a unique `cav_cache_key`. For custom model preprocessing, set
`preprocess_cache_key` on the model wrapper to enable caching. Update these
keys when the corresponding function changes.

Replace the default centroid difference method with any custom function:

```python
from visual_tcav import LocalVisualTCAV, Cav
import torch

def normalized_cav(concept_features, random_features):
    direction = (
        torch.mean(concept_features, dim=0)
        - torch.mean(random_features, dim=0)
    )
    return Cav(direction=direction / (torch.norm(direction) + 1e-10))

tcav = LocalVisualTCAV(
    model="resnet50",
    test_image_path="./data/test_images/zebra.jpg",
    concept_names=["striped", "dotted"],
    concept_base_dir="./data/concept_images",
    layer_names=["layer4"],
    cav_fn=normalized_cav,
    cache_dir=None,
)
tcav.explain()
tcav.plot()
```

---

## Command-line interface

```bash
# Inspect available layers
visual-tcav info --model resnet50

# Local explanation
visual-tcav local \
    --model resnet50 \
    --image ./data/test_images/zebra.jpg \
    --concepts striped --concepts dotted \
    --concept-dir ./data/concept_images \
    --layers layer4 \
    --output ./results

# Global explanation
visual-tcav global \
    --model resnet50 \
    --images-dir ./data/test_images/zebra \
    --target-class zebra \
    --concepts striped --concepts dotted \
    --concept-dir ./data/concept_images \
    --layers layer4 \
    --output ./results
```

Run these commands from the repository root. Add `--no-cache` to disable
cache reads and writes. For ranked global analysis, replace
`--target-class zebra` with `--mode ranked`. The global command saves the
statistics table alongside the figure.

---

## Demo notebooks

Both demos use pretrained models and DTD images to show a multi-concept
local explanation and a fixed-class global analysis.

- [ResNet-50](demo_resnet50.ipynb)
- [VGG16](demo_vgg16.ipynb)

---

## Acknowledgments

The current package refactoring, documentation, and command-line interface were developed as part of:
> Cavallini, S., *Visual-TCAV: Concept-based Attribution and Saliency Maps for Explainable AI in PyTorch*, Master's Thesis, Politecnico di Milano, 2026.

---

## Citation

If you use this package in your research, please cite:

```bibtex
@article{visualtcav2026,
    title={Visual-{TCAV}: Concept-based Attribution and Saliency Maps for Post-hoc Explainability in Image Classification},
    author={Antonio {De Santis} and Riccardo Campi and Matteo Bianchi and Marco Brambilla},
    journal={Transactions on Machine Learning Research},
    issn={2835-8856},
    year={2026},
    url={https://openreview.net/forum?id=SLh00W5rhu},
    note={Antonio De Santis and Riccardo Campi contributed equally}
}
```

---

## License

This project is licensed under the MIT License — see the
[LICENSE](LICENSE) file for details.
