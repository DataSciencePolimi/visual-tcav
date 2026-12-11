"""
model_wrapper.py
----------------
Wrapper around any PyTorch CNN model, providing a consistent interface
for Visual-TCAV to extract predictions, feature maps, and gradients.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.transforms import functional as image_ops
from torchvision.transforms._presets import ImageClassification
from prettytable import PrettyTable

sys.dont_write_bytecode = True


# Mapping of known torchvision model names to their default weights.
# Used to auto-load labels and preprocessing when no explicit values are given.
_TORCHVISION_WEIGHTS = None


def _get_torchvision_weights():
    """Lazy-load the torchvision weights map to avoid import overhead."""
    global _TORCHVISION_WEIGHTS
    if _TORCHVISION_WEIGHTS is None:
        import torchvision.models as tv
        _TORCHVISION_WEIGHTS = {
            "resnet18":  tv.ResNet18_Weights.DEFAULT,
            "resnet50":  tv.ResNet50_Weights.DEFAULT,
            "resnet101": tv.ResNet101_Weights.DEFAULT,
            "vgg16":     tv.VGG16_Weights.DEFAULT,
            "vgg19":     tv.VGG19_Weights.DEFAULT,
        }
    return _TORCHVISION_WEIGHTS


class _FeatureMapsModel(nn.Module):
    """
    Runs the input through a CNN up to a specific layer and returns
    the feature maps (activations) at that point.

    Parameters
    ----------
    model : nn.Module
        The full CNN model.
    layer_name : str
        Name of the layer to extract feature maps from.
    """

    def __init__(self, model: nn.Module, layer_name: str):
        super().__init__()
        children = list(model.named_children())
        names, modules = zip(*children)

        if layer_name not in names:
            raise ValueError(
                f"Layer '{layer_name}' not found in model. "
                f"Available layers: {list(names)}"
            )

        idx = names.index(layer_name)
        self.layers = nn.Sequential(*modules[: idx + 1])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class _LogitsModel(nn.Module):
    """
    Takes feature maps from a specific layer and runs the remaining
    CNN layers to produce final class scores (logits).

    Used during Integrated Gradients to compute gradients of the class
    score with respect to intermediate feature maps.

    Parameters
    ----------
    model : nn.Module
        The full CNN model.
    layer_name : str
        Name of the layer the feature maps come from.
    """

    def __init__(self, model: nn.Module, layer_name: str):
        super().__init__()
        children = list(model.named_children())
        names, modules = zip(*children)

        if layer_name not in names:
            raise ValueError(
                f"Layer '{layer_name}' not found in model. "
                f"Available layers: {list(names)}"
            )

        idx = names.index(layer_name)
        # Everything after the target layer except avgpool and fc,
        # which are handled separately to support models with different heads
        self.conv_layers = nn.Sequential(*modules[idx + 1: -2])
        self.avg_layer = modules[-2]
        self.fc_layer = modules[-1]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv_layers(x)
        x = self.avg_layer(x)
        x = x.view(x.size(0), -1)  # flatten before the fully connected layer
        x = self.fc_layer(x)
        return x


class TorchModelWrapper:
    """
    Wraps any PyTorch CNN and provides a consistent interface for Visual-TCAV.

    Handles model loading, preprocessing, label management, and exposes
    methods to extract predictions, feature maps, and gradients at any layer.

    Labels and preprocessing are resolved in this order:
    1. Explicit ``labels`` / ``model_preprocess`` parameters (highest priority)
    2. torchvision ``_weights`` attribute on the model object
    3. Auto-lookup by ``model_name`` in the known torchvision weights map
    4. Safe defaults (Identity preprocessing, error for missing labels)

    Parameters
    ----------
    model_name : str
        A name for this model, used for caching and display.
        For known torchvision models (e.g. "resnet50"), labels and
        preprocessing are auto-loaded if not provided explicitly.
    model : nn.Module, optional
        A PyTorch model already loaded in memory.
    model_path : str, optional
        Path to a saved PyTorch model file (.pt or .pth).
    labels : list of str, optional
        List of class names indexed by model output position.
    labels_path : str, optional
        Path to a text file with one class name per line.
    model_preprocess : callable, optional
        Custom preprocessing applied to a resized image tensor. Torchvision
        classification presets instead receive the original RGB image.
    input_size : tuple, optional
        Expected input size as (C, H, W). Default is (3, 224, 224).
    batch_size : int, optional
        Default batch size for processing multiple images. Default: 32.
    positive_class : str, optional
        Label associated with increasing logits in a single-logit binary
        model. Defaults to the second label.
    preprocess_cache_key : str, optional
        Version key for a custom preprocessing function. Increment the key
        when its behavior changes. Custom preprocessing bypasses the cache
        unless a key is supplied.

    Examples
    --------
    >>> import torchvision.models as models
    >>> resnet = models.resnet50(weights='DEFAULT')
    >>> wrapper = TorchModelWrapper(model_name="resnet50", model=resnet)
    >>> wrapper.info()
    """

    def __init__(
        self,
        model_name: str,
        model: nn.Module = None,
        model_path: str = None,
        labels: list = None,
        labels_path: str = None,
        model_preprocess=None,
        input_size: tuple = None,
        batch_size: int = 32,
        *,
        positive_class: str | None = None,
        preprocess_cache_key: str | None = None,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = model_name
        self.batch_size = batch_size
        self.preprocess_cache_key = preprocess_cache_key

        # --- Load model ---
        if model is not None:
            self.model = model
        elif model_path is not None:
            self.model = torch.load(
                model_path, weights_only=False, map_location=self.device
            )
        else:
            raise ValueError(
                "Provide either 'model' (a PyTorch nn.Module) "
                "or 'model_path' (path to a saved model file)."
            )

        self.model.to(self.device)
        # eval() disables dropout and batchnorm updates during inference
        self.model.eval()

        # --- Resolve weights object for auto-loading ---
        # Try three sources in order of priority:
        # 1. model._weights attribute (set by torchvision when loading with weights=)
        # 2. known weights map keyed by model_name
        _weights_obj = None
        if (
            hasattr(self.model, "_weights")
            and self.model._weights is not None
            and hasattr(self.model._weights, "meta")
        ):
            _weights_obj = self.model._weights
        else:
            # Normalize model_name for lookup (e.g. "ResNet50" -> "resnet50")
            _name_normalized = model_name.lower().replace("-", "").replace("_", "")
            _weights_map = _get_torchvision_weights()
            # Try exact match first, then normalized
            if model_name in _weights_map:
                _weights_obj = _weights_map[model_name]
            elif _name_normalized in _weights_map:
                _weights_obj = _weights_map[_name_normalized]

        # --- Load preprocessing ---
        if model_preprocess is not None:
            self.model_preprocess = model_preprocess
        elif _weights_obj is not None and hasattr(_weights_obj, "transforms"):
            self.model_preprocess = _weights_obj.transforms()
        else:
            self.model_preprocess = nn.Identity()

        # --- Infer input size ---
        if input_size is not None:
            self.input_size = input_size
        elif isinstance(self.model_preprocess, ImageClassification):
            crop_size = self.model_preprocess.crop_size
            self.input_size = (3, crop_size[0], crop_size[-1])
        elif _weights_obj is not None and hasattr(_weights_obj, "transforms"):
            dummy = torch.randn(3, 512, 512)
            processed = _weights_obj.transforms()(dummy)
            self.input_size = tuple(processed.shape)
        else:
            self.input_size = (3, 224, 224)

        # --- Load labels ---
        if labels is not None:
            self.labels = list(labels)
        elif labels_path is not None:
            with open(labels_path, "r") as f:
                self.labels = f.read().splitlines()
        elif _weights_obj is not None and "categories" in _weights_obj.meta:
            self.labels = list(_weights_obj.meta["categories"])
        else:
            raise ValueError(
                f"Could not auto-load labels for model '{model_name}'.\n"
                f"Provide either:\n"
                f"  labels=['class1', 'class2', ...]  (list of class names)\n"
                f"  labels_path='path/to/labels.txt'  (text file, one class per line)\n"
                f"For standard torchvision models, pass model_name as one of: "
                f"{list(_get_torchvision_weights().keys())}"
            )

        self.binary_classification = len(self.labels) == 2
        if positive_class is not None and not self.binary_classification:
            raise ValueError("positive_class requires exactly two labels.")
        self.positive_class_index = 1 if positive_class is None else self.label_to_id(positive_class)

    # -----------------------------------------------------------------------
    # Label utilities
    # -----------------------------------------------------------------------

    def id_to_label(self, idx: int) -> str:
        """
        Convert a class index to its human-readable name.

        Parameters
        ----------
        idx : int
            Class index (e.g. 340).

        Returns
        -------
        str
            Class name (e.g. "zebra").
        """
        return self.labels[idx]

    def label_to_id(self, label: str) -> int:
        """
        Convert a class name to its index.

        Parameters
        ----------
        label : str
            Class name (e.g. "zebra").

        Returns
        -------
        int
            Class index (e.g. 340).

        Raises
        ------
        ValueError
            If the label is not found in the model's class list.
        """
        if label not in self.labels:
            raise ValueError(
                f"Label '{label}' not found. "
                f"Check available classes with wrapper.info()."
            )
        return self.labels.index(label)

    # -----------------------------------------------------------------------
    # Model info
    # -----------------------------------------------------------------------

    def info(self) -> PrettyTable:
        """
        Print available layer names for use with Visual-TCAV.

        Deeper layers (closer to the output) capture higher-level concepts
        such as textures and object parts. For ResNet50, 'layer4' is a
        good starting point.

        Returns
        -------
        PrettyTable
            Formatted table with model name, number of classes, and layers.
        """
        layer_names = [
            name for name, module in self.model.named_children()
            if not isinstance(module, (nn.Linear, nn.Flatten))
            and name not in ("avgpool", "fc", "classifier")
        ]

        table = PrettyTable(
            title=f"Model: {self.model_name}",
            field_names=["N. classes", "Layers"],
        )
        for i, name in enumerate(layer_names):
            table.add_row([len(self.labels) if i == 0 else "", name])
        print(table)
        return table

    # -----------------------------------------------------------------------
    # Predictions
    # -----------------------------------------------------------------------

    def get_predictions(self, data, *, output_device="cpu") -> torch.Tensor:
        """
        Run one or more images through the model and return class probabilities.

        Parameters
        ----------
        data : torch.Tensor or DataLoader
            An image batch of shape [N, C, H, W], or a DataLoader.
        output_device : str or torch.device
            Destination for the probabilities. Defaults to CPU.

        Returns
        -------
        torch.Tensor
            Class probabilities of shape [N, num_classes].
        """
        with torch.no_grad():
            if isinstance(data, DataLoader):
                return torch.cat([
                    self._predict_probabilities(images).to(output_device)
                    for images, _ in data
                ])
            return self._predict_probabilities(data).to(output_device)

    def is_single_logit_binary(self, logits: torch.Tensor) -> bool:
        return self.binary_classification and logits.shape[1] == 1

    def _predict_probabilities(self, images: torch.Tensor) -> torch.Tensor:
        logits = self.model(images.to(self.device, non_blocking=True))
        if logits.ndim == 1:
            logits = logits.unsqueeze(1)
        if self.is_single_logit_binary(logits):
            positive = logits.sigmoid()
            probabilities = torch.cat((1 - positive, positive), dim=1)
            return probabilities if self.positive_class_index == 1 else probabilities.flip((1,))
        return logits.softmax(dim=1)

    # -----------------------------------------------------------------------
    # Feature maps
    # -----------------------------------------------------------------------

    def get_feature_maps(self, imgs: torch.Tensor, layer_name: str) -> torch.Tensor:
        """
        Extract feature maps at a specific layer.

        Parameters
        ----------
        imgs : torch.Tensor
            Input images of shape [batch, C, H, W].
        layer_name : str
            Name of the layer to extract from (e.g. 'layer4').

        Returns
        -------
        torch.Tensor
            Feature maps of shape [batch, channels, H, W].
        """
        imgs = imgs.to(self.device, non_blocking=True)
        f_model = _FeatureMapsModel(self.model, layer_name).to(self.device)
        with torch.no_grad():
            return f_model(imgs)

    def get_feature_maps_for_concept(
        self, concept_path: str, layer_name: str
    ) -> torch.Tensor:
        """
        Load all images from a concept folder and extract their feature maps.

        Parameters
        ----------
        concept_path : str
            Path to the concept folder (ImageFolder format).
        layer_name : str
            Name of the layer to extract from.

        Returns
        -------
        torch.Tensor
            Feature maps of shape [N, channels, H, W].
        """
        batches = [
            features.cpu()
            for features in self.iter_feature_maps_for_concept(concept_path, layer_name)
        ]
        return torch.cat(batches)

    def iter_feature_maps_for_concept(
        self, concept_path: str, layer_name: str, *, max_examples: int | None = None
    ):
        """Yield one concept image batch of feature maps on the model device."""
        for images, _ in self._get_images_for_concept(concept_path, max_examples=max_examples):
            yield self.get_feature_maps(images, layer_name)

    # -----------------------------------------------------------------------
    # Logits
    # -----------------------------------------------------------------------

    def get_logits(
        self, feature_maps: torch.Tensor, layer_name: str
    ) -> torch.Tensor:
        """
        Run the second half of the CNN from a specific layer to the output.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Feature maps from a specific layer. Shape: [batch, C, H, W].
        layer_name : str
            Name of the layer the feature maps came from.

        Returns
        -------
        torch.Tensor
            Logits (raw class scores) of shape [batch, num_classes].
        """
        if feature_maps.dim() == 3:
            feature_maps = feature_maps.unsqueeze(0)
        l_model = _LogitsModel(self.model, layer_name).to(self.device)
        logits = l_model(feature_maps)
        return logits.unsqueeze(1) if logits.ndim == 1 else logits

    # -----------------------------------------------------------------------
    # Gradients
    # -----------------------------------------------------------------------

    def get_gradient_of_score(
        self,
        feature_maps: torch.Tensor,
        layer_name: str,
        target_class_index: int | torch.Tensor,
        *,
        output_device="cpu",
    ) -> torch.Tensor:
        """
        Compute the gradient of the target class score w.r.t. feature maps.

        Core computation for Integrated Gradients: measures how much each
        feature map value influences the target class prediction.
        Processed in batches to avoid memory issues.

        Parameters
        ----------
        feature_maps : torch.Tensor
            Interpolated feature maps. Shape: [steps, C, H, W].
        layer_name : str
            Name of the layer the feature maps came from.
        target_class_index : int or torch.Tensor
            A single target class or one class index per feature map.
        output_device : str or torch.device
            Destination for the gradients. Defaults to CPU.

        Returns
        -------
        torch.Tensor
            Gradients of shape [steps, C, H, W].
        """
        gradients = []
        with torch.enable_grad():
            for start in range(0, len(feature_maps), self.batch_size):
                stop = start + self.batch_size
                inputs = feature_maps[start:stop].detach().to(self.device)
                inputs.requires_grad_(True)
                logits = self.get_logits(inputs, layer_name)
                if isinstance(target_class_index, torch.Tensor):
                    indices = target_class_index[start:stop].to(logits.device)
                    scores = logits.gather(1, indices.reshape(-1, 1))
                else:
                    scores = logits[:, target_class_index]
                gradient, = torch.autograd.grad(scores.sum(), inputs)
                gradients.append(gradient.to(output_device))
        return gradients[0] if len(gradients) == 1 else torch.cat(gradients)

    # -----------------------------------------------------------------------
    # Image loading
    # -----------------------------------------------------------------------

    def prepare_display_image(self, image: Image.Image) -> Image.Image:
        """Apply the resize and crop used to align the displayed image."""
        preset = self.model_preprocess
        if isinstance(preset, ImageClassification):
            image = image_ops.resize(image, preset.resize_size, interpolation=preset.interpolation)
            return image_ops.center_crop(image, preset.crop_size)
        return image_ops.resize(image, self.input_size[-2:])

    def preprocess_image(self, image: Image.Image) -> torch.Tensor:
        """Transform an RGB image into the tensor consumed by the model."""
        if isinstance(self.model_preprocess, ImageClassification):
            return self.model_preprocess(image)
        return self.model_preprocess(image_ops.to_tensor(self.prepare_display_image(image)))

    def preprocessing_signature(self) -> tuple | None:
        """Identify deterministic preprocessing settings for feature caches."""
        preset = self.model_preprocess
        if type(preset) is ImageClassification:
            return (
                "torchvision", preset.resize_size, preset.crop_size,
                preset.mean, preset.std, str(preset.interpolation),
                getattr(preset, "antialias", None),
            )
        if type(preset) is nn.Identity:
            return ("resize", self.input_size)
        if self.preprocess_cache_key is not None:
            return ("custom", self.input_size, self.preprocess_cache_key)
        return None

    def _get_image_folder(
        self, concept_path: str, preprocess: bool = True
    ) -> datasets.ImageFolder:
        """
        Load images from a folder using torchvision ImageFolder.

        Expects the structure: concept_path/any_subfolder/image_files

        Parameters
        ----------
        concept_path : str
            Path to the concept folder.
        preprocess : bool
            Whether to apply model preprocessing. Default True.

        Returns
        -------
        datasets.ImageFolder
            Dataset ready to be wrapped in a DataLoader.
        """
        transform = self.preprocess_image if preprocess else transforms.Compose([
            self.prepare_display_image, image_ops.to_tensor,
        ])

        return datasets.ImageFolder(root=concept_path, transform=transform)

    def _select_concept_images(self, concept_path: str, max_examples: int | None) -> Subset:
        dataset = self._get_image_folder(concept_path)
        indices = range(len(dataset))
        if max_examples is not None and max_examples < len(dataset):
            indices = sorted(indices, key=lambda index: dataset.samples[index][0])[:max_examples]
        return Subset(dataset, indices)

    def concept_image_paths(self, concept_path: str, max_examples: int) -> list[str]:
        """Return the paths in the same order used by feature extraction."""
        selection = self._select_concept_images(concept_path, max_examples)
        return [selection.dataset.samples[index][0] for index in selection.indices]

    def _get_images_for_concept(
        self, concept_path: str, *, max_examples: int | None = None
    ) -> DataLoader:
        """
        Load concept images and return them as a DataLoader.

        Parameters
        ----------
        concept_path : str
            Path to the concept folder (ImageFolder format).
        max_examples : int, optional
            Load at most this many images, selected in sorted path order.

        Returns
        -------
        DataLoader
            Yields batches of preprocessed images.
        """
        image_set = self._select_concept_images(concept_path, max_examples)
        # num_workers=0 required for Windows compatibility
        return DataLoader(
            image_set, batch_size=self.batch_size, shuffle=False, num_workers=0,
            pin_memory=self.device.type == "cuda",
        )
