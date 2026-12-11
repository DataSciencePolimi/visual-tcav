"""
visual_tcav.py
--------------
Base class for Visual-TCAV. Contains all shared logic for computing
CAVs, integrated gradients, concept maps, and attribution scores.

Both LocalVisualTCAV and GlobalVisualTCAV inherit from this class.
"""

import hashlib
import json
import operator
import os
import sys
import shutil
import tempfile
import torch
import torch.nn as nn
import torch.nn.functional as F
from joblib import dump, load
from typing import Callable, Optional

from .utils import (
    Cav,
    ConceptLayer,
    Prediction,
    Predictions,
    contraharmonic_mean,
    nth_highest_index,
)

sys.dont_write_bytecode = True


def _cache_digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()


def _write_cache(value, path: str) -> None:
    with tempfile.TemporaryDirectory(dir=os.path.dirname(path)) as temporary_dir:
        temporary_path = os.path.join(temporary_dir, "entry.joblib")
        dump(value, temporary_path)
        os.replace(temporary_path, path)


# Supported torchvision models for string-based loading
_SUPPORTED_MODELS = {
    "resnet18":  ("torchvision.models", "resnet18",  "ResNet18_Weights"),
    "resnet50":  ("torchvision.models", "resnet50",  "ResNet50_Weights"),
    "resnet101": ("torchvision.models", "resnet101", "ResNet101_Weights"),
    "vgg16":     ("torchvision.models", "vgg16",     "VGG16_Weights"),
    "vgg19":     ("torchvision.models", "vgg19",     "VGG19_Weights"),
}


def available_layers(model, model_name: str = None) -> None:
    """
    Print the available CNN layers for a model.

    Use this utility function before instantiating LocalVisualTCAV or
    GlobalVisualTCAV to decide which layers to analyze. Deeper layers
    (closer to the output) capture higher-level concepts.

    Parameters
    ----------
    model : str or nn.Module
        Model name string (e.g. "resnet50") or a PyTorch model object.
    model_name : str, optional
        Display name for the model. Required when passing an nn.Module
        of a known torchvision model to enable label auto-loading
        (e.g. model_name="resnet50").

    Examples
    --------
    >>> from visual_tcav import available_layers
    >>>
    >>> # From a model name string
    >>> available_layers("resnet50")
    +----------------------------+
    |       Model: resnet50      |
    +------------+---------------+
    | N. classes |    Layers     |
    +------------+---------------+
    |    1000    |    layer1     |
    |            |    layer2     |
    |            |    layer3     |
    |            |    layer4     |
    +------------+---------------+
    >>>
    >>> # From an nn.Module
    >>> import torchvision.models as models
    >>> my_resnet = models.resnet50(weights='DEFAULT')
    >>> available_layers(my_resnet, model_name="resnet50")
    """
    from prettytable import PrettyTable

    if isinstance(model, str):
        # String path — full wrapper with labels available
        wrapper = _build_wrapper(model, model_name=model_name)
        wrapper.info()
        return

    if isinstance(model, nn.Module):
        # Try full wrapper first (labels available for known models)
        try:
            wrapper = _build_wrapper(model, model_name=model_name)
            wrapper.info()
        except ValueError:
            # Unknown model — show layer names only, no labels needed
            name = model_name or model.__class__.__name__
            layer_names = [
                n for n, m in model.named_children()
                if not isinstance(m, (nn.Linear, nn.Flatten))
                and n not in ("avgpool", "fc", "classifier")
            ]
            table = PrettyTable(
                title=f"Model: {name}",
                field_names=["Layers"],
            )
            for layer in layer_names:
                table.add_row([layer])
            print(table)
        return

    raise ValueError(
        "model must be a string (e.g. 'resnet50') or a PyTorch nn.Module."
    )


def _build_wrapper(model, model_name):
    """
    Build a TorchModelWrapper from a model string or nn.Module.

    Parameters
    ----------
    model : str or nn.Module
        Model name string (e.g. "resnet50") or PyTorch model object.
    model_name : str or None
        Optional display name. Inferred from model string if not given.

    Returns
    -------
    TorchModelWrapper
        Ready-to-use wrapper with labels and preprocessing resolved.
    """
    import torchvision.models as tv
    from .model_wrapper import TorchModelWrapper

    if isinstance(model, str):
        name = model.lower()
        if name not in _SUPPORTED_MODELS:
            raise ValueError(
                f"Model '{model}' not supported for string loading.\n"
                f"Supported: {list(_SUPPORTED_MODELS.keys())}.\n"
                f"For other models, pass an nn.Module directly."
            )
        fn_name, weights_cls = _SUPPORTED_MODELS[name][1], _SUPPORTED_MODELS[name][2]
        fn = getattr(tv, fn_name)
        weights = getattr(tv, weights_cls).DEFAULT
        loaded_model = fn(weights=weights)
        return TorchModelWrapper(
            model_name=model_name or name,
            model=loaded_model,
            labels=list(weights.meta["categories"]),
            model_preprocess=weights.transforms(),
        )

    if isinstance(model, nn.Module):
        _weights_obj = None

        if (
            hasattr(model, "_weights")
            and model._weights is not None
            and hasattr(model._weights, "meta")
            and "categories" in model._weights.meta
        ):
            _weights_obj = model._weights

        if _weights_obj is None and model_name is not None:
            _name = model_name.lower()
            if _name in _SUPPORTED_MODELS:
                weights_cls = _SUPPORTED_MODELS[_name][2]
                _weights_obj = getattr(tv, weights_cls).DEFAULT

        if _weights_obj is not None:
            return TorchModelWrapper(
                model_name=model_name or "model",
                model=model,
                labels=list(_weights_obj.meta["categories"]),
                model_preprocess=_weights_obj.transforms(),
            )
        else:
            raise ValueError(
                f"Could not auto-load labels for this model.\n"
                f"For standard torchvision models, pass model_name as one of: "
                f"{list(_SUPPORTED_MODELS.keys())}.\n"
                f"For custom models, use TorchModelWrapper directly:\n"
                f"  wrapper = TorchModelWrapper(model_name='my_model', "
                f"model=my_model, labels=[...])\n"
                f"  tcav = LocalVisualTCAV(model_wrapper=wrapper, ...)"
            )

    raise ValueError(
        "Provide either:\n"
        "  model='resnet50'       (string — auto-loaded)\n"
        "  model=my_pytorch_model (nn.Module — wrapped automatically)\n"
        "  model_wrapper=wrapper  (TorchModelWrapper — advanced use)"
    )


class VisualTCAV:
    """
    Base class for Visual-TCAV.

    Implements the core pipeline shared by LocalVisualTCAV and GlobalVisualTCAV.
    Not meant to be used directly — use LocalVisualTCAV or GlobalVisualTCAV.

    Before instantiating, use the standalone utility to inspect available layers:

    .. code-block:: python

        from visual_tcav import available_layers
        available_layers("resnet50")

    The model is provided via one of two standard interfaces:

    **String** — auto-loads the model with default ImageNet weights:

    .. code-block:: python

        tcav = LocalVisualTCAV(model="resnet50", ...)

    **nn.Module** — use your own model (fine-tuned, custom weights, etc.):

    .. code-block:: python

        my_model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
        tcav = LocalVisualTCAV(model=my_model, model_name="resnet50", ...)

    Parameters
    ----------
    model : str or nn.Module, optional
        Model name string or PyTorch model object.
    model_name : str, optional
        Display name for the model.
    model_wrapper : TorchModelWrapper, optional
        Pre-built wrapper for advanced use cases.
    n_classes : int, optional
        Number of top predicted classes to explain. Default is 3.
    m_steps : int, optional
        Interpolation steps for Integrated Gradients. Default is 50.
    max_examples : int, optional
        Maximum number of images per concept folder and the random folder.
        Images are selected in sorted path order. Default is 500.
    cache_dir : str, optional
        Directory for caching CAVs and activations. Default is ".cache".
        Set to None to disable caching entirely.
    cav_fn : callable, optional
        Custom CAV computation function. Must accept two tensors of
        shape [N, C] and return a Cav object. If not provided, the
        default centroid difference method is used.
    cav_cache_key : str, optional
        Unique version key for a custom CAV function. Without it, only
        the random activations are eligible for caching.
    """

    def __init__(
        self,
        model=None,
        model_name: str = None,
        model_wrapper=None,
        n_classes: int = 3,
        m_steps: int = 50,
        max_examples: int = 500,
        cache_dir: str = ".cache",
        cav_fn: Optional[Callable] = None,
        *,
        cav_cache_key: str | None = None,
    ):
        max_examples = operator.index(max_examples)
        if max_examples < 1:
            raise ValueError("max_examples must be at least 1.")

        if model_wrapper is not None:
            self.model_wrapper = model_wrapper
        elif model is not None:
            self.model_wrapper = _build_wrapper(model, model_name)
        else:
            raise ValueError(
                "Provide either 'model' (string or nn.Module) "
                "or 'model_wrapper' (TorchModelWrapper)."
            )

        self.n_classes = n_classes
        self.m_steps = m_steps
        self.max_examples = max_examples
        self.cache_dir = cache_dir
        self.cav_cache_key = cav_cache_key
        self._random_cache_signature = None
        self._concept_cache_signatures = {}

        self.concept_names = []
        self.concept_dirs = {}
        self.layer_names = []
        self.random_dir = None
        self.target_classes = []

        # Main storage: computations[layer_name][concept_name] = ConceptLayer
        self.computations = {}

        # Keep the current layer's random image batches for the emblem pass.
        self._random_feature_maps = {}
        self._emblem_chunk_size = 32
        # Bound retained spatial maps per folder; pooled activations stay small.
        self._feature_map_gpu_budget = 64 * 1024**2

        self.device = self.model_wrapper.device

        # Use provided CAV function or fall back to centroid difference default
        self.cav_fn = cav_fn if cav_fn is not None else self._default_cav_fn

        if self.cache_dir is not None:
            os.makedirs(self.cache_dir, exist_ok=True)

    # -----------------------------------------------------------------------
    # Cache management
    # -----------------------------------------------------------------------

    def _image_cache_signature(self, folder: str) -> str:
        entries = []
        for path in self.model_wrapper.concept_image_paths(folder, self.max_examples):
            digest = hashlib.sha256()
            with open(path, "rb") as image:
                for chunk in iter(lambda: image.read(1024 * 1024), b""):
                    digest.update(chunk)
            entries.append((os.path.relpath(path, folder), digest.hexdigest()))
        return _cache_digest(os.path.realpath(folder), entries)

    def _prepare_cache(self) -> None:
        """Fingerprint the inputs once for the current explanation run."""
        self._random_cache_signature = None
        self._concept_cache_signatures.clear()
        self._random_feature_maps.clear()
        if self.cache_dir is None or self.random_dir is None:
            return

        preprocessing = self.model_wrapper.preprocessing_signature()
        if preprocessing is None:
            return
        model = self.model_wrapper.model
        weights = hashlib.sha256()
        for name, value in model.state_dict().items():
            if (
                not isinstance(value, torch.Tensor) or torch.nn.parameter.is_lazy(value)
                or value.layout != torch.strided or value.is_quantized or value.is_meta
            ):
                return
            weights.update(_cache_digest(name, str(value.dtype), tuple(value.shape)).encode())
            weights.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())

        self._random_cache_signature = _cache_digest(
            self.model_wrapper.model_name, type(model).__module__, type(model).__qualname__,
            repr(model), weights.hexdigest(), preprocessing, self.max_examples,
            self._image_cache_signature(self.random_dir),
        )
        if self.cav_fn == self._default_cav_fn:
            method = ("centroid",)
        elif self.cav_cache_key is not None:
            method = ("custom", self.cav_cache_key)
        else:
            return
        self._concept_cache_signatures = {
            concept: _cache_digest(
                self._random_cache_signature, method, self._image_cache_signature(self.concept_dirs[concept])
            )
            for concept in self.concept_names
        }

    def clear_cache(self) -> None:
        """
        Delete all cached CAVs and random activations.

        Cached files are stored in ``cache_dir`` and keyed by their inputs.
        Use this method to force full recomputation on
        the next call to explain(), or to free disk space.

        Uses ``shutil.rmtree`` to remove the cache directory and recreates
        it empty.

        Examples
        --------
        >>> tcav.clear_cache()
        Cache cleared: .cache
        """
        if self.cache_dir is None:
            print("Caching is disabled (cache_dir=None). Nothing to clear.")
            return
        if os.path.exists(self.cache_dir):
            shutil.rmtree(self.cache_dir)
            os.makedirs(self.cache_dir, exist_ok=True)
            print(f"Cache cleared: {self.cache_dir}")
        else:
            print(f"Cache directory does not exist: {self.cache_dir}")

    # -----------------------------------------------------------------------
    # Internal setup — called by subclass constructors only
    # -----------------------------------------------------------------------

    def _setup_concepts(
        self,
        concept_names: list,
        concept_dirs: dict = None,
        concept_base_dir: str = None,
        random_dir: str = None,
    ) -> None:
        """
        Configure concepts. Called internally by the constructor.

        Parameters
        ----------
        concept_names : list of str
            Names of the concepts (e.g. ["striped", "dotted"]).
        concept_dirs : dict, optional
            Explicit mapping of concept name to image folder path.
            Takes priority over concept_base_dir.
        concept_base_dir : str, optional
            Base folder containing one subfolder per concept.
        random_dir : str, optional
            Folder containing random images (reference distribution).

        Raises
        ------
        ValueError
            If neither concept_dirs nor concept_base_dir is provided,
            or if any concept folder does not exist.
        """
        if concept_dirs is not None:
            self.concept_dirs = concept_dirs
        elif concept_base_dir is not None:
            self.concept_dirs = {
                name: os.path.join(concept_base_dir, name)
                for name in concept_names
            }
        else:
            raise ValueError(
                "Provide either 'concept_dirs' (explicit path per concept) "
                "or 'concept_base_dir' (folder containing one subfolder per concept)."
            )

        for name, path in self.concept_dirs.items():
            if not os.path.exists(path):
                raise ValueError(
                    f"Concept folder for '{name}' not found at: {path}"
                )

        self.concept_names = concept_names

        if random_dir is not None:
            self.random_dir = random_dir
        elif concept_base_dir is not None:
            self.random_dir = os.path.join(concept_base_dir, "random")

        if self.random_dir and not os.path.exists(self.random_dir):
            raise ValueError(
                f"Random images folder not found at: {self.random_dir}\n"
                f"Pass random_dir explicitly or create a 'random' subfolder "
                f"inside concept_base_dir."
            )

        print(f"Concepts set: {self.concept_names}")

    def _setup_layers(self, layer_names: list) -> None:
        """
        Configure layers. Called internally by the constructor.

        Parameters
        ----------
        layer_names : list of str
            Layer names (e.g. ["layer3", "layer4"]).

        Raises
        ------
        ValueError
            If no layer names are provided.
        """
        if not layer_names:
            raise ValueError(
                "Provide at least one layer name.\n"
                "Use available_layers(model) to see valid layer names."
            )
        self.layer_names = layer_names
        self.computations = {
            layer: {concept: ConceptLayer() for concept in self.concept_names}
            for layer in self.layer_names
        }
        print(f"Layers set: {self.layer_names}")

    # -----------------------------------------------------------------------
    # CAV computation
    # -----------------------------------------------------------------------

    def _compute_random_activations(
        self, layer_name: str, force_recompute: bool = False
    ) -> torch.Tensor:
        """
        Compute (or load) pooled activations of random images at a layer.

        Random images serve as the reference distribution for CAV computation.
        Global Average Pooling reduces [N, C, H, W] to [N, C] so that
        each image is represented as a single vector.

        Parameters
        ----------
        layer_name : str
            Layer to extract activations from.
        force_recompute : bool
            If True, ignores existing cache and recomputes. Default is False.

        Returns
        -------
        torch.Tensor
            Pooled activations of shape [N, C].
        """
        cache_path = (
            os.path.join(
                self.cache_dir,
                f"random_v3_{_cache_digest(self._random_cache_signature, layer_name)}.joblib"
            )
            if self.cache_dir is not None and self._random_cache_signature is not None else None
        )

        if cache_path and not force_recompute and os.path.exists(cache_path):
            print(f"  Loading random activations from cache.")
            pooled = load(cache_path)
            return pooled.to(self.device) if self.cav_fn == self._default_cav_fn else pooled

        if self.random_dir is None:
            raise ValueError(
                "random_dir not set. Pass it to the constructor:\n"
                "  LocalVisualTCAV(..., random_dir='./path/to/random/', ...)"
            )

        print(f"  Computing random activations at '{layer_name}'...")

        pooled, feature_maps = self._extract_concept_features(
            self.random_dir, layer_name
        )
        self._random_feature_maps.clear()
        self._random_feature_maps[layer_name] = feature_maps

        if cache_path:
            _write_cache(pooled.cpu(), cache_path)

        return pooled if self.cav_fn == self._default_cav_fn else pooled.cpu()

    def _extract_concept_features(
        self, concept_dir: str, layer_name: str
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """Pool each batch on the model device and retain maps for projection."""
        pooled_batches = []
        feature_batches = []
        gpu_bytes = 0
        pinned_bytes = 0
        for features in self.model_wrapper.iter_feature_maps_for_concept(
            concept_dir, layer_name, max_examples=self.max_examples
        ):
            pooled_batches.append(F.adaptive_avg_pool2d(features, (1, 1)).flatten(1))
            batch_bytes = features.numel() * features.element_size()
            if features.is_cuda and gpu_bytes + batch_bytes <= self._feature_map_gpu_budget:
                feature_batches.append(features)
                gpu_bytes += batch_bytes
            elif features.is_cuda and pinned_bytes + batch_bytes <= self._feature_map_gpu_budget:
                # The projection reads these buffers on the same CUDA stream.
                host_buffer = torch.empty_like(features, device="cpu", pin_memory=True)
                host_buffer.copy_(features, non_blocking=True)
                feature_batches.append(host_buffer)
                pinned_bytes += batch_bytes
            else:
                feature_batches.append(features.cpu())
        return torch.cat(pooled_batches), feature_batches

    def _get_random_feature_maps(self, layer_name: str) -> list[torch.Tensor]:
        """
        Return the spatial feature maps of the random images in batches.

        Uses the maps kept in memory by _compute_random_activations() when
        available; otherwise (pooled activations were loaded from cache)
        runs one extra forward pass over the random folder.
        """
        if layer_name not in self._random_feature_maps:
            if self.random_dir is None:
                raise ValueError(
                    "random_dir not set. Pass it to the constructor:\n"
                    "  LocalVisualTCAV(..., random_dir='./path/to/random/', ...)"
                )
            self._random_feature_maps.clear()
            _, feature_maps = self._extract_concept_features(self.random_dir, layer_name)
            self._random_feature_maps[layer_name] = feature_maps
        return self._random_feature_maps[layer_name]

    def _release_random_feature_maps(self, layer_name: str) -> None:
        """
        Free the full random feature maps of a layer once its CAVs are done.

        Called by the explainers at the end of each layer. The pooled
        activations (and the cache on disk) are not affected.
        """
        self._random_feature_maps.pop(layer_name, None)

    def _default_cav_fn(
        self,
        concept_features: torch.Tensor,
        random_features: torch.Tensor,
    ) -> Cav:
        """
        Default CAV computation using centroid difference.

        Computes the direction as the difference between the mean concept
        activation (concept centroid) and the mean random image activation
        (random centroid), as described in the Visual-TCAV paper.

        Parameters
        ----------
        concept_features : torch.Tensor
            Pooled concept image activations. Shape: [N, C].
        random_features : torch.Tensor
            Pooled random image activations. Shape: [N, C].

        Returns
        -------
        Cav
            CAV with direction and centroids set. The concept emblem is
            not computed here: it needs the full spatial feature maps and
            is filled in by _compute_cavs() (see _compute_emblem).
        """
        concept_centroid = torch.mean(concept_features, dim=0)
        random_centroid = torch.mean(random_features, dim=0)

        # Direction points from random toward concept in feature space
        direction = concept_centroid - random_centroid

        return Cav(
            concept_centroid=concept_centroid,
            negative_centroid=random_centroid,
            direction=direction,
            concept_emblem=None,
        )

    def _compute_emblem(
        self,
        direction: torch.Tensor,
        concept_feature_maps: list[torch.Tensor],
        random_feature_maps: list[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute the concept emblem used to normalize concept maps.

        Follows the reference implementation: every concept (and random)
        image is projected on the CAV direction to obtain its raw concept
        map, the map is rectified and summarized by its contraharmonic
        mean over space, and the median over images is taken. The result
        is the pair (positive emblem, negative emblem): the typical map
        magnitude when the concept is present and when it is absent.

        Parameters
        ----------
        direction : torch.Tensor
            CAV direction. Shape: [C].
        concept_feature_maps : list[torch.Tensor]
            Spatial feature-map batches of the concept images.
        random_feature_maps : list[torch.Tensor]
            Spatial feature-map batches of the random images.

        Returns
        -------
        torch.Tensor
            Tensor of shape [2]: (positive_emblem, negative_emblem).
        """
        device = direction.device
        d = direction.view(1, -1, 1, 1)

        def _emblems(feature_batches: list[torch.Tensor]) -> torch.Tensor:
            # Images are projected in chunks: the projected maps of a few
            # hundred images at an early layer would otherwise need
            # several GB at once. Each image is independent, so the
            # result is the same as projecting all of them together.
            values = []
            for features in feature_batches:
                for chunk in features.split(self._emblem_chunk_size):
                    chunk = chunk.to(device, non_blocking=True)
                    projected = F.relu((d * chunk).sum(dim=1))
                    values.append(contraharmonic_mean(projected, axis=(1, 2)))
            return torch.cat(values)

        # Match the reference percentile's nearest-sample, ties-to-even rule.
        positive = torch.quantile(_emblems(concept_feature_maps), 0.5, interpolation="nearest")
        negative = torch.quantile(_emblems(random_feature_maps), 0.5, interpolation="nearest")
        return torch.stack([positive, negative]).to(torch.float32)

    def _compute_cavs(
        self,
        layer_name: str,
        concept_name: str,
        random_activations: torch.Tensor,
        force_recompute: bool = False,
    ) -> Cav:
        """
        Compute (or load) the CAV for a concept at a specific layer.

        Handles caching and feature extraction, then delegates the actual
        CAV computation to self.cav_fn (default or user-provided).

        Parameters
        ----------
        layer_name : str
            Layer to compute the CAV at.
        concept_name : str
            Name of the concept (e.g. "striped").
        random_activations : torch.Tensor
            Pre-computed pooled activations of random images. Shape: [N, C].
        force_recompute : bool
            If True, ignores existing cache and recomputes. Default is False.

        Returns
        -------
        Cav
            The computed CAV.
        """
        signature = self._concept_cache_signatures.get(concept_name)
        cache_path = (
            os.path.join(
                self.cache_dir,
                f"cav_v4_{_cache_digest(signature, layer_name)}.joblib"
            )
            if self.cache_dir is not None and signature is not None else None
        )

        if cache_path and not force_recompute and os.path.exists(cache_path):
            cav = load(cache_path)
            if self._has_valid_emblem(cav):
                print(f"  Loading CAV from cache: {concept_name} @ {layer_name}")
                return cav.to(self.device)
            print(f"  Stale CAV cache for {concept_name} @ {layer_name}, recomputing.")

        print(f"  Computing CAV: '{concept_name}' @ '{layer_name}'...")

        pooled_concepts, feature_maps = self._extract_concept_features(
            self.concept_dirs[concept_name], layer_name
        )

        # Custom CAV functions have historically received CPU tensors.
        if self.cav_fn != self._default_cav_fn:
            pooled_concepts = pooled_concepts.cpu()
        cav = self.cav_fn(pooled_concepts, random_activations)

        # The emblem needs the full spatial maps, so it is computed here
        # rather than inside cav_fn. A custom cav_fn may still provide its
        # own (positive, negative) pair, in which case it is kept.
        if not self._has_valid_emblem(cav):
            cav.concept_emblem = self._compute_emblem(
                cav.direction.to(self.device),
                feature_maps,
                self._get_random_feature_maps(layer_name),
            )

        if cache_path:
            _write_cache(cav.cpu(), cache_path)

        return cav.to(self.device)

    @staticmethod
    def _has_valid_emblem(cav: Cav) -> bool:
        """True when the CAV carries a (positive, negative) emblem pair."""
        emblem = getattr(cav, "concept_emblem", None)
        return isinstance(emblem, torch.Tensor) and emblem.numel() == 2

    # -----------------------------------------------------------------------
    # Integrated Gradients
    # -----------------------------------------------------------------------

    def _compute_integrated_gradients(
        self,
        feature_maps: torch.Tensor,
        layer_name: str,
        class_indices: torch.Tensor,
    ) -> torch.Tensor:
        """Integrate one class score per image from a zero baseline."""
        alphas = torch.linspace(0, 1, self.m_steps + 1, device=feature_maps.device)
        weights = torch.ones_like(alphas)
        weights[0] = weights[-1] = 0.5
        steps_per_batch = max(1, self.model_wrapper.batch_size // len(feature_maps))
        gradient_sum = torch.zeros_like(feature_maps)

        # Accumulate the trapezoidal integral without retaining the full path.
        alpha_batches = alphas.split(steps_per_batch)
        weight_batches = weights.split(steps_per_batch)
        for steps, step_weights in zip(alpha_batches, weight_batches):
            interpolated = steps.view(-1, 1, 1, 1, 1) * feature_maps.unsqueeze(0)
            gradients = self.model_wrapper.get_gradient_of_score(
                interpolated.flatten(0, 1), layer_name, class_indices.repeat(len(steps)),
                output_device=feature_maps.device,
            ).reshape_as(interpolated)
            gradient_sum = gradient_sum + (
                gradients * step_weights.view(-1, 1, 1, 1, 1)
            ).sum(dim=0)

        return feature_maps * (gradient_sum / self.m_steps)

    # -----------------------------------------------------------------------
    # Concept maps
    # -----------------------------------------------------------------------

    def _compute_concept_map(
        self, feature_maps: torch.Tensor, cav: Cav,
    ) -> torch.Tensor:
        """Project feature maps [N, C, H, W] onto the CAV to obtain [N, H, W]."""
        direction = cav.direction.to(feature_maps.device).view(1, -1, 1, 1)
        return F.relu((feature_maps * direction).sum(dim=1))

    def _normalize_concept_map(self, raw_map: torch.Tensor, cav: Cav) -> torch.Tensor:
        """Normalize each image's concept map to the interval [0, 1]."""
        if self._has_valid_emblem(cav):
            positive, negative = cav.concept_emblem.to(raw_map.device)
            valid = positive > negative
            span = torch.where(valid, positive - negative, 1.0)
            clipped = raw_map.clamp(min=negative, max=positive)
            return torch.where(valid, (clipped - negative) / span, 0.0)

        # A custom CAV may provide no emblem.
        scale = raw_map.amax(dim=(-2, -1), keepdim=True) + 1e-10
        return torch.clamp(raw_map / scale, 0.0, 1.0)

    # -----------------------------------------------------------------------
    # Attribution scores
    # -----------------------------------------------------------------------

    def _prepare_binary_attribution(
        self, feature_maps: torch.Tensor, layer_name: str,
    ) -> tuple[torch.Tensor, torch.Tensor] | None:
        """Compute signed evidence and its per-image scale once per layer."""
        if not self.model_wrapper.binary_classification:
            return None
        with torch.no_grad():
            logits = self.model_wrapper.get_logits(feature_maps, layer_name)
        if not self.model_wrapper.is_single_logit_binary(logits):
            return None

        logit_indices = torch.zeros(len(feature_maps), dtype=torch.long, device=feature_maps.device)
        signed = self._compute_integrated_gradients(feature_maps, layer_name, logit_indices)
        positive_mass = signed.clamp_min(0).sum(dim=(1, 2, 3))
        negative_mass = (-signed).clamp_min(0).sum(dim=(1, 2, 3))
        strongest = torch.maximum(positive_mass, negative_mass)
        return signed, torch.where(strongest > 0, strongest, 1.0)

    def _compute_attribution(
        self,
        feature_maps: torch.Tensor,
        concept_map: torch.Tensor,
        cav: Cav,
        layer_name: str,
        class_indices: torch.Tensor,
        binary_attribution: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Return one attribution score per image for the given concept and classes."""
        if binary_attribution is None:
            ig = self._compute_integrated_gradients(feature_maps, layer_name, class_indices)
            attributions = F.relu(ig)
            mass = attributions.sum(dim=(1, 2, 3))
            # Normalize the target logit gap against the largest positive gap.
            with torch.no_grad():
                logits = self.model_wrapper.get_logits(feature_maps, layer_name)
                baseline = self.model_wrapper.get_logits(torch.zeros_like(feature_maps), layer_name)
            gap = F.relu(logits - baseline)
            max_gap = gap.amax(dim=1, keepdim=True)
            gap = gap / torch.where(max_gap > 0, max_gap, 1.0)
            weight = gap.gather(1, class_indices.reshape(-1, 1)).squeeze(1)
            epsilon = 1e-10
        else:
            signed, strongest = binary_attribution
            positive = class_indices == self.model_wrapper.positive_class_index
            attributions = F.relu(torch.where(positive.view(-1, 1, 1, 1), signed, -signed))
            mass = attributions.sum(dim=(1, 2, 3))
            # The reference uses the two signed evidence totals as virtual logits.
            weight = mass / strongest
            epsilon = 1e-7

        scale = weight / (mass + epsilon)
        attributions = attributions * scale.view(-1, 1, 1, 1)

        concept_mask = concept_map.unsqueeze(1)
        pooled_masked = (attributions * concept_mask).sum(dim=(2, 3))

        # Layers with negative activations correct the CAV sign per channel.
        direction = cav.direction.to(feature_maps.device)
        has_negative_features = feature_maps.amin(dim=(1, 2, 3)).unsqueeze(1) < 0
        negative_channels = (feature_maps * concept_mask).sum(dim=(2, 3)) < 0
        sign = torch.where(has_negative_features & negative_channels, -1.0, 1.0)
        pooled_cav = F.relu(direction * sign)
        max_cav = pooled_cav.amax(dim=1, keepdim=True)
        pooled_cav = pooled_cav / torch.where(max_cav > 0, max_cav, 1.0)
        return (pooled_cav * pooled_masked).sum(dim=1)

    # -----------------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------------

    def predict(self, image_tensor: torch.Tensor, image_path: str) -> Predictions:
        """
        Run the model on an image and return the top predicted classes.

        Parameters
        ----------
        image_tensor : torch.Tensor
            Preprocessed image tensor. Shape: [1, C, H, W].
        image_path : str
            Path to the image file (used for display purposes).

        Returns
        -------
        Predictions
            Top-k class predictions. Call .info() to print a table.
        """
        probs = self.model_wrapper.get_predictions(image_tensor)
        probs_np = probs[0].numpy()

        predictions = []
        for rank in range(1, min(self.n_classes, len(probs_np)) + 1):
            idx = nth_highest_index(probs_np, rank)
            predictions.append(
                Prediction(
                    class_name=self.model_wrapper.id_to_label(idx),
                    class_index=idx,
                    confidence=float(probs_np[idx]),
                )
            )

        result = Predictions(
            predictions=[predictions],
            test_image_path=image_path,
            model_name=self.model_wrapper.model_name,
        )

        self.target_classes = [p.class_index for p in predictions]
        return result
