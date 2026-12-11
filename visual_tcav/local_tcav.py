"""
local_tcav.py
-------------
LocalVisualTCAV: explains a single test image using Visual-TCAV.

For each (concept, layer) pair, produces:
- A concept map: heatmap showing WHERE the CNN detected the concept
- Attribution scores: HOW MUCH the concept influenced each predicted class
"""

import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .visual_tcav import VisualTCAV
from .utils import DEFAULT_COLORMAP, save_plot

sys.dont_write_bytecode = True


class LocalVisualTCAV(VisualTCAV):
    """
    Explains a single test image using Visual-TCAV.

    Before instantiating, use :func:`~visual_tcav.available_layers` to
    inspect available layer names:

    .. code-block:: python

        from visual_tcav import available_layers, LocalVisualTCAV

        available_layers("resnet50")   # inspect first

        tcav = LocalVisualTCAV(
            model="resnet50",
            test_image_path="./data/test_images/zebra.jpg",
            concept_names=["striped", "dotted"],
            concept_base_dir="./data/concept_images",
            random_dir="./data/concept_images/random",
            layer_names=["layer4"],
        )
        tcav.explain()
        tcav.plot()

    All parameters are optional at construction time. Validation happens
    at explain() time with clear, actionable error messages.

    Parameters
    ----------
    model : str or nn.Module, optional
        Model name string (e.g. "resnet50") or PyTorch model object.
    model_name : str, optional
        Display name for the model.
    model_wrapper : TorchModelWrapper, optional
        Pre-built wrapper for advanced use cases.
    test_image_path : str, optional
        Path to the image to explain.
    concept_names : list of str, optional
        Names of the concepts to analyze.
    concept_base_dir : str, optional
        Folder containing one subfolder per concept.
    concept_dirs : dict, optional
        Explicit mapping of concept name to image folder.
    random_dir : str, optional
        Folder containing random images (reference distribution).
    layer_names : list of str, optional
        CNN layers to analyze.
    n_classes : int, optional
        Number of top predicted classes to explain. Default is 3.
    m_steps : int, optional
        Interpolation steps for Integrated Gradients. Default is 50.
    max_examples : int, optional
        Maximum number of concept/random images. Default is 500.
    cache_dir : str, optional
        Directory for caching results. Default is ".cache".
        Set to None to disable caching.
    cav_fn : callable, optional
        Custom CAV computation function. Must accept two tensors of
        shape [N, C] and return a Cav object.
    cav_cache_key : str, optional
        Unique version key to enable caching for a custom CAV function.
    """

    def __init__(
        self,
        model=None,
        model_name: str = None,
        model_wrapper=None,
        test_image_path: str = None,
        concept_names: list = None,
        concept_base_dir: str = None,
        concept_dirs: dict = None,
        random_dir: str = None,
        layer_names: list = None,
        n_classes: int = 3,
        m_steps: int = 50,
        max_examples: int = 500,
        cache_dir: str = ".cache",
        cav_fn=None,
        *,
        cav_cache_key: str | None = None,
    ):
        super().__init__(
            model=model,
            model_name=model_name,
            model_wrapper=model_wrapper,
            n_classes=n_classes,
            m_steps=m_steps,
            max_examples=max_examples,
            cache_dir=cache_dir,
            cav_fn=cav_fn,
            cav_cache_key=cav_cache_key,
        )

        self.test_image_path = None
        self.test_image_tensor = None
        self.test_image_display = None

        if test_image_path is not None:
            self._load_test_image(test_image_path)

        if concept_names is not None:
            self._setup_concepts(
                concept_names=concept_names,
                concept_dirs=concept_dirs,
                concept_base_dir=concept_base_dir,
                random_dir=random_dir,
            )

        if layer_names is not None:
            self._setup_layers(layer_names)

    # -----------------------------------------------------------------------
    # Image loading
    # -----------------------------------------------------------------------

    def _load_test_image(self, image_path: str) -> None:
        """
        Load and preprocess the test image.

        Creates two versions:
        - A normalized tensor for model inference
        - An unnormalized PIL image for visualization

        Parameters
        ----------
        image_path : str
            Path to the image file.

        Raises
        ------
        FileNotFoundError
            If the image file does not exist.
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Test image not found at: {image_path}")

        self.test_image_path = image_path
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        self.test_image_tensor = self.model_wrapper.preprocess_image(image).unsqueeze(0)
        self.test_image_display = self.model_wrapper.prepare_display_image(image)

        print(f"Test image loaded: {os.path.basename(image_path)}")

    # -----------------------------------------------------------------------
    # Prediction
    # -----------------------------------------------------------------------

    def predict(self):
        """
        Run the model on the test image and return the top predictions.

        This method is optional — explain() calls it automatically if not done.

        Returns
        -------
        Predictions
            Top-k predicted classes. Call .info() to print a formatted table.

        Raises
        ------
        RuntimeError
            If test_image_path was not provided to the constructor.
        """
        if self.test_image_tensor is None:
            raise RuntimeError(
                "test_image_path not set. Pass it to the constructor:\n"
                "  LocalVisualTCAV(model='resnet50', "
                "test_image_path='./image.jpg', ...)"
            )
        return super().predict(self.test_image_tensor, self.test_image_path)

    # -----------------------------------------------------------------------
    # Explanation
    # -----------------------------------------------------------------------

    def explain(self, force_recompute: bool = False) -> None:
        """
        Run the full Visual-TCAV explanation pipeline on the test image.

        Automatically calls predict() if it has not been called yet —
        explicit predict() calls are never required before explain().

        For each (layer, concept) pair:
        1. Loads or computes random activations (reference distribution)
        2. Loads or computes the CAV
        3. Extracts feature maps from the test image
        4. Computes and normalizes the concept map
        5. Computes attribution scores via Integrated Gradients

        Results are stored in self.computations and visualized with plot().

        Parameters
        ----------
        force_recompute : bool
            If True, ignores all cached results and recomputes from scratch.
            If False (default), loads cached CAVs and activations when
            available to avoid redundant computation.

        Raises
        ------
        RuntimeError
            If test image, concepts, or layers have not been configured.

        Examples
        --------
        >>> tcav.explain()                    # use cache (default, fast)
        >>> tcav.explain(force_recompute=True) # recompute everything fresh
        """
        if self.test_image_tensor is None:
            raise RuntimeError(
                "test_image_path not set. Pass it to the constructor:\n"
                "  LocalVisualTCAV(model='resnet50', "
                "test_image_path='./image.jpg', ...)"
            )
        if not self.concept_names:
            raise RuntimeError(
                "concept_names not set. Pass it to the constructor:\n"
                "  LocalVisualTCAV(..., concept_names=['striped', 'dotted'], "
                "concept_base_dir='./data/concept_images', ...)"
            )
        if not self.layer_names:
            raise RuntimeError(
                "layer_names not set. Pass it to the constructor:\n"
                "  LocalVisualTCAV(..., layer_names=['layer4'], ...)\n"
                "Use available_layers(model) to see valid layer names."
            )

        # Auto-call predict() so the user is never blocked by a missing call
        if not self.target_classes:
            self.predict()
        self._prepare_cache()

        print(f"\nRunning LocalVisualTCAV explanation...")
        print(f"  Image:    {os.path.basename(self.test_image_path)}")
        print(f"  Layers:   {self.layer_names}")
        print(f"  Concepts: {self.concept_names}")
        print(
            f"  Classes:  "
            f"{[self.model_wrapper.id_to_label(i) for i in self.target_classes]}\n"
        )

        image = self.test_image_tensor.to(self.device, non_blocking=True)
        class_indices = torch.tensor(self.target_classes, dtype=torch.long, device=self.device)
        for layer_name in self.layer_names:
            print(f"Layer: {layer_name}")

            random_activations = self._compute_random_activations(
                layer_name, force_recompute=force_recompute
            )

            feature_maps = self.model_wrapper.get_feature_maps(image, layer_name)
            binary_attribution = self._prepare_binary_attribution(feature_maps, layer_name)

            for concept_name in self.concept_names:
                print(f"  Concept: {concept_name}")

                cav = self._compute_cavs(
                    layer_name=layer_name,
                    concept_name=concept_name,
                    random_activations=random_activations,
                    force_recompute=force_recompute,
                )
                self.computations[layer_name][concept_name].cav = cav

                raw_map = self._compute_concept_map(feature_maps, cav)
                concept_map = self._normalize_concept_map(raw_map, cav)
                scores = [
                    self._compute_attribution(
                        feature_maps, concept_map, cav, layer_name, target.reshape(1),
                        binary_attribution=binary_attribution,
                    )
                    for target in class_indices.unbind()
                ]

                computation = self.computations[layer_name][concept_name]
                computation.concept_map = concept_map[0].detach().cpu()
                if scores:
                    attributions = torch.cat(scores).detach().cpu()
                    for class_index, attribution in zip(self.target_classes, attributions):
                        computation.attributions[class_index] = attribution
                        class_name = self.model_wrapper.id_to_label(class_index)
                        print(f"    {class_name}: {attribution.item():.4f}")

            # The full random feature maps of this layer are no longer needed
            self._release_random_feature_maps(layer_name)

        print("\nExplanation complete. Call plot() to visualize results.")

    # -----------------------------------------------------------------------
    # Plotting
    # -----------------------------------------------------------------------

    def plot(
        self,
        colormap=None,
        figsize: tuple = None,
        save_path: str = None,
        *,
        paper: bool = False,
        dpi: float = 96,
    ) -> None:
        """Show per-layer attribution tables and concept heatmaps.

        Each concept has its own panel. The default layout includes example
        concept images. Set paper=True for a compact layout without them.
        figsize sets the size of the whole figure. save_path saves the figure
        instead of displaying it. dpi controls the resolution of displayed
        and saved raster figures.
        """
        concepts = [
            concept for concept in self.concept_names
            if any(self.computations[layer][concept].concept_map is not None
                   for layer in self.layer_names)
        ]
        if not concepts:
            raise RuntimeError("No results found. Call explain() before plot().")

        if colormap is None:
            colormap = DEFAULT_COLORMAP

        n_layers = len(self.layer_names)
        if figsize is None:
            figsize = (2.1 * n_layers + 0.85, (3.6 if paper else 4.35) * len(concepts))

        fig = plt.figure(figsize=figsize, dpi=dpi, layout="constrained")
        panels = fig.subfigures(len(concepts), 1, squeeze=False)[:, 0]
        for panel in panels[:-1]:
            panel.add_artist(Line2D(
                (0.04, 0.96), (0, 0), transform=panel.transSubfigure,
                color="0.7", linewidth=0.8, clip_on=False,
            ))
        display_image = self.test_image_display
        size = (display_image.height, display_image.width)
        ratios = (1, 3.5) if paper else (2, 5, 2)

        for panel, concept_name in zip(panels, concepts):
            grid = panel.add_gridspec(len(ratios), 3 * n_layers, height_ratios=ratios)
            if not paper:
                panel.suptitle(
                    f"{self.model_wrapper.model_name} architecture\n{concept_name} concept",
                    fontsize=10, fontweight="bold", fontstyle="italic",
                )
                concept_dir = self.concept_dirs.get(concept_name)
                if concept_dir and os.path.isdir(concept_dir):
                    try:
                        examples = self.model_wrapper._get_image_folder(concept_dir, preprocess=False)
                    except FileNotFoundError:
                        examples = ()
                    gallery = grid[2, :].subgridspec(1, 3 * n_layers, wspace=0.05)
                    for index in range(min(len(examples), 3 * n_layers)):
                        image, _ = examples[index]
                        ax = panel.add_subplot(gallery[0, index])
                        ax.imshow(image.permute(1, 2, 0))
                        ax.set_axis_off()
            elif len(concepts) > 1:
                panel.suptitle(f"{concept_name} concept", fontsize=10, fontstyle="italic")

            for index, layer_name in enumerate(self.layer_names):
                columns = slice(3 * index, 3 * (index + 1))
                computation = self.computations[layer_name][concept_name]
                map_ax = panel.add_subplot(grid[1, columns])
                map_ax.imshow(display_image)
                map_ax.set_axis_off()

                if computation.concept_map is not None:
                    concept_map = computation.concept_map.detach().cpu().float()
                    upscaled = F.interpolate(
                        concept_map[None, None], size=size, mode="bilinear", align_corners=False
                    )[0, 0].numpy()
                    grayscale = Image.fromarray(np.uint8(np.clip(upscaled, 0, 1) * 255))
                    heatmap = np.asarray(grayscale.filter(ImageFilter.GaussianBlur(radius=20))) / 255
                    peak = heatmap.max()
                    original_peak = float(concept_map.max())
                    if 0 < peak < original_peak:
                        heatmap *= original_peak / peak
                    plt.sca(map_ax)
                    colormap.imshow(heatmap)

                table_ax = panel.add_subplot(grid[0, columns])
                table_ax.set_axis_off()
                layer_label = f"{layer_name} layer" if len(layer_name) <= 11 else layer_name
                table_ax.set_title(
                    layer_label, fontsize=9,
                    fontweight="bold", fontstyle="italic",
                )
                rows = []
                for class_index in self.target_classes:
                    if class_index not in computation.attributions:
                        continue
                    label = self.model_wrapper.id_to_label(class_index).replace("-", " ")
                    if len(label) > 12:
                        label = label[:12] + "‥"
                    value = float(computation.attributions[class_index])
                    formatted = f"{value:.1e}" if 0 < value < 0.001 else f"{value:.2g}"
                    rows.append((label, formatted.replace("e-0", "e-")))

                if rows:
                    height = min(0.92, 0.2 * (len(rows) + 1))
                    table = table_ax.table(
                        cellText=rows, colLabels=("Class", "Attrib."),
                        colWidths=(0.625, 0.375), colColours=("silver", "silver"),
                        cellLoc="center", bbox=(0, (1 - height) / 2, 1, height),
                    )
                    table.set_fontsize(7 if paper else 8)
                    for (row, column), cell in table.get_celld().items():
                        text = cell.get_text()
                        if row == 0 or column == 1:
                            text.set_weight("bold")
                        else:
                            text.set_style("italic")

        if save_path is None:
            plt.show()
        else:
            save_plot(fig, save_path, dpi)
            print(f"Plot saved to: {save_path}")
