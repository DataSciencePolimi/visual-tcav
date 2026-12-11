"""
global_tcav.py
--------------
GlobalVisualTCAV: explains a class of images using Visual-TCAV.

Runs the explanation pipeline on a set of test images and summarizes
attribution scores statistically (mean, population standard deviation,
and bounds at two standard errors),
answering whether a concept consistently influences predictions for a class.
"""

import os
import sys
import numpy as np
import torch
import matplotlib.pyplot as plt
from tqdm import tqdm

from .visual_tcav import VisualTCAV
from .utils import Stat, save_plot

sys.dont_write_bytecode = True

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}


class GlobalVisualTCAV(VisualTCAV):
    """
    Explains a class of images using Visual-TCAV.

    Runs the pipeline on a folder of test images and summarizes attribution
    scores statistically, answering:

    **Does this concept consistently influence predictions for this class?**

    Before instantiating, use :func:`~visual_tcav.available_layers` to
    inspect available layer names:

    .. code-block:: python

        from visual_tcav import available_layers, GlobalVisualTCAV

        available_layers("resnet50")

        tcav = GlobalVisualTCAV(
            model="resnet50",
            test_images_dir="./data/test_images/zebra",
            concept_names=["striped", "dotted"],
            concept_base_dir="./data/concept_images",
            random_dir="./data/concept_images/random",
            layer_names=["layer4"],
            target_class="zebra",
        )
        tcav.explain()
        tcav.statsInfo()
        tcav.plot()

    Fixed-class analysis requires a target class at construction time.
    Image, concept, and layer settings are checked before explanation.

    Parameters
    ----------
    model : str or nn.Module, optional
        Model name string or PyTorch model object.
    model_name : str, optional
        Display name for the model.
    model_wrapper : TorchModelWrapper, optional
        Pre-built wrapper for advanced use cases.
    test_images_dir : str, optional
        Folder containing test images of ONE class.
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
        Number of top predicted classes. Default is 3.
    m_steps : int, optional
        Interpolation steps for IG. Default is 50.
    max_examples : int, optional
        Maximum concept/random images. Default is 500.
    max_test_images : int, optional
        Maximum test images to process. Default is 50.
    target_class : str, optional
        Class to explain for every test image. Required in fixed mode.
    cache_dir : str, optional
        Directory for caching. Default is ".cache".
        Set to None to disable caching.
    cav_fn : callable, optional
        Custom CAV computation function.
    cav_cache_key : str, optional
        Unique version key to enable caching for a custom CAV function.
    mode : {"fixed", "ranked"}, optional
        Fixed mode explains one class across all images and is the default.
        Ranked mode explains each image's top predictions and aggregates by rank.
    """

    def __init__(
        self,
        model=None,
        model_name: str = None,
        model_wrapper=None,
        test_images_dir: str = None,
        concept_names: list = None,
        concept_base_dir: str = None,
        concept_dirs: dict = None,
        random_dir: str = None,
        layer_names: list = None,
        n_classes: int = 3,
        m_steps: int = 50,
        max_examples: int = 500,
        max_test_images: int = 50,
        target_class: str = None,
        cache_dir: str = ".cache",
        cav_fn=None,
        *,
        mode: str = "fixed",
        cav_cache_key: str | None = None,
    ):
        if mode not in ("fixed", "ranked"):
            raise ValueError("mode must be 'fixed' or 'ranked'.")
        if mode == "fixed" and target_class is None:
            raise ValueError("Fixed mode requires a target_class.")
        if mode == "ranked" and target_class is not None:
            raise ValueError("Ranked mode does not accept a target_class.")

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

        self.max_test_images = max_test_images
        self.test_image_paths = []
        # stats[layer][concept][rank] = Stat object
        self.stats = {}

        # Fixed target class (reference behaviour) or per-image ranks
        self.target_class = target_class
        self.target_class_index = (
            self.model_wrapper.label_to_id(target_class)
            if target_class is not None else None
        )
        # Number of rows per (layer, concept): one for a fixed target
        # class, n_classes when aggregating by prediction rank
        self.n_ranks = 1 if target_class is not None else min(self.n_classes, len(self.model_wrapper.labels))

        if test_images_dir is not None:
            self._load_test_images(test_images_dir)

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

    def _load_test_images(self, images_dir: str) -> None:
        """
        Load all image paths from a folder.

        Parameters
        ----------
        images_dir : str
            Folder containing test images of ONE class.

        Raises
        ------
        FileNotFoundError
            If the folder does not exist.
        ValueError
            If no valid images are found.
        """
        if not os.path.exists(images_dir):
            raise FileNotFoundError(
                f"Test images folder not found at: {images_dir}"
            )

        all_files = [
            os.path.join(images_dir, f)
            for f in sorted(os.listdir(images_dir))
            if os.path.splitext(f)[1].lower() in IMAGE_EXTENSIONS
        ]

        if not all_files:
            raise ValueError(
                f"No valid images found in: {images_dir}\n"
                f"Supported formats: {IMAGE_EXTENSIONS}"
            )

        self.test_image_paths = all_files[: self.max_test_images]
        print(
            f"Test images loaded: {len(self.test_image_paths)} "
            f"from {images_dir}"
        )

    # -----------------------------------------------------------------------
    # Explanation
    # -----------------------------------------------------------------------

    def explain(self, force_recompute: bool = False) -> None:
        """
        Run the Visual-TCAV pipeline on all test images and compute statistics.

        Three-phase pipeline:

        **Phase 1** — Compute CAVs once per (layer, concept) pair. CAVs only
        depend on concept images, not test images, so they are reused
        across all test images.

        **Phase 2** — Process batches of test images: extract feature maps,
        compute concept maps and attribution scores, append to raw score lists.

        **Phase 3** — Wrap each list of scores in a Stat object
        (mean, population standard deviation, and bounds at two standard errors).

        Parameters
        ----------
        force_recompute : bool
            If True, ignores all cached results and recomputes from scratch.
            If False (default), loads cached CAVs and activations when
            available to avoid redundant computation.

        Raises
        ------
        RuntimeError
            If test images, concepts, or layers have not been configured.

        Examples
        --------
        >>> tcav.explain()                     # use cache (default, fast)
        >>> tcav.explain(force_recompute=True)  # recompute everything fresh
        """
        if not self.test_image_paths:
            raise RuntimeError(
                "test_images_dir not set. Pass it to the constructor:\n"
                "  GlobalVisualTCAV(model='resnet50', "
                "test_images_dir='./data/test_images/zebra', target_class='zebra', ...)"
            )
        if not self.concept_names:
            raise RuntimeError(
                "concept_names not set. Pass it to the constructor:\n"
                "  GlobalVisualTCAV(..., concept_names=['striped'], "
                "concept_base_dir='./data/concept_images', ...)"
            )
        if not self.layer_names:
            raise RuntimeError(
                "layer_names not set. Pass it to the constructor:\n"
                "  GlobalVisualTCAV(..., layer_names=['layer4'], ...)\n"
                "Use available_layers(model) to see valid layer names."
            )

        self._prepare_cache()
        print(f"\nRunning GlobalVisualTCAV explanation...")
        print(f"  Images:   {len(self.test_image_paths)} test images")
        print(f"  Layers:   {self.layer_names}")
        print(f"  Concepts: {self.concept_names}\n")

        # raw_attributions[layer][concept][rank] = list of scores
        # With target_class set there is a single rank (0) holding the score
        # of that class for every image. Otherwise rank r holds, for every
        # image, the score of its r-th predicted class.
        raw_attributions = {
            layer: {
                concept: {rank: [] for rank in range(self.n_ranks)}
                for concept in self.concept_names
            }
            for layer in self.layer_names
        }
        if self.target_class is not None:
            self.target_classes = [self.target_class_index]

        # Phase 1: compute CAVs once — reused across all test images
        print("Phase 1: Computing CAVs...")
        cavs = {}
        for layer_name in self.layer_names:
            cavs[layer_name] = {}
            random_activations = self._compute_random_activations(
                layer_name, force_recompute=force_recompute
            )
            for concept_name in self.concept_names:
                cav = self._compute_cavs(
                    layer_name=layer_name,
                    concept_name=concept_name,
                    random_activations=random_activations,
                    force_recompute=force_recompute,
                )
                cavs[layer_name][concept_name] = cav
                self.computations[layer_name][concept_name].cav = cav
            # The full random feature maps of this layer are no longer needed
            self._release_random_feature_maps(layer_name)

        # Phase 2: explain batches of test images on the model device.
        print(f"\nPhase 2: Processing {len(self.test_image_paths)} images...")
        batch_size = self.model_wrapper.batch_size
        batch_starts = range(0, len(self.test_image_paths), batch_size)
        for start in tqdm(batch_starts, desc="Image batches"):
            paths = self.test_image_paths[start:start + batch_size]
            images = torch.cat([self._load_image(path) for path in paths])
            images = images.to(self.device, non_blocking=True)
            if self.target_class is not None:
                target_classes = torch.full(
                    (len(paths), 1), self.target_class_index, device=self.device
                )
            else:
                probabilities = self.model_wrapper.get_predictions(
                    images, output_device=self.device
                )
                # Preserve class-index order when scores are tied.
                target_classes = probabilities.argsort(dim=1, descending=True, stable=True)
                target_classes = target_classes[:, :max(0, self.n_ranks)]
            if target_classes.shape[1] == 0:
                continue

            for layer_name in self.layer_names:
                feature_maps = self.model_wrapper.get_feature_maps(images, layer_name)
                binary_attribution = self._prepare_binary_attribution(feature_maps, layer_name)
                layer_scores = []
                for concept_name in self.concept_names:
                    cav = cavs[layer_name][concept_name]
                    raw_map = self._compute_concept_map(feature_maps, cav)
                    concept_map = self._normalize_concept_map(raw_map, cav)
                    rank_scores = [
                        self._compute_attribution(
                            feature_maps, concept_map, cav, layer_name, class_indices,
                            binary_attribution=binary_attribution,
                        )
                        for class_indices in target_classes.unbind(dim=1)
                    ]
                    layer_scores.append(torch.stack(rank_scores))

                scores = torch.stack(layer_scores).cpu().tolist()
                for concept_name, concept_scores in zip(self.concept_names, scores):
                    for rank, rank_scores in enumerate(concept_scores):
                        raw_attributions[layer_name][concept_name][rank].extend(rank_scores)

        # Phase 3: compute statistics
        print("\nPhase 3: Computing statistics...")
        self.stats = {}
        for layer_name in self.layer_names:
            self.stats[layer_name] = {}
            for concept_name in self.concept_names:
                self.stats[layer_name][concept_name] = {}
                for rank in range(self.n_ranks):
                    scores = raw_attributions[layer_name][concept_name][rank]
                    if scores:
                        self.stats[layer_name][concept_name][rank] = Stat(scores)

        print("\nExplanation complete. Call statsInfo() or plot() for results.")

    # -----------------------------------------------------------------------
    # Results display
    # -----------------------------------------------------------------------

    def statsInfo(self, *, save_path: str | None = None) -> None:
        """
        Print attribution statistics across all test images.

        Parameters
        ----------
        save_path : str, optional
            Write the same table to this file when provided.

        Raises
        ------
        RuntimeError
            If explain() has not been called yet.
        """
        if not self.stats:
            raise RuntimeError(
                "No results found. Call explain() before statsInfo()."
            )

        from prettytable import PrettyTable

        table = PrettyTable(
            title=f"GlobalVisualTCAV — {self.model_wrapper.model_name}",
            field_names=[
                "Concept", "Layer", "Class" if self.target_class is not None else "Rank",
                "Mean", "Std", "±2 SE",
            ],
        )
        table.float_format = ".4"
        table.align = "l"

        for layer_name in self.layer_names:
            for concept_name in self.concept_names:
                for rank in range(self.n_ranks):
                    if rank not in self.stats[layer_name][concept_name]:
                        continue

                    stat = self.stats[layer_name][concept_name][rank]
                    label = self.target_class if self.target_class is not None else f"Rank {rank + 1}"

                    table.add_row([
                        concept_name, layer_name, label,
                        f"{stat.mean.item():.4f}",
                        f"{stat.std.item():.4f}",
                        f"[{stat.begin.item():.4f}, {stat.end.item():.4f}]",
                    ])

        table_text = table.get_string()
        print(table_text)
        if save_path is not None:
            with open(save_path, "w", encoding="utf-8") as stats_file:
                stats_file.write(table_text + "\n")

    def plot(
        self,
        figsize: tuple = None,
        save_path: str = None,
        *,
        colormap="viridis",
        paper: bool = False,
        dpi: float = 96,
    ) -> None:
        """Plot one group of layer bars per concept.

        With a fixed target class, draw a single chart. With ranked
        predictions, stack one chart per rank. figsize sets the size of the
        whole figure and dpi controls its raster resolution. save_path saves
        the figure instead of displaying it.
        """
        if not self.stats or not self.n_ranks:
            raise RuntimeError("No results found. Call explain() before plot().")

        n_concepts = len(self.concept_names)
        n_layers = len(self.layer_names)
        if figsize is None:
            figsize = (4.5 + 0.9 * max(0, n_concepts - 2), 2.6 * self.n_ranks)

        fig, axes = plt.subplots(
            self.n_ranks, 1, sharey=True, squeeze=False, figsize=figsize,
            dpi=dpi, layout="constrained",
        )
        axes = axes[:, 0]
        model_title = f"{self.model_wrapper.model_name} architecture"
        if self.target_class is not None:
            model_title += f"\n{self.target_class} target class"
        fig.suptitle(model_title, fontsize=10, fontweight="bold", fontstyle="italic")

        cmap = plt.get_cmap(colormap)
        x = np.arange(n_concepts)
        bar_spacing = min(0.18, 0.8 / n_layers)
        bar_width = 0.75 * bar_spacing

        for rank, ax in enumerate(axes):
            for layer_index, layer_name in enumerate(self.layer_names):
                heights = []
                errors = []
                for concept_name in self.concept_names:
                    stat = self.stats[layer_name][concept_name].get(rank)
                    mean = 0.0 if stat is None else float(stat.mean)
                    lower = mean if stat is None else float(stat.begin)
                    upper = mean if stat is None else float(stat.end)
                    if np.isfinite(lower) and np.isfinite(upper):
                        heights.append((lower + upper) / 2)
                        errors.append(max(0.0, (upper - lower) / 2))
                    else:
                        heights.append(mean)
                        errors.append(0.0)

                offset = (layer_index - (n_layers - 1) / 2) * bar_spacing
                position = layer_index / (n_layers - 1) if n_layers > 1 else 0.5
                ax.bar(
                    x + offset, heights, bar_width, yerr=errors, capsize=2,
                    label=layer_name, color=cmap(position), zorder=2,
                )

            if self.target_class is None:
                ax.set_title(f"Prediction rank {rank + 1}")
            ax.set_xticks(x, self.concept_names, fontsize=10, fontstyle="italic")
            ax.set_xlim(-0.5, n_concepts - 0.5)
            ax.grid(linewidth=0.3, zorder=1)

        first_ax = axes[0]
        fig.supylabel("Attribution (±2 SE)", fontsize=9)
        first_ax.set_ylim(0, max(0.1, first_ax.get_ylim()[1]))

        if paper:
            first_ax.legend(prop={"style": "italic"})
        else:
            first_ax.legend(
                bbox_to_anchor=(1.025, 1.0), loc="upper left", borderaxespad=0,
                prop={"style": "italic"},
            )

        if save_path is None:
            plt.show()
        else:
            save_plot(fig, save_path, dpi)
            print(f"Plot saved to: {save_path}")

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    def _load_image(self, image_path: str) -> torch.Tensor:
        """Load and preprocess a single image. Returns [1, C, H, W] tensor."""
        from PIL import Image
        with Image.open(image_path) as source:
            image = source.convert("RGB")
        return self.model_wrapper.preprocess_image(image).unsqueeze(0)
