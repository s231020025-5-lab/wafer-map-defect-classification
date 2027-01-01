"""All figures for the report. Each function saves one PNG and returns the figure."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

from src.data import CLASSES, WAFER_COLOURS

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
TRAIN_COLOUR, VAL_COLOUR = "#257de0", "#f47230"
WAFER_CMAP = ListedColormap(np.array(WAFER_COLOURS) / 255)
BLUES = LinearSegmentedColormap.from_list("blues", ["#ffffff", "#cce3fd", "#6aabf1", "#257de0", "#0e3d7e"])

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "savefig.bbox": "tight",
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": "#c2c2c2", "axes.titlesize": 11, "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "grid.color": GRID, "axes.axisbelow": True,
})


def _save(fig, path):
    fig.savefig(path)
    return fig


def draw_wafer(ax, wafer, title=""):
    ax.imshow(wafer, cmap=WAFER_CMAP, vmin=0, vmax=2, interpolation="nearest")
    ax.set_title(title, fontsize=8, loc="center")
    ax.axis("off")


def class_distribution(counts, path):
    """counts: array with one number per class."""
    order = np.argsort(counts)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.barh([CLASSES[i] for i in order], counts[order], color=TRAIN_COLOUR, height=0.65)
    ax.bar_label(bars, [f"{counts[i]:,} ({counts[i] / counts.sum():.1%})" for i in order],
                 padding=4, color=INK, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.22)
    ax.set_xlabel("Number of wafer maps")
    ax.set_title("Labelled wafer maps per class")
    ax.xaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.grid(axis="x")
    return _save(fig, path)


def sample_wafers(maps, labels, path, per_class=3, seed=42):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(per_class, len(CLASSES), figsize=(13, 1.55 * per_class))
    for col, name in enumerate(CLASSES):
        chosen = rng.choice(np.flatnonzero(labels == col), size=per_class, replace=False)
        for row, idx in enumerate(chosen):
            draw_wafer(axes[row, col], maps[idx], name if row == 0 else "")
    return _save(fig, path)


def training_curves(history, title, path):
    panels = [("loss", "Loss"), ("accuracy", "Accuracy"), ("macro_f1", "Macro F1-score")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, (column, label) in zip(axes, panels):
        ax.plot(history["epoch"], history[column], color=TRAIN_COLOUR, lw=2, label="Training")
        ax.plot(history["epoch"], history[f"val_{column}"], color=VAL_COLOUR, lw=2, label="Validation")
        stage_starts = history["epoch"][history["stage"] != history["stage"].shift()].iloc[1:]
        for epoch in stage_starts:
            ax.axvline(epoch - 0.5, color=MUTED, lw=1, ls="--", label="Fine-tuning starts")
        ax.set_title(label)
        ax.set_xlabel("Epoch")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.grid(axis="y")
    axes[0].legend(frameon=False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def confusion_matrices(matrix, title, path):
    """Raw counts on the left, share of each true class on the right."""
    share = matrix / matrix.sum(axis=1, keepdims=True)
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), sharey=True)
    for ax, texts, name in [(axes[0], matrix, "Counts"),
                            (axes[1], share, "Share of each true class (diagonal = recall)")]:
        # Both use the share for colour; with raw counts only "none" would be visible.
        ax.imshow(share, cmap=BLUES, vmin=0, vmax=1)
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                text = f"{texts[i, j]:,}" if texts is matrix else f"{texts[i, j]:.2f}"
                ax.text(j, i, text, ha="center", va="center", fontsize=8,
                        color="white" if share[i, j] > 0.45 else INK)
        ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=40, ha="right")
        ax.set_yticks(range(len(CLASSES)), CLASSES)
        ax.set_xlabel("Predicted class")
        ax.set_title(name)
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("True class")
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    return _save(fig, path)


def _pick_examples(mask, labels, rng, count=9):
    """Random examples, but one per class first so the grid is not all 'none'."""
    candidates = rng.permutation(np.flatnonzero(mask))
    _, first_per_class = np.unique(labels[candidates], return_index=True)
    rest = np.setdiff1d(np.arange(len(candidates)), first_per_class)
    return candidates[np.concatenate([first_per_class, rest]).astype(int)[:count]]


def correct_and_incorrect(maps, labels, probabilities, title, path, seed=42):
    rng = np.random.default_rng(seed)
    predicted = probabilities.argmax(axis=1)
    fig = plt.figure(figsize=(13, 6.8))
    for part, (name, mask) in zip(fig.subfigures(1, 2), [("Correct", predicted == labels),
                                                         ("Incorrect", predicted != labels)]):
        part.suptitle(f"{title}: {name.lower()} predictions", fontweight="bold")
        axes = part.subplots(3, 3)
        for ax in axes.flat:
            ax.axis("off")
        for ax, i in zip(axes.flat, _pick_examples(mask, labels, rng)):
            draw_wafer(ax, maps[i], f"True: {CLASSES[labels[i]]}\nPredicted: "
                                    f"{CLASSES[predicted[i]]} ({probabilities[i].max():.0%})")
    return _save(fig, path)


def per_class_f1(f1_by_model, path):
    """f1_by_model: DataFrame, rows = models, columns = classes."""
    fig, ax = plt.subplots(figsize=(9.5, 0.6 * len(f1_by_model) + 1.5))
    ax.imshow(f1_by_model, cmap=BLUES, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(f1_by_model.to_numpy()):
        for j, value in enumerate(row):
            ax.text(j, i, f"{value:.2f}", ha="center", va="center",
                    color="white" if value > 0.45 else INK)
    ax.set_xticks(range(f1_by_model.shape[1]), f1_by_model.columns)
    ax.set_yticks(range(len(f1_by_model)), f1_by_model.index)
    ax.set_title("F1-score per class on the test set")
    ax.tick_params(length=0)
    ax.spines[:].set_visible(False)
    return _save(fig, path)


def trade_off(table, path):
    """Macro-F1 against CPU inference time, one labelled point per model."""
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.scatter(table["CPU ms/image"], table["Macro F1"], s=80, color=TRAIN_COLOUR, zorder=3)
    for _, row in table.iterrows():
        ax.annotate(f"{row['Model']} ({row['Size (MB)']:.1f} MB)",
                    (row["CPU ms/image"], row["Macro F1"]), xytext=(0, 9),
                    textcoords="offset points", ha="center")
    ax.margins(x=0.25, y=0.25)
    ax.set_xlabel("Inference time on CPU (ms per image, lower is better)")
    ax.set_ylabel("Macro F1 on test set (higher is better)")
    ax.set_title("Accuracy against speed")
    ax.grid(True)
    return _save(fig, path)


def table_image(table, path):
    """Save a DataFrame as a PNG that can be pasted into the report."""
    fig, ax = plt.subplots(figsize=(1.35 * len(table.columns), 0.45 * (len(table) + 1)))
    ax.axis("off")
    headers = [column.replace(" ", "\n") for column in table.columns]  # wrap long names
    drawn = ax.table(cellText=table.astype(object).fillna("n/a").to_numpy().astype(str), colLabels=headers,
                     cellLoc="center", loc="center")
    drawn.auto_set_font_size(False)
    drawn.set_fontsize(9)
    drawn.scale(1, 1.6)
    for (row, _), cell in drawn.get_celld().items():
        cell.set_edgecolor(GRID)
        if row == 0:
            cell.set_text_props(fontweight="bold")
            cell.set_facecolor("#f4f4f4")
            cell.set_height(cell.get_height() * 1.8)
    return _save(fig, path)
