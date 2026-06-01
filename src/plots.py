from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def slugify(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def _count_unit_label(count_unit: str) -> str:
    labels = {
        "vote": "votes",
        "subject": "subjects",
        "subject_prediction": "predictions",
        "video_votes": "video votes",
    }
    return labels.get(str(count_unit), "items")


def save_confusion_matrix(summary_row: pd.Series, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    count_matrix = np.array(
        [
            [summary_row["TP"], summary_row["FN"]],
            [summary_row["FP"], summary_row["TN"]],
        ],
        dtype=float,
    )
    column_totals = count_matrix.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        percent_matrix = np.divide(
            count_matrix,
            column_totals,
            out=np.zeros_like(count_matrix, dtype=float),
            where=column_totals > 0,
        )

    fig, ax = plt.subplots(figsize=(7.6, 6.6))
    image = ax.imshow(percent_matrix, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks([0, 1], labels=["Voted Track", "Voted Cascade"])
    ax.set_yticks([0, 1], labels=["True Track", "True Cascade"])
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("User Vote", fontsize=15, labelpad=12)
    ax.set_ylabel("True Label (Monte Carlo Interaction Type)", fontsize=14, labelpad=10)
    ax.tick_params(axis="both", length=0, labelsize=14)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(percent_matrix.shape[0]):
        for j in range(percent_matrix.shape[1]):
            percent_text = f"{percent_matrix[i, j] * 100:.1f}%"
            count_text = f"{int(count_matrix[i, j])} / {int(column_totals[j])}"
            ax.text(
                j,
                i - 0.10,
                percent_text,
                ha="center",
                va="center",
                color="black",
                fontsize=26,
                fontweight="bold",
            )
            ax.text(
                j,
                i + 0.13,
                count_text,
                ha="center",
                va="center",
                color="black",
                fontsize=14,
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.06)
    cbar.set_label("Percentage of column votes", fontsize=13)
    cbar.set_ticks([0, 0.25, 0.50, 0.75, 1.00])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=12)

    count_total = int(summary_row["subjects_counted"])
    count_unit_label = _count_unit_label(summary_row.get("matrix_count_basis", summary_row.get("count_unit", "subject")))
    title = f"Name That Neutrino - {summary_row['method_name']} Confusion Matrix"
    wrapped_title = textwrap.fill(title, width=56)
    subtitle = f"n={count_total} total {count_unit_label}    Accuracy={summary_row['accuracy']:.1%}"
    fig.suptitle(f"{wrapped_title}\n{subtitle}", fontsize=16, y=0.97)
    fig.subplots_adjust(top=0.78, right=0.87)

    threshold_text = "default" if pd.isna(summary_row.get("threshold")) else f"thr_{summary_row['threshold']:.2f}"
    filename = (
        f"{slugify(summary_row['method_name'])}__"
        f"{slugify(str(summary_row['mapping_type']))}__"
        f"{slugify(str(summary_row.get('subset_group', 'all')))}__"
        f"{slugify(threshold_text)}.png"
    )
    output_path = output_dir / filename
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_multiclass_confusion_matrix(summary_row: pd.Series, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    count_matrix = np.array(json.loads(summary_row["matrix_counts_json"]), dtype=float)
    label_order = json.loads(summary_row["label_order_json"])
    column_totals = count_matrix.sum(axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        percent_matrix = np.divide(
            count_matrix,
            column_totals,
            out=np.zeros_like(count_matrix, dtype=float),
            where=column_totals > 0,
        )

    n_labels = len(label_order)
    fig, ax = plt.subplots(figsize=(max(9, n_labels * 1.8), max(8, n_labels * 1.5)))
    image = ax.imshow(percent_matrix, cmap="Blues", vmin=0, vmax=1)
    display_labels = [label.replace("Through-Going", "Through\nGoing").replace("Starting", "Starting").replace("Stopping", "Stopping") for label in label_order]
    ax.set_xticks(range(n_labels), labels=display_labels)
    ax.set_yticks(range(n_labels), labels=display_labels)
    ax.xaxis.tick_top()
    ax.xaxis.set_label_position("top")
    ax.set_xlabel("User Vote", fontsize=15, labelpad=16)
    ax.set_ylabel("True Label (5-Class)", fontsize=14, labelpad=10)
    ax.tick_params(axis="both", length=0, labelsize=12)
    for spine in ax.spines.values():
        spine.set_visible(False)

    percent_font = 16 if n_labels >= 5 else 20
    count_font = 10 if n_labels >= 5 else 12
    for i in range(percent_matrix.shape[0]):
        for j in range(percent_matrix.shape[1]):
            percent_text = f"{percent_matrix[i, j] * 100:.1f}%"
            count_text = f"{int(count_matrix[i, j])} / {int(column_totals[j])}" if column_totals[j] > 0 else "0 / 0"
            ax.text(
                j,
                i - 0.12,
                percent_text,
                ha="center",
                va="center",
                color="black",
                fontsize=percent_font,
                fontweight="bold",
            )
            ax.text(
                j,
                i + 0.14,
                count_text,
                ha="center",
                va="center",
                color="black",
                fontsize=count_font,
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.06)
    cbar.set_label("Percentage of column votes", fontsize=13)
    cbar.set_ticks([0, 0.25, 0.50, 0.75, 1.00])
    cbar.set_ticklabels(["0%", "25%", "50%", "75%", "100%"])
    cbar.ax.tick_params(labelsize=12)

    count_total = int(summary_row["subjects_counted"])
    count_unit_label = _count_unit_label(summary_row.get("matrix_count_basis", summary_row.get("count_unit", "subject")))
    title = f"Name That Neutrino - {summary_row['method_name']} 5-Class Confusion Matrix"
    wrapped_title = textwrap.fill(title, width=56)
    subtitle = f"n={count_total} total {count_unit_label}    Accuracy={summary_row['accuracy']:.1%}"
    fig.suptitle(f"{wrapped_title}\n{subtitle}", fontsize=16, y=0.98)
    fig.subplots_adjust(top=0.80, right=0.88)

    threshold_text = "default" if pd.isna(summary_row.get("threshold")) else f"thr_{summary_row['threshold']:.2f}"
    filename = (
        f"{slugify(summary_row['method_name'])}__"
        f"{slugify(str(summary_row['mapping_type']))}__"
        f"{slugify(str(summary_row.get('subset_group', 'all')))}__"
        f"{slugify(threshold_text)}__5x5.png"
    )
    output_path = output_dir / filename
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_method_comparison(method_df: pd.DataFrame, output_path: Path) -> None:
    if method_df.empty:
        return

    subset = method_df[
        (method_df["subset_group"] == "full_dataset")
        & method_df["accuracy"].notna()
    ].copy()
    if subset.empty:
        return

    subset = subset.sort_values("accuracy", ascending=False).head(12)
    x_positions = np.arange(len(subset))
    width = 0.25

    fig, ax = plt.subplots(figsize=(max(10, len(subset) * 1.1), 6))
    ax.bar(x_positions - width, subset["accuracy"], width=width, label="Accuracy")
    ax.bar(x_positions, subset["balanced_accuracy"], width=width, label="Balanced Accuracy")
    ax.bar(x_positions + width, subset["f1"], width=width, label="F1")

    labels = [f"{row.method_name}\n({row.mapping_type})" for row in subset.itertuples()]
    ax.set_xticks(x_positions, labels=labels, rotation=35, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Score")
    ax.set_title("Method Comparison")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_threshold_curve(threshold_df: pd.DataFrame, output_path: Path) -> None:
    if threshold_df.empty:
        return

    subset = threshold_df[threshold_df["method_family"].isin(["Track Ratio Threshold", "Ensemble Average"])].copy()
    if subset.empty:
        return

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    metrics = [
        ("accuracy", "Accuracy"),
        ("f1", "F1"),
        ("track_recall", "Track Recall"),
        ("cascade_recall", "Cascade Recall"),
    ]

    for (metric_key, title), ax in zip(metrics, axes.flatten(), strict=True):
        for (method_family, mapping_type), group in subset.groupby(["method_family", "mapping_type"]):
            group = group.sort_values("threshold")
            label = f"{method_family} ({mapping_type})"
            ax.plot(group["threshold"], group[metric_key], marker="o", label=label)
        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.grid(alpha=0.3)

    axes[1, 0].set_xlabel("Threshold")
    axes[1, 1].set_xlabel("Threshold")
    axes[0, 0].legend(loc="best", fontsize=8)
    fig.suptitle("Threshold Curves", y=1.02)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_confidence_level_accuracy(confidence_df: pd.DataFrame, output_path: Path) -> None:
    if confidence_df.empty:
        return

    subset = confidence_df[confidence_df["analysis_type"] == "exact_confidence_accuracy"].copy()
    if subset.empty:
        return

    ordered_levels = [
        "Definitely Confident",
        "Mostly Confident",
        "Kind of/Somewhat Confident",
        "Not Really Confident",
        "Not at all Confident",
    ]
    subset["confidence_level"] = pd.Categorical(subset["confidence_level"], categories=ordered_levels, ordered=True)
    subset = subset.sort_values(["mapping_type", "confidence_level"])

    fig, ax = plt.subplots(figsize=(10, 5))
    width = 0.35
    positions = np.arange(len(ordered_levels))

    for index, mapping_type in enumerate(sorted(subset["mapping_type"].unique())):
        group = subset[subset["mapping_type"] == mapping_type].set_index("confidence_level").reindex(ordered_levels)
        offset = (-width / 2) if index == 0 else (width / 2)
        ax.bar(positions + offset, group["accuracy"], width=width, label=mapping_type.title())

    ax.set_xticks(positions, labels=ordered_levels, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title("Accuracy by Self-Reported Confidence")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_track_ratio_distribution(subject_votes_df: pd.DataFrame, output_path: Path) -> None:
    if subject_votes_df.empty:
        return

    subset = subject_votes_df[subject_votes_df["true_label"].notna() & subject_votes_df["track_ratio"].notna()].copy()
    if subset.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = np.linspace(0, 1, 11)
    for true_label, color in [("Track", "#1f77b4"), ("Cascade", "#ff7f0e")]:
        group = subset[subset["true_label"] == true_label]
        ax.hist(group["track_ratio"], bins=bins, alpha=0.55, label=true_label, color=color)
    ax.set_xlabel("Track Ratio")
    ax.set_ylabel("Subjects")
    ax.set_title("Track Ratio Distribution by True Label")
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_vote_margin_vs_accuracy(bin_df: pd.DataFrame, output_path: Path) -> None:
    if bin_df.empty:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    for mapping_type, group in bin_df.groupby("mapping_type"):
        group = group.sort_values("bin_midpoint")
        ax.plot(group["bin_midpoint"], group["accuracy"], marker="o", label=mapping_type.title())
    ax.set_xlabel("Vote Margin")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Vote Margin vs Accuracy")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
