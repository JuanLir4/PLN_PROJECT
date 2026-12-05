from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RES = Path(__file__).resolve().parents[1] / "results"
FIG = RES / "figures"
COLORS = {
    "TF-IDF": "#4C72B0",
    "Handcrafted": "#DD8452",
    "Embeddings": "#55A868",
    "LLM": "#C44E52",
}
RESULT_FILES = [
    ("TF-IDF", "classical_cv.csv"),
    ("Handcrafted", "handcrafted_cv.csv"),
    ("Embeddings", "embeddings_cv.csv"),
    ("LLM", "ollamaqwen.csv"),
    ("LLM", "amalia.csv"),
]
METRICS = ["accuracy", "macro_f1"]
RESULT_COLUMNS = [
    "modelo",
    "classificador",
    "input_variant",
    "hiperparametros",
    *METRICS,
]
CONFIG_COLUMNS = [
    "familia",
    "modelo",
    "classificador",
    "input_variant",
    "hiperparametros",
]


def load_results():
    frames = []

    for family, filename in RESULT_FILES:
        path = RES / filename
        if not path.is_file():
            raise FileNotFoundError(f"Missing results file: {path}")

        frame = pd.read_csv(path)
        missing_columns = set(RESULT_COLUMNS).difference(frame.columns)
        if missing_columns:
            missing = ", ".join(sorted(missing_columns))
            raise ValueError(f"{path} is missing required columns: {missing}")

        frame = frame[RESULT_COLUMNS].copy()
        frame["familia"] = family
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def summarize_results(results):
    grouped = (
        results.groupby(CONFIG_COLUMNS, dropna=False)[METRICS]
        .agg(["mean", "std"])
    )
    grouped.columns = [f"{metric}_{stat}" for metric, stat in grouped.columns]
    grouped = grouped.reset_index()
    grouped[["accuracy_std", "macro_f1_std"]] = grouped[
        ["accuracy_std", "macro_f1_std"]
    ].fillna(0)

    best_indices = grouped.groupby(["familia", "modelo"])[
        "macro_f1_mean"
    ].idxmax()
    best = grouped.loc[best_indices].copy()
    best["label"] = best.apply(
        lambda row: (
            f"{row.modelo} [{row.classificador}; {row.input_variant}]"
        ),
        axis=1,
    )
    return best.sort_values("macro_f1_mean", ascending=True).reset_index(drop=True)


def plot_metric(best, metric, title, filename):
    fig, ax = plt.subplots(figsize=(10, 0.5 * len(best) + 1.5))
    y = np.arange(len(best))
    ax.barh(
        y,
        best[f"{metric}_mean"],
        xerr=best[f"{metric}_std"],
        color=[COLORS[family] for family in best["familia"]],
        capsize=3,
    )
    for yi, value in zip(y, best[f"{metric}_mean"]):
        ax.text(value + 0.01, yi, f"{value:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(best["label"], fontsize=8)
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{title} (média ± desvio entre execuções)")
    ax.set_title(title)
    ax.legend(
        [
            plt.Rectangle((0, 0), 1, 1, color=color)
            for color in COLORS.values()
        ],
        COLORS.keys(),
        loc="lower right",
        fontsize=8,
    )
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output = FIG / f"{filename}.png"
    fig.savefig(output, dpi=300)
    plt.close(fig)
    print(f"salvo: {output}")


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    best = summarize_results(load_results())

    columns = [
        "familia",
        "modelo",
        "classificador",
        "input_variant",
        "hiperparametros",
        "accuracy_mean",
        "accuracy_std",
        "macro_f1_mean",
        "macro_f1_std",
    ]
    print(best[columns].round(3).to_string(index=False))
    best.round(3).to_csv(RES / "best_per_model.csv", index=False)

    plot_metric(best, "macro_f1", "Macro-F1", "macro_f1")
    plot_metric(best, "accuracy", "Accuracy", "accuracy")


if __name__ == "__main__":
    main()
