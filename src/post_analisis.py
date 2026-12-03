from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

RESULTS = Path(__file__).resolve().parents[1] / "results"
CLASSIFIERS = {"linear_svm": "Linear SVM", "logreg": "Logistic Regression"}


def main():
    scores = pd.read_csv(RESULTS / "embeddings_cv.csv")
    scores = scores[scores["classificador"].isin(CLASSIFIERS)]
    config = ["modelo", "input_variant", "hiperparametros"]
    paired = scores.pivot(index=config, columns="classificador", values=["accuracy", "macro_f1"])
    if (
        paired.empty
        or set(paired.columns.get_level_values("classificador")) != set(CLASSIFIERS)
        or paired.isna().any().any()
    ):
        raise ValueError("Both classifiers need a score for every embedding configuration.")

    figures = RESULTS / "figures"
    figures.mkdir(exist_ok=True)
    for metric, title in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1")]:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.boxplot([paired[metric][name] for name in CLASSIFIERS])
        ax.set_xticks([1, 2], list(CLASSIFIERS.values()))
        ax.set_ylabel(title)
        ax.set_title(f"{title} classifyer (n={len(paired)} groups)")
        ax.set_ylim(0.4, 0.8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(figures / f"boxplot_{metric}_embeddings.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    main()
