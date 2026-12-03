
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sentence_transformers import SentenceTransformer

from data import load_train, load_test
from evaluate import evaluate


MODELS = {
    "serafim_100m": {
        "hf_id": "PORTULAN/serafim-100m-portuguese-pt-sentence-encoder",
        "batch_size": 32,
    },
    "serafim_335m": {
        "hf_id": "PORTULAN/serafim-335m-portuguese-pt-sentence-encoder",
        "batch_size": 16,
    },
    "serafim_900m": {
        "hf_id": "PORTULAN/serafim-900m-portuguese-pt-sentence-encoder",
        "batch_size": 8,
    },
}

VARIANTS = [
    "pergunta",
    "tema_pergunta",
    "resposta",
    "pergunta_resposta",
    "tema_pergunta_resposta",
]

C_VALUES = [0.001, 0.01, 0.1]

Path("embeddings").mkdir(parents=True, exist_ok=True)
Path("results").mkdir(parents=True, exist_ok=True)

data = {
    "treino": load_train(),
    "teste" :load_test()
}


y = data["treino"]["label"].to_numpy()
yTeste = data["teste"]["label"].to_numpy()
X = {}


rows, preds = [], []

for model_name, config in MODELS.items():

    print(f"\n{'=' * 60}")
    print(f"MODEL: {model_name}")
    print(f"{'=' * 60}")

    encoder = None

    for variant in VARIANTS:

        # Build input text (train and test):
        for d in data:
            p = data[d]["pergunta"].astype(str)
            r = data[d]["resposta"].astype(str)
            t = data[d]["tema"].astype(str)

            texts = {
                "pergunta": p,
                "tema_pergunta": t + " " + p,
                "resposta": r,
                "pergunta_resposta": p + " " + r,
                "tema_pergunta_resposta": t + " " + p + " " + r,
            }[variant]

            # Embedding cache
            path = Path("embeddings") / f"{model_name}_{variant}_{d}.npy"

            if path.exists():
                print(f"\nLoading cached embeddings: {path}")
                emb = np.load(path)

            else:
                if encoder is None:
                    print(f"\nLoading model: {config['hf_id']}")
                    encoder = SentenceTransformer(config["hf_id"])

                print(f"Generating embeddings: {variant}")

                emb = encoder.encode(
                    texts.tolist(),
                    batch_size=config["batch_size"],
                    show_progress_bar=True,
                    convert_to_numpy=True,
                )

                np.save(path, emb)

            X[d] = emb[:len(data[d])] 

        # Classification experiments
        for C in C_VALUES:
            classifiers = {
                "logreg": LogisticRegression(C=C, max_iter=2000),
                "linear_svm": LinearSVC(C=C, max_iter=2000, dual=False, random_state=42),
            }
            for classifier_name, classifier in classifiers.items():
                clf = make_pipeline(
                    StandardScaler(),
                    classifier,
                )

                clf.fit(X["treino"], y)

                y_pred = clf.predict(X["teste"])

                m = evaluate(
                    yTeste,
                    y_pred,
                    labels=[0, 1],
                )

                rows.append({
                    "modelo": model_name,
                    "representacao": "embedding",
                    "classificador": classifier_name,
                    "input_variant": variant,
                    "accuracy": m["accuracy"],
                    "macro_f1": m["macro_f1"],
                    "hiperparametros": f"C={C}",
                })

                preds.append({
                    "modelo": model_name,
                    "classificador": classifier_name,
                    "input_variant": variant,
                    "hiperparametros": f"C={C}",
                    "y_true": yTeste,
                    "y_pred": y_pred,
                    })

# Save results
res = pd.DataFrame(rows)
res.to_csv("results/embeddings_cv.csv", index=False)

pred_df = pd.DataFrame(preds)
pred_df.to_csv(
    "results/embeddings_cv_predictions.csv",
    index=False,
)

# Summary
summary = (
    res.groupby(
        ["modelo", "classificador", "input_variant", "hiperparametros"]
    )[["accuracy", "macro_f1"]]
    .agg(["mean", "std"])
    .round(3)
)

print("\nFINAL RESULTS")
print(summary)
