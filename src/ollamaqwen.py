import argparse
import json
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd

from data import SEED, load_test, load_train
from evaluate import evaluate


MODEL_ID = "qwen2.5:1.5b"
MODEL_NAME = "Qwen2.5-1.5B-Instruct"
OLLAMA_URL = "http://127.0.0.1:11434/api/chat"
RESULTS_DIR = Path("results")
RESULT_PREFIX = "ollamaqwen"
LABELS = [0, 1]
MAX_NEW_TOKENS = 50
FEW_SHOT_PER_LABEL = 2
STRATEGIES = ("zero-shot", "few-shot")


def build_variants(df):

    p = df["pergunta"].fillna("").astype(str)
    r = df["resposta"].fillna("").astype(str)
    t = df["tema"].fillna("").astype(str)

    return {
        "pergunta": p,
        "tema_pergunta": t + " " + p,
        "resposta": r,
        "pergunta_resposta": p + " " + r,
        "tema_pergunta_resposta": t + " " + p + " " + r,
    }


def build_prompt(text, examples=None):

    # Identical base instructions for both strategies
    prompt = """
És um sistema de classificação binária de textos.

A tua tarefa é identificar a origem do texto.

Existem duas classes possíveis:

0 = Texto escrito por um humano.
1 = Texto gerado por um modelo de linguagem (LLM).

Analisa cuidadosamente as características linguísticas,
estruturais e semânticas do texto.

Não assumas que um texto é gerado por LLM apenas por
ser formal, correto ou bem estruturado.

Escolhe exclusivamente uma das duas classes.

"""

    # Few-shot demonstrations
    if examples is not None:

        prompt += "\nExemplos rotulados:\n\n"

        for text_example, label in examples:

            prompt += (
                f"Texto: {text_example}\n"
                f"Classe: {label}\n\n"
            )

    # Target text
    prompt += f"""
Texto a classificar:

{text}

Responde exclusivamente no seguinte formato JSON:

{{"label": 0}}

Substitui 0 pela classe prevista (0 ou 1).
"""

    return prompt


def generate(prompt):
    payload = {
        "model": MODEL_ID,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": 0, "num_predict": MAX_NEW_TOKENS},
    }
    request = Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urlopen(request, timeout=300) as response:
            result = json.load(response)
    except HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        raise SystemExit(f"Ollama returned HTTP {error.code}: {detail}") from error
    except (URLError, TimeoutError) as error:
        raise SystemExit(
            f"Could not reach Ollama at {OLLAMA_URL}: {error}. "
            "Check that the local Ollama server is running."
        ) from error

    return result["message"]["content"].strip()


def parse_prediction(response):

    try:

        # Extract JSON from response
        start = response.find("{")
        end = response.rfind("}")

        if start == -1 or end == -1:
            return -1

        content = response[start:end + 1]

        result = json.loads(content)

        label = int(result["label"])

        if label in LABELS:
            return label

    except (ValueError, KeyError, TypeError, json.JSONDecodeError):
        pass

    return -1


def select_demonstrations(train):
    demonstrations = train.groupby("label").sample(
        n=FEW_SHOT_PER_LABEL, random_state=SEED
    )
    return demonstrations.sample(frac=1, random_state=SEED)


def run_experiment(texts, y_test, variant, strategy, examples=None):
    print(f"{MODEL_NAME} | {variant} | {strategy}", flush=True)
    records = []
    start_time = time.perf_counter()

    for i, (text, true_label) in enumerate(zip(texts, y_test), start=1):
        response = generate(build_prompt(text, examples))
        prediction = parse_prediction(response)
        records.append({
            "text": text,
            "true_label": true_label,
            "predicted_label": prediction,
            "raw_response": response,
        })
        if i % 10 == 0:
            print(f"Processed {i}/{len(texts)} | Prediction: {prediction}", flush=True)

    elapsed = time.perf_counter() - start_time
    predictions = pd.DataFrame(records)
    y_pred = predictions["predicted_label"].to_numpy()
    metrics = evaluate(y_test, y_pred, labels=LABELS)
    metrics["invalid_predictions"] = int((y_pred == -1).sum())
    metrics["time_seconds"] = elapsed
    metrics["avg_time_per_sample"] = elapsed / len(texts)
    return metrics, predictions



parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument(
    "--smoke-test",
    action="store_true",
    help="Evaluate one test row per strategy without writing CSV files.",
    )
args = parser.parse_args()

train = select_demonstrations(load_train())
test = load_test()
if args.smoke_test:
    test = test.head(1)

train_variants = build_variants(train)
test_variants = build_variants(test)
variants = ("tema_pergunta_resposta",) if args.smoke_test else test_variants
y_test = test["label"].to_numpy()
rows = []
predictions = []

for variant in variants:
    for strategy in STRATEGIES:
        examples = None
        if strategy == "few-shot":
            examples = list(zip(train_variants[variant], train["label"]))

        metrics, samples = run_experiment(
            test_variants[variant], y_test, variant, strategy, examples
            )
        if args.smoke_test:
            print(samples[["true_label", "predicted_label", "raw_response"]].to_string(index=False))
            continue

        rows.append({
            "modelo": MODEL_NAME,
            "representacao": "llm",
            "classificador": strategy,
            "input_variant": variant,
            "hiperparametros": (
                f"strategy={strategy}; train_examples={len(examples or [])}; "
                f"backend=Ollama; model={MODEL_ID}"
            ),
            **metrics,
        })
        predictions.append(samples.assign(
            modelo=MODEL_NAME, strategy=strategy, input_variant=variant
            ))


RESULTS_DIR.mkdir(parents=True, exist_ok=True)
results = pd.DataFrame(rows)
results.to_csv(RESULTS_DIR / f"{RESULT_PREFIX}.csv", index=False)
pd.concat(predictions, ignore_index=True).to_csv(
    RESULTS_DIR / f"{RESULT_PREFIX}_predictions.csv", index=False
)
summary = results.set_index(["modelo", "classificador", "input_variant"])[
    ["accuracy", "macro_f1", "time_seconds", "invalid_predictions"]
].sort_index().round(4)
summary.to_csv(RESULTS_DIR / f"{RESULT_PREFIX}_summary.csv")
print(summary.to_string())
