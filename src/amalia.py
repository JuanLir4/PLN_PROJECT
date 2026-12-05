"""#in-context learning: prendam a executar uma tarefa a partir de exemplos fornecidos 
diretamente no prompt, sem precisar treinar novamente o modelo ou alterar seus pesos."""

"""vamos comparar:
- zero-shot learning: modelo tenta classificar os dados apenas com o prompt
- few-show learning: modelo tenta classificar com o prompt e os exemplo
    
"""

from data import load_train, load_test
from evaluate import evaluate


import json
import time
from pathlib import Path

import pandas as pd
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig
)


MODEL_ID = "amalia-llm/AMALIA-9B-0626-SFT"

MODEL_NAME = "AMALIA"

VARIANTS = [
    # "pergunta",
    # "tema_pergunta",
    # "resposta",
    "pergunta_resposta",
    "tema_pergunta_resposta",
]

LABELS = [0, 1]

MAX_NEW_TOKENS = 50

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"



data = {
    "treino": load_train(),
    "teste": load_test(),
}

y_train = data["treino"]["label"].to_numpy()
y_test = data["teste"]["label"].to_numpy()


def build_variants(df):

    p = df["pergunta"].fillna("").astype(str)
    r = df["resposta"].fillna("").astype(str)
    t = df["tema"].fillna("").astype(str)

    return {
        # "pergunta": p,
        # "tema_pergunta": t + " " + p,
        # "resposta": r,
        "pergunta_resposta": p + " " + r,
        "tema_pergunta_resposta": t + " " + p + " " + r,
    }


X = {
    "treino": build_variants(data["treino"]),
    "teste": build_variants(data["teste"]),
}



print(f"Loading model: {MODEL_ID}")

if not torch.cuda.is_available():
    raise RuntimeError("Ativa uma GPU no Colab: Runtime > Change runtime type > T4 GPU")

quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float32,
    bnb_4bit_use_double_quant=False,
)

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=quantization_config,
    dtype=torch.float32,
    device_map="auto",
    trust_remote_code=True,
)

model.eval()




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
    messages = [{"role": "user", "content": prompt}]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )

    generated_tokens = outputs[0][inputs["input_ids"].shape[1]:]

    return tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    ).strip()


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




def run_experiment(
    X_train,
    X_test,
    y_train,
    y_test,
    variant,
    strategy,
    few_shot_examples=None,
):

    print("\n" + "=" * 70)
    print(f"MODEL: {MODEL_NAME}")
    print(f"VARIANT: {variant}")
    print(f"STRATEGY: {strategy}")
    print("=" * 70)

    examples = None

    if strategy == "zero-shot":
        examples = None

    elif strategy == "few-shot":

        if few_shot_examples is None:
            raise ValueError("Few-shot examples were not provided.")

        examples = few_shot_examples

    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    results = []

    start_time = time.time()

    for i, (text, true_label) in enumerate(
        zip(X_test.tolist(), y_test)
    ):

        prompt = build_prompt(
            text=text,
            examples=examples,
        )

        response = generate(prompt)

        prediction = parse_prediction(response)

        results.append({
            "text": text,
            "true_label": true_label,
            "predicted_label": prediction,
            "raw_response": response,
        })

        if (i + 1) % 10 == 0:

            print(
                f"Processed {i + 1}/{len(X_test)} "
                f"| Prediction: {prediction}"
            )

    elapsed_time = time.time() - start_time

    results_df = pd.DataFrame(results)

    # Invalid outputs are counted as incorrect
    y_pred = results_df["predicted_label"].to_numpy()

    # Evaluate only valid predictions, while preserving
    # invalid outputs as an additional incorrect category
    metrics = evaluate(
        y_test,
        y_pred,
        labels=LABELS,
    )

    metrics["invalid_predictions"] = int(
        (y_pred == -1).sum()
    )

    metrics["time_seconds"] = elapsed_time

    metrics["avg_time_per_sample"] = (
        elapsed_time / len(X_test)
    )

    return metrics, results_df



rows = []
predictions = []

STRATEGIES = [
    "zero-shot",
    # "few-shot",
]

for variant in VARIANTS:

    print(f"\n\nPROCESSING VARIANT: {variant}")

    X_train_variant = X["treino"][variant]
    X_test_variant = X["teste"][variant]

    for strategy in STRATEGIES:

        metrics, results_df = run_experiment(
            X_train=X_train_variant,
            X_test=X_test_variant,
            y_train=y_train,
            y_test=y_test,
            variant=variant,
            strategy=strategy,
        )

        meta = {
            "modelo": MODEL_NAME,
            "representacao": "llm",
            "classificador": strategy,
            "input_variant": variant,
            "hiperparametros": (
                f"strategy={strategy}; "
                f"train_examples={len(y_train) if strategy == 'few-shot' else 0}"
            ),
        }

        rows.append({
            **meta,
            **metrics,
        })

        predictions.append(
            results_df.assign(
                modelo=MODEL_NAME,
                strategy=strategy,
                input_variant=variant,
            )
        )



res = pd.DataFrame(rows)

res.to_csv(
    RESULTS_DIR / "amalia.csv",
    index=False,
)

pred_df = pd.concat(
    predictions,
    ignore_index=True,
)

pred_df.to_csv(
    RESULTS_DIR / "amalia_predictions.csv",
    index=False,
)



summary = (
    res.groupby(
        [
            "modelo",
            "classificador",
            "input_variant",
        ]
    )[
        [
            "accuracy",
            "macro_f1",
            "time_seconds",
            "invalid_predictions",
        ]
    ]
    .mean()
    .round(4)
)

print("\nFINAL AMALIA RESULTS")
print(summary)

summary.to_csv(
    RESULTS_DIR / "amalia_summary.csv"
)
