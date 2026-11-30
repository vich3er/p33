"""
Leakage-aware hyperparameter search for the Credit Risk API.

Run with the API already running:
    python train_and_tune.py --trials 3

The script selects configurations using VALIDATION PR-AUC only.
It never uses test metrics to choose a model. The API currently computes
test metrics for reporting, but these are deliberately ignored here.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import requests
from sklearn.model_selection import ParameterSampler

SEED = 42

# Small, practical search spaces. Increase --trials for a wider search.
SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "random_forest": {
        "n_estimators": [200, 300, 500],
        "max_depth": [8, 12, 16, None],
        "min_samples_leaf": [2, 3, 5],
        "class_weight": ["balanced", None],
    },
    "lightgbm": {
        "n_estimators": [500, 800, 1200],
        "learning_rate": [0.03, 0.05, 0.07],
        "num_leaves": [15, 31, 63],
        "max_depth": [5, 8, -1],
        "class_weight": ["balanced", None],
    },
    "xgboost": {
        "n_estimators": [500, 800, 1200],
        "learning_rate": [0.03, 0.05, 0.07],
        "max_depth": [3, 5, 7],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "scale_pos_weight": [1.0, 2.0, 3.6, 5.0],
    },
    "mlp": {
        "hidden_layers": [[64, 32], [128, 64], [128, 64, 32]],
        "learning_rate": [0.0005, 0.001, 0.003],
        "epochs": [25, 40, 60],
        "batch_size": [128, 256],
        # Note: current project adapter uses sklearn MLPClassifier.
        # Its "dropout" parameter is not implemented and is intentionally omitted.
    },
}

BASELINES = [
    {
        "name": "logistic_regression_baseline",
        "model_type": "logistic_regression",
        "params": {"max_iter": 1500, "class_weight": "balanced"},
    },
    {
        "name": "dummy_baseline",
        "model_type": "dummy",
        "params": {"strategy": "prior"},
    },
]


def api_request(
    session: requests.Session,
    method: str,
    url: str,
    *,
    payload: dict | None = None,
    timeout: int = 3600,
) -> dict:
    response = session.request(
        method, url, json=payload, timeout=timeout
    )
    if not response.ok:
        raise RuntimeError(
            f"{method} {url} failed ({response.status_code}): "
            f"{response.text[:1500]}"
        )
    if response.status_code == 204 or not response.content:
        return {}
    return response.json()


def train_one(
    session: requests.Session,
    api: str,
    name: str,
    model_type: str,
    params: dict,
) -> dict:
    payload = {
        "name": name,
        "model_type": model_type,
        "params": params,
    }
    return api_request(
        session, "POST", f"{api}/train",
        payload=payload, timeout=3600
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Tune and train all credit-risk model families through FastAPI."
    )
    parser.add_argument("--api", default="http://127.0.0.1:8000")
    parser.add_argument(
        "--trials", type=int, default=3,
        help="Random configurations per model family (default: 3)."
    )
    parser.add_argument(
        "--metric", choices=["pr_auc", "roc_auc"], default="pr_auc",
        help="Validation metric used to select each model's parameters."
    )
    parser.add_argument(
        "--skip-baselines", action="store_true",
        help="Do not train Logistic Regression and Dummy baselines."
    )
    args = parser.parse_args()

    if args.trials < 1:
        parser.error("--trials must be at least 1")

    api = args.api.rstrip("/")
    session = requests.Session()

    try:
        health = api_request(session, "GET", f"{api}/health", timeout=10)
        print(f"API is available: {health}")
    except Exception as exc:
        print(f"Cannot reach API at {api}: {exc}")
        print("Start it first: uvicorn api.main:app --host 127.0.0.1 --port 8000")
        return 1

    all_results: dict[str, Any] = {
        "selection_metric": f"validation_{args.metric}",
        "trials_per_model": args.trials,
        "models": {},
        "baselines": [],
        "best_overall": None,
    }

    best_candidates = []

    for model_type, space in SEARCH_SPACES.items():
        print(f"\n{'=' * 68}\nTUNING {model_type.upper()}\n{'=' * 68}")
        candidates = list(ParameterSampler(
            space, n_iter=args.trials, random_state=SEED
        ))
        trial_results = []

        for trial_no, params in enumerate(candidates, start=1):
            trial_name = f"search_{model_type}_{trial_no:02d}"
            print(f"\n[{trial_no}/{len(candidates)}] {trial_name}")
            print("Parameters:", json.dumps(params, ensure_ascii=False))

            try:
                result = train_one(
                    session, api, trial_name, model_type, params
                )
                validation = result["metrics"]["validation"]
                score = float(validation[args.metric])
                trial_results.append({
                    "name": trial_name,
                    "params": params,
                    "validation_metrics": validation,
                    "selection_score": score,
                })
                print(
                    f"Validation {args.metric}: {score:.5f} | "
                    f"ROC-AUC: {validation.get('roc_auc', float('nan')):.5f} | "
                    f"PR-AUC: {validation.get('pr_auc', float('nan')):.5f}"
                )
            except Exception as exc:
                print(f"FAILED: {exc}")
                trial_results.append({
                    "name": trial_name,
                    "params": params,
                    "error": str(exc),
                })

        successful = [
            item for item in trial_results
            if "selection_score" in item
        ]
        if not successful:
            print(f"No successful trials for {model_type}; skipping.")
            all_results["models"][model_type] = {
                "trials": trial_results,
                "status": "FAILED",
            }
            continue

        # Higher PR-AUC / ROC-AUC is better.
        best = max(successful, key=lambda item: item["selection_score"])
        final_name = f"{model_type}_tuned"
        print(
            f"\nBest {model_type}: {best['selection_score']:.5f}; "
            f"retraining as {final_name}"
        )

        try:
            final_result = train_one(
                session, api, final_name, model_type, best["params"]
            )
            final_validation = final_result["metrics"]["validation"]
            all_results["models"][model_type] = {
                "status": "SUCCESS",
                "best_params": best["params"],
                "selected_trial_score": best["selection_score"],
                "final_model_name": final_name,
                "validation_metrics": final_validation,
                "test_metrics_report_only": final_result["metrics"]["test"],
                "trials": trial_results,
            }
            best_candidates.append({
                "model_type": model_type,
                "model_name": final_name,
                "score": float(final_validation[args.metric]),
                "validation_metrics": final_validation,
            })

            # Remove temporary search models; keep only the final tuned model.
            for item in successful:
                try:
                    api_request(
                        session, "DELETE",
                        f"{api}/models/{item['name']}", timeout=30
                    )
                except Exception as cleanup_error:
                    print(
                        f"Warning: could not remove {item['name']}: "
                        f"{cleanup_error}"
                    )
        except Exception as exc:
            print(f"Final training failed for {model_type}: {exc}")
            all_results["models"][model_type] = {
                "status": "FINAL_TRAINING_FAILED",
                "best_params": best["params"],
                "trials": trial_results,
                "error": str(exc),
            }

    if not args.skip_baselines:
        print(f"\n{'=' * 68}\nTRAINING BASELINES\n{'=' * 68}")
        for baseline in BASELINES:
            try:
                result = train_one(
                    session, api, baseline["name"],
                    baseline["model_type"], baseline["params"]
                )
                all_results["baselines"].append({
                    "name": baseline["name"],
                    "status": "SUCCESS",
                    "validation_metrics": result["metrics"]["validation"],
                    "test_metrics_report_only": result["metrics"]["test"],
                })
                print(f"Trained {baseline['name']}")
            except Exception as exc:
                all_results["baselines"].append({
                    "name": baseline["name"],
                    "status": "FAILED",
                    "error": str(exc),
                })
                print(f"Baseline failed ({baseline['name']}): {exc}")

    if best_candidates:
        all_results["best_overall"] = max(
            best_candidates, key=lambda item: item["score"]
        )

    output = Path("tuning_results.json")
    output.write_text(
        json.dumps(all_results, indent=2, ensure_ascii=False, default=str),
        encoding="utf-8",
    )

    print(f"\n{'=' * 68}\nFINISHED\n{'=' * 68}")
    for kind, result in all_results["models"].items():
        if result.get("status") == "SUCCESS":
            print(
                f"{kind:18s} -> {result['final_model_name']:22s} "
                f"validation {args.metric}="
                f"{result['validation_metrics'][args.metric]:.5f}"
            )
        else:
            print(f"{kind:18s} -> {result.get('status')}")

    if all_results["best_overall"]:
        best = all_results["best_overall"]
        print(
            f"\nBest overall by validation {args.metric}: "
            f"{best['model_name']} ({best['score']:.5f})"
        )

    print(f"\nFull report: {output.resolve()}")
    print(f"Saved models can be listed at {api}/models")
    print(
        "\nReminder: choose using validation metrics only. "
        "The test metrics in the report are for final reporting, "
        "not hyperparameter selection."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
