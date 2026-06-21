from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def main() -> None:
    output_dir = Path("outputs")
    summaries = []

    for summary_path in output_dir.glob("summary_*.json"):
        with summary_path.open("r", encoding="utf-8") as file:
            summary = json.load(file)
        summaries.append(summary)

    latest_by_model = {}
    for summary in sorted(summaries, key=lambda item: item["run_name"]):
        latest_by_model[summary["model"]] = summary

    rows = []
    for model_name in ["cnn", "vit", "hybrid"]:
        summary = latest_by_model[model_name]
        rows.append(
            {
                "model": model_name,
                "run_name": summary["run_name"],
                "parameters": summary["parameters"],
                "best_val_accuracy": summary["best_val_accuracy"],
                "test_accuracy": summary["test_accuracy"],
                "training_seconds": summary["training_seconds"],
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(output_dir / "model_comparison.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
