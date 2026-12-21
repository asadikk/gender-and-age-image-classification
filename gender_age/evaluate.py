"""Score a model on the holdout split: python -m gender_age.evaluate --model mobilenet"""
import argparse
import json

import keras
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config, data


def compute_metrics(gender, age, p_male, age_pred):
    gender, age = np.asarray(gender), np.asarray(age)
    pred = (np.asarray(p_male) >= 0.5).astype(int)
    error = np.abs(np.asarray(age_pred) - age)
    recall = {n: float((pred[gender == g] == g).mean()) for g, n in config.GENDER_NAMES.items()}
    return {
        "images": int(len(gender)),
        "gender_accuracy": float((pred == gender).mean()),
        "gender_balanced_accuracy": float(np.mean(list(recall.values()))),
        "female_recall": recall["female"],
        "male_recall": recall["male"],
        "age_mae": float(error.mean()),
        "age_median_error": float(np.median(error)),
        "age_within_5_years": float((error <= 5).mean()),
        "age_within_10_years": float((error <= 10).mean()),
    }


def by_age_group(df):
    groups = pd.cut(df["age"], config.AGE_BINS, labels=config.AGE_BIN_NAMES)
    return (
        pd.DataFrame(
            {
                "group": groups,
                "age_mae": (df["age_pred"] - df["age"]).abs(),
                "gender_accuracy": (df["p_male"] >= 0.5) == df["gender"],
            }
        )
        .groupby("group", observed=True)
        .agg(images=("age_mae", "size"), age_mae=("age_mae", "mean"),
             gender_accuracy=("gender_accuracy", "mean"))
    )


def plot(df, groups, history, path):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2), constrained_layout=True)
    ax[0].plot(history.index, history["age_output_mae"], marker="o", label="train")
    ax[0].plot(history.index, history["val_age_output_mae"], marker="o", label="validation")
    ax[0].set(title="Age error during training", xlabel="Epoch", ylabel="MAE (years)")
    ax[0].legend(frameon=False)
    ax[1].scatter(df["age"], df["age_pred"], s=5, alpha=0.25, linewidths=0)
    ax[1].plot([0, 100], [0, 100], color="black", linewidth=1)
    ax[1].set(title="Predicted vs labelled age (holdout)", xlabel="Labelled age",
              ylabel="Predicted age", xlim=(0, 100), ylim=(0, 100))
    ax[2].bar(groups.index.astype(str), groups["age_mae"])
    ax[2].set(title="Age error by age group (holdout)", xlabel="Labelled age", ylabel="MAE (years)")
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="mobilenet", help="name used when training")
    args = p.parse_args()
    plt.switch_backend("Agg")  # write files only, no window
    config.RESULTS_DIR.mkdir(exist_ok=True)

    splits = data.load_splits()
    df = splits["holdout"]
    model = keras.models.load_model(config.model_path(args.model))
    out = model.predict(data.make_dataset(df, model.input_shape[1]), verbose=0)
    df = df.assign(p_male=out["gender_output"].ravel(), age_pred=out["age_output"].ravel())

    metrics = compute_metrics(df["gender"], df["age"], df["p_male"], df["age_pred"])
    # What you would score by always answering "male" and the median training age.
    metrics["constant_guess"] = compute_metrics(
        df["gender"], df["age"], np.ones(len(df)),
        np.full(len(df), splits["train"]["age"].median()),
    )
    groups = by_age_group(df)
    out_base = config.RESULTS_DIR / args.model
    out_base.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    groups.to_csv(config.RESULTS_DIR / f"{args.model}_by_age.csv")
    history_path = config.HISTORY_DIR / f"{args.model}_history.csv"
    if history_path.exists():
        plot(df, groups, pd.read_csv(history_path, index_col="epoch"), out_base.with_suffix(".png"))
    print(json.dumps(metrics, indent=2))
    print(groups.round(3))


if __name__ == "__main__":
    main()
