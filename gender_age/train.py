"""Train a model: python -m gender_age.train --model mobilenet"""
import argparse

import keras
import pandas as pd

from . import config, data, models


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=["mobilenet", "baseline"], default="mobilenet")
    p.add_argument("--image-size", type=int, default=160)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--head-epochs", type=int, default=2, help="mobilenet: epochs with frozen backbone")
    p.add_argument("--epochs", type=int, default=8, help="main (fine-tuning) epochs")
    p.add_argument("--limit", type=int, help="use only N training images (quick check)")
    p.add_argument("--name", help="output name (default: the model type)")
    return p.parse_args()


def fit(model, train_ds, val_ds, epochs, learning_rate, path, phase):
    models.compile_model(model, learning_rate)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        verbose=2,
        callbacks=[
            keras.callbacks.ModelCheckpoint(path, monitor="val_loss", save_best_only=True),
            keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.3, patience=1),
            keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=3, restore_best_weights=True
            ),
        ],
    )
    return pd.DataFrame(history.history).assign(phase=phase)


def main():
    args = parse_args()
    name = args.name or args.model
    keras.utils.set_random_seed(config.SEED)
    config.MODEL_DIR.mkdir(exist_ok=True)
    config.HISTORY_DIR.mkdir(exist_ok=True)

    splits = data.load_splits()
    train, val = splits["train"], splits["val"]
    if args.limit:
        train, val = train.head(args.limit), val.head(args.limit)
    print({k: len(v) for k, v in splits.items()}, "training on", len(train), flush=True)
    train_ds = data.make_dataset(train, args.image_size, args.batch_size, training=True)
    val_ds = data.make_dataset(val, args.image_size, args.batch_size)

    path = str(config.model_path(name))
    age_stats = float(train["age"].mean()), float(train["age"].std())
    history = []
    if args.model == "baseline":
        model = models.build_baseline(args.image_size, *age_stats)
        history.append(fit(model, train_ds, val_ds, args.epochs, 1e-3, path, "train"))
    else:
        model = models.build_mobilenet(args.image_size, *age_stats)
        if args.head_epochs:
            history.append(fit(model, train_ds, val_ds, args.head_epochs, 1e-3, path, "head"))
        models.unfreeze(model)
        history.append(fit(model, train_ds, val_ds, args.epochs, 1e-4, path, "fine-tune"))

    # restore_best_weights leaves the best epoch of the last phase in memory.
    model.save(path)
    history = pd.concat(history, ignore_index=True)
    history.index = pd.RangeIndex(1, len(history) + 1, name="epoch")
    history.to_csv(config.HISTORY_DIR / f"{name}_history.csv")
    print("Saved", path)


if __name__ == "__main__":
    main()
