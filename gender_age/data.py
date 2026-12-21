"""Label cleaning, splitting and tf.data input pipelines."""
import hashlib

import numpy as np
import pandas as pd
import tensorflow as tf

from . import config


def drop_duplicate_images(df, digests):
    """Keep one copy of each image; drop images whose copies disagree on labels."""
    df = df.assign(_digest=list(digests))
    groups = df.groupby("_digest")
    consistent = (groups["gender"].transform("nunique") == 1) & (
        groups["age"].transform("nunique") == 1
    )
    return df[consistent].drop_duplicates("_digest").drop(columns="_digest")


def split(df, val=config.VAL_FRACTION, holdout=config.HOLDOUT_FRACTION, seed=config.SEED):
    """Split into train/val/holdout, stratified by gender and age group."""
    rng = np.random.default_rng(seed)
    bins = pd.cut(df["age"], config.AGE_BINS, labels=False)
    parts = {"train": [], "val": [], "holdout": []}
    for _, index in df.groupby([df["gender"], bins]).groups.items():
        index = rng.permutation(np.asarray(index))
        n_val, n_hold = round(len(index) * val), round(len(index) * holdout)
        parts["val"].extend(index[:n_val])
        parts["holdout"].extend(index[n_val : n_val + n_hold])
        parts["train"].extend(index[n_val + n_hold :])
    return {k: df.loc[rng.permutation(v)].reset_index(drop=True) for k, v in parts.items()}


def load_splits():
    df = pd.read_csv(config.TRAIN_CSV)
    digests = [
        hashlib.md5((config.DATA_DIR / p).read_bytes()).hexdigest() for p in df["full_path"]
    ]
    return split(drop_duplicate_images(df, digests))


def load_image(path, size):
    image = tf.image.decode_jpeg(tf.io.read_file(path), channels=3)
    image = tf.image.resize(image, (size, size), antialias=True)
    return tf.cast(tf.clip_by_value(tf.round(image), 0, 255), tf.uint8)


def make_dataset(df, size, batch_size=64, training=False):
    """Yield (images in 0-255, targets) batches, or only images if df has no labels."""
    paths = [str(config.DATA_DIR / p) for p in df["full_path"]]
    labelled = "gender" in df.columns
    items = (paths,)
    if labelled:
        items += (
            {
                "gender_output": df["gender"].to_numpy("float32")[:, None],
                "age_output": df["age"].to_numpy("float32")[:, None],
            },
        )
    ds = tf.data.Dataset.from_tensor_slices(items)
    if training:
        ds = ds.shuffle(len(df), seed=config.SEED, reshuffle_each_iteration=True)

    def load(path, *targets):
        image = tf.cast(load_image(path, size), tf.float32)
        return (image, *targets) if targets else image

    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)
