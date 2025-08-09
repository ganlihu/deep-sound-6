"""
10-fold experiment for the DeepSound architecture (paper-aligned).
"""

# ── 环境变量必须写在 TensorFlow import 之前 ──────────────────────────
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"          # 只保留 WARNING+
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "1,2")   # 如需 GPU-0 删此行

import logging
import random
import numpy as np
import tensorflow as tf
from tensorflow import keras

# 让 TF 按需申请显存，而不是一次性吃满
for g in tf.config.list_physical_devices("GPU"):
    tf.config.experimental.set_memory_growth(g, True)

from models.deep_sound import DeepSound
from data.make_dataset import main as make_dataset
from experiments.base import Experiment
from experiments.settings import random_seed
from features.feature_factories import FeatureFactory_RawAudioData
from yaer.base import experiment

logger = logging.getLogger("yaer")

CLASSES = ["bite", "chew", "chew-bite", "other"]
CLASS2IDX = {c: i for i, c in enumerate(CLASSES)}


def encode_labels(y_nested):
    """string → int"""
    y_enc = {}
    for ds, segs in y_nested.items():
        y_enc[ds] = {}
        for seg, labels in segs.items():
            y_enc[ds][seg] = [CLASS2IDX[lbl] for lbl in labels]
    return y_enc


def get_model_instance(_):
    """Factory returning a fresh DeepSound"""
    return DeepSound(
        window_len=1800,
        num_classes=len(CLASSES),
        n_epochs=10,
        batch_size=10,
        training_reshape=True,
        set_sample_weights=True,
        feature_scaling=True,
    )


@experiment()
def deep_sound():
    """Main entry point – 10-fold CV."""
    random.seed(random_seed)
    np.random.seed(random_seed)
    keras.utils.set_random_seed(random_seed)

    # ---------- dataset ----------
    X_raw, y_raw = make_dataset(
        data_source_names=["jm2020"],
        audio_sampling_frequency=6000,
        window_width=0.3,
        window_overlap=0.5,
        label_overlapping_threshold=0.4,
        invalidate_cache=False,
    )
    y_encoded = encode_labels(y_raw)

    # ---------- experiment ----------
    exp = Experiment(
        get_model_instance,
        FeatureFactory_RawAudioData,
        X_raw,
        y_encoded,
        window_width=0.3,
        window_overlap=0.5,
        name="deep_sound",
        manage_sequences=True,
        use_raw_data=True,
        no_event_class="other",
        n_folds=10,
        model_parameters_grid=[{}],   # 至少一个空组合
    )
    exp.run()