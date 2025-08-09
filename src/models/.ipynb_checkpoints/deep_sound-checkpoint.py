"""
DeepSound: CNN + GRU (+ 可选 FNN) for jaw-movement classification
"""

from typing import List, Sequence, Tuple, Union
import numpy as np
from tensorflow import keras
from tensorflow.keras import layers


class DeepSound(keras.Model):
    def __init__(
        self,
        window_len: int,
        num_classes: int,
        handcraft_dim: int | None = None,
        n_epochs: int = 500,
        batch_size: int = 8,
        set_sample_weights: bool = True,
        **kwargs,
    ):
        # ----------------------------------------------------------
        # 吃掉不会被 keras.Model 支持的多余 kwargs，以防报错
        self.training_reshape = kwargs.pop("training_reshape", True)
        self.feature_scaling = kwargs.pop("feature_scaling", True)
        # ----------------------------------------------------------

        # --------- 保存超参 ---------
        self.window_len = int(window_len)
        self.num_classes = int(num_classes)
        self.handcraft_dim = None if handcraft_dim in (None, 0) else int(handcraft_dim)
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.set_sample_weights = set_sample_weights

        # --------- 构建网络 ---------
        wave_in = keras.Input(shape=(None, self.window_len, 1), name="wave")

        x = layers.TimeDistributed(layers.Conv1D(32, 5, activation="relu", padding="same"))(wave_in)
        x = layers.TimeDistributed(layers.MaxPool1D(4))(x)
        x = layers.TimeDistributed(layers.Conv1D(64, 3, activation="relu", padding="same"))(x)
        x = layers.TimeDistributed(layers.MaxPool1D(4))(x)
        x = layers.TimeDistributed(layers.Flatten())(x)  # (t, conv_feat)

        # 可选 FNN 手工特征分支
        if self.handcraft_dim:
            hc_in = keras.Input(shape=(None, self.handcraft_dim), name="handcraft")
            h = layers.TimeDistributed(layers.Dense(64, activation="relu"))(hc_in)
            merged = layers.Concatenate(axis=-1)([x, h])
            inputs = [wave_in, hc_in]
        else:
            merged = x
            inputs = wave_in

        g = layers.GRU(64, return_sequences=True)(merged)
        out = layers.TimeDistributed(layers.Dense(self.num_classes, activation="softmax"))(g)

        super().__init__(inputs=inputs, outputs=out, **kwargs)

        self.compile(optimizer="adam",
                     loss="categorical_crossentropy",
                     metrics=["accuracy"])

    # ------------------------------------------------------------------
    # padding helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _pad_seq(arr_list: list[np.ndarray], pad_axis: int, pad_value=0.0) -> np.ndarray:
        max_len = max(a.shape[pad_axis] for a in arr_list)
        padded = []
        for a in arr_list:
            pad_width = [(0, 0)] * a.ndim
            pad_width[pad_axis] = (0, max_len - a.shape[pad_axis])
            padded.append(np.pad(a, pad_width, constant_values=pad_value))
        return np.asarray(padded, dtype="float32")

    @staticmethod
    def _pad_labels(labels: List[Sequence[int]], n_cls: int) -> np.ndarray:
        max_len = max(len(l) for l in labels)
        filled = []
        for l in labels:
            seq = list(l) + [n_cls - 1] * (max_len - len(l))  # 最后一类做 no-event
            filled.append(keras.utils.to_categorical(seq, num_classes=n_cls))
        return np.asarray(filled, dtype="float32")

    # ------------------------------------------------------------------
    # internal: format inputs to dict
    # ------------------------------------------------------------------
    def _prepare_inputs(
        self,
        X: Union[
            List[List[np.ndarray]],
            Tuple[List[List[np.ndarray]], List[List[np.ndarray]]],
        ]
    ):
        if self.handcraft_dim:
            waves, hcs = X  # type: ignore
        else:
            waves, hcs = X, None  # type: ignore

        wav_arr = self._pad_seq([np.stack(r, axis=0) for r in waves], 0)
        if hcs is not None:
            hc_arr = self._pad_seq([np.stack(r, axis=0) for r in hcs], 0)
            return {"wave": wav_arr, "handcraft": hc_arr}
        return {"wave": wav_arr}

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    def fit(self, X, y, **kwargs):
        X_dict = self._prepare_inputs(X)
        y_arr = self._pad_labels(y, self.num_classes)

        sample_w = (
            (y_arr.sum(axis=-1) > 0).astype("float32") if self.set_sample_weights else None
        )

        super().fit(
            X_dict,
            y_arr,
            epochs=self.n_epochs,
            batch_size=self.batch_size,
            verbose=2,
            sample_weight=sample_w,
            **kwargs,
        )

        # 供外部脚本使用的类别索引（去掉 no-event）
        self.classes_ = list(range(self.num_classes - 1))

    def predict(self, X_single, **kwargs):
        """
        X_single 可以是
        • List[np.ndarray]  —— 单条录音的窗口列表
        • List[List[np.ndarray]] —— 批量录音
        • 若使用手工特征，则为对应二元组
        """
        # 如果是单条录音且最外层元素就是 window，本地补一层 batch
        if X_single and isinstance(X_single[0], np.ndarray):
            X_single = [X_single]  # type: ignore

        X_dict = self._prepare_inputs(X_single)  # type: ignore
        probs = super().predict(X_dict, verbose=0, **kwargs)[0]  # (t, n_cls)
        return probs.argmax(axis=-1)