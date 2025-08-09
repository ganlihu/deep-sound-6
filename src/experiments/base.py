import os
import logging
import pickle
from glob import glob
from datetime import datetime as dt
import hashlib
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterGrid, StratifiedKFold
import sed_eval
import dcase_util

from data.utils import windows2events
from experiments import settings
from experiments.utils import set_random_init

logger = logging.getLogger("yaer")


class Experiment:
    """
    Base class for audio-only experiments (IMU removed).
    """

    def __init__(
        self,
        model_factory,
        features_factory,
        X,
        y,
        window_width,
        window_overlap,
        name,
        audio_sampling_frequency=6000,
        no_event_class="other",
        manage_sequences=False,
        model_parameters_grid=None,
        use_raw_data=False,
        quantization=None,
        data_augmentation=False,
        n_folds=10,
    ):
        if model_parameters_grid is None:
            model_parameters_grid = {}

        # ─── attributes ──────────────────────────────────────────────
        self.timestamp = dt.now().strftime("%Y%m%d_%H%M%S")
        self.model_factory = model_factory
        self.features_factory = features_factory
        self.X = X
        self.y = y
        self.window_width = window_width
        self.window_overlap = window_overlap
        self.name = name
        self.audio_sampling_frequency = audio_sampling_frequency
        self.no_event_class = no_event_class
        self.manage_sequences = manage_sequences
        self.model_parameters_grid = model_parameters_grid
        self.use_raw_data = use_raw_data
        self.quantization = quantization
        self.data_augmentation = data_augmentation
        self.n_folds = n_folds

        # ─── experiment folder / log ────────────────────────────────
        self.path = os.path.join(settings.experiments_path, name, self.timestamp)
        os.makedirs(self.path, exist_ok=True)

        logger.handlers = []
        fh = logging.FileHandler(f"{self.path}/experiment.log")
        fh.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s %(levelname)-8s %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
        )
        logger.addHandler(fh)

        set_random_init()

    # ────────────────────────────────────────────────
    # Public API
    # ────────────────────────────────────────────────
    def run(self):
        """Main routine: build folds → grid-search → final run."""
        # 目前仅支持 jm2020
        self.X = self.X["jm2020"]
        self.y = self.y["jm2020"]

        # ── 生成按段的主标签，用于 StratifiedKFold ────────────
        segment_ids = sorted({int(k.split("_")[1]) for k in self.X.keys()})
        major_labels = []
        for seg_id in segment_ids:
            seg_key = [k for k in self.y if int(k.split("_")[1]) == seg_id][0]
            labels = self.y[seg_key]
            if labels:
                majority = Counter(labels).most_common(1)[0][0]
            else:
                majority = -1  # 没标签的段
            major_labels.append(majority)

        kf = StratifiedKFold(
            n_splits=self.n_folds,
            shuffle=True,
            random_state=settings.random_seed,
        )
        folds = {
            str(i + 1): [segment_ids[idx] for idx in test_idx]
            for i, (_, test_idx) in enumerate(
                kf.split(segment_ids, y=major_labels)
            )
        }

        self.train_validation_segments = segment_ids[:]

        hash_maker = hashlib.new("sha256")
        params_scores = {}
        grid = list(ParameterGrid(self.model_parameters_grid or [{}]))

        for params in grid:
            logger.info("Cross-validation for params: %s", params or "{}")
            hash_maker.update(str(params).encode())
            score = self.execute_kfoldcv(
                folds=folds,
                is_grid_search=len(grid) > 1,
                parameters_combination=params,
            )
            params_scores[hash_maker.hexdigest()] = (score, params)

        # 选最优参数（如果有多组）
        best_params = max(params_scores.values(), key=lambda x: x[0])[1]
        logger.info("Best params: %s", best_params)

        # 最终训练/评估
        if len(grid) > 1:
            self.execute_kfoldcv(
                folds=folds,
                is_grid_search=False,
                parameters_combination=best_params,
            )

    # ────────────────────────────────────────────────
    # Internal
    # ────────────────────────────────────────────────
    def execute_kfoldcv(self, folds, is_grid_search, parameters_combination):
        """
        10-fold loop:
          1. 构建特征
          2. 训练模型
          3. 预测 → 事件级
          4. sed_eval 计算 F1
        返回本次 CV 的 macro-F1 均值（float）
        """
        feat_builder = self.features_factory(
            audio_sampling_frequency=self.audio_sampling_frequency,
            movement_sampling_frequency=None,
        )

        fold_f1_list = []

        for ix_fold, fold in folds.items():
            logger.info("Running fold %s / %s", ix_fold, self.n_folds)
            print(f"\n===========================  Fold {ix_fold}/{self.n_folds}  ===========================")

            # ── 划分 train / test ────────────────────────────
            test_keys = [k for k in self.X if int(k.split("_")[1]) in fold]
            train_keys = [k for k in self.X if k not in test_keys]

            # ── 构建序列 (list[windows]) ──────────────────────
            X_train_seq, y_train_seq = [], []
            for k in train_keys:
                X_train_seq.append(feat_builder.transform(self.X[k]))
                y_train_seq.append(self.y[k])

            X_test_seq, y_test_seq = [], []
            for k in test_keys:
                X_test_seq.append(feat_builder.transform(self.X[k]))
                y_test_seq.append(self.y[k])

            # ── 训练模型 ──────────────────────────────────────
            model = self.model_factory(parameters_combination)
            model.fit(X_train_seq, y_train_seq)

            # ── 逐条 recording 预测 ───────────────────────────
            y_hat_dict = {}
            for seg_key, X_rec in zip(test_keys, X_test_seq):
                y_hat_dict[seg_key] = model.predict(X_rec)

            # ── 事件级评估 ────────────────────────────────────
            seg_f1 = []
            for seg_key in test_keys:
                y_pred_evt = windows2events(
                    y_hat_dict[seg_key],
                    window_width=self.window_width,
                    window_overlap=self.window_overlap,
                )
                y_true_evt = windows2events(
                    y_test_seq[test_keys.index(seg_key)],
                    window_width=self.window_width,
                    window_overlap=self.window_overlap,
                )

                est = dcase_util.containers.MetaDataContainer(
                    y_pred_evt.to_dict("records")
                )
                ref = dcase_util.containers.MetaDataContainer(
                    y_true_evt.to_dict("records")
                )

                metrics = sed_eval.sound_event.EventBasedMetrics(
                    event_label_list=list(model.classes_) + [self.no_event_class],
                    t_collar=self.window_width * 0.67,
                )
                metrics.evaluate(ref, est)
                seg_f1.append(
                    metrics.results_overall_metrics()["f_measure"]["f_measure"]
                )

            # 若某段无事件导致 nan，替换为 0
            fold_f1 = float(np.nan_to_num(np.mean(seg_f1)))
            fold_f1_list.append(fold_f1)
            logger.info("Fold %s F1 = %.4f", ix_fold, fold_f1)

        mean_f1 = float(np.nan_to_num(np.mean(fold_f1_list)))
        logger.info("==== Mean F1 over %d folds: %.4f ====", self.n_folds, mean_f1)
        return mean_f1


# ── legacy stub ─────────────────────────────────────────────────────
class PredictionExperiment(Experiment):
    """Kept only for backward compatibility with YAER loader."""
    pass