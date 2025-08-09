from features.base import BaseFeatureBuilder
from features import audio_raw_data as ard


# ----------------------------------------------------------------------
# 基础工厂（无预处理）
# ----------------------------------------------------------------------
class BaseFeatureFactoryNoPreprocessing:
    """
    收集若干个 FeatureBuilder 的简单工厂。
    新增 fit / transform / fit_transform 代理，方便上层直接调用。
    """

    def __init__(self, features,
                 audio_sampling_frequency,
                 movement_sampling_frequency):
        self.features = [
            BaseFeatureBuilder(
                feature,
                audio_sampling_frequency,
                movement_sampling_frequency,
                None
            )
            for feature in features
        ]

    # ------------------------------------------------------------------
    # 对外统一接口：fit / transform / fit_transform
    # ------------------------------------------------------------------
    def fit(self, X, y=None):
        for fb in self.features:
            fb.fit(X, y)

    def transform(self, X, y=None):
        # 目前只配置了一个特征时直接返回该特征输出
        if len(self.features) == 1:
            return self.features[0].transform(X, y)
        # 多特征情况下返回列表，后续可自定义拼接逻辑
        return [fb.transform(X, y) for fb in self.features]

    def fit_transform(self, X, y=None):
        if len(self.features) == 1:
            return self.features[0].fit_transform(X, y)
        return [fb.fit_transform(X, y) for fb in self.features]


# ----------------------------------------------------------------------
# 具体工厂：仅返回原始音频窗口
# ----------------------------------------------------------------------
class FeatureFactory_RawAudioData(BaseFeatureFactoryNoPreprocessing):
    def __init__(self,
                 audio_sampling_frequency,
                 movement_sampling_frequency):
        features = [
            ard.AudioRawData
        ]
        super().__init__(features,
                         audio_sampling_frequency,
                         movement_sampling_frequency)