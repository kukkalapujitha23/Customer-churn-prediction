"""SHAP explanations, with one-hot columns added back to the original feature."""
import numpy as np
import shap

from .features import CATEGORICAL, NUMERIC, add_features


class ChurnExplainer:
    def __init__(self, pipeline, background):
        self.prep = pipeline.named_steps["prep"]
        model = pipeline.named_steps["model"]
        bg = self.prep.transform(add_features(background))
        if hasattr(model, "coef_"):
            self.explainer = shap.LinearExplainer(model, bg)
        else:
            self.explainer = shap.TreeExplainer(model)
        self.names = NUMERIC + CATEGORICAL
        encoder = self.prep.named_transformers_["cat"]
        owner = list(range(len(NUMERIC)))
        for i, cats in enumerate(encoder.categories_):
            owner += [len(NUMERIC) + i] * len(cats)
        self.owner = np.array(owner)

    def values(self, raw):
        """SHAP values, shape (rows, original features). Positive raises risk."""
        x = self.prep.transform(add_features(raw))
        sv = self.explainer.shap_values(x)
        if isinstance(sv, list):          # one array per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                  # (rows, columns, classes)
            sv = sv[:, :, 1]
        out = np.zeros((len(sv), len(self.names)))
        for j in range(len(self.names)):
            out[:, j] = sv[:, self.owner == j].sum(axis=1)
        return out
