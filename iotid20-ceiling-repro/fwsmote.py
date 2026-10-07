"""Feature-Weighted SMOTE (Maldonado, Vairetti, Fernandez & Herrera, Pattern Recognit. 124, 2022).

FW-SMOTE replaces SMOTE's Euclidean neighbour search with an induced-OWA Minkowski
distance (IMOWAD). The order-inducing variable is a *fixed* feature ranking, so the
OWA weights attach to features, not to per-pair sorted differences:

    d(x, y) = ( sum_j w_j |x_j - y_j|^p )^(1/p),    w = RIM-quantifier weights by rank.

Because the weights are fixed per feature, IMOWAD on standardised data equals a plain
Minkowski distance after rescaling feature j by w_j^(1/p). SMOTE interpolation is linear
and therefore commutes with that per-feature rescaling, so running standard SMOTE in
the rescaled space and mapping back is an exact implementation (with r = all features).

Unspecified in Qaddos et al.: ranking method, p, alpha, k, r. Defaults here are assumptions:
ANOVA-F ranking, p = 2, alpha = 0.5, k = 5, r = all features.
"""
import numpy as np
from sklearn.feature_selection import f_classif
from sklearn.neighbors import NearestNeighbors
from imblearn.over_sampling import SMOTE


def rim_owa_weights(n: int, alpha: float) -> np.ndarray:
    """OWA weights from the RIM quantifier Q(r) = r**alpha: w_i = Q(i/n) - Q((i-1)/n)."""
    i = np.arange(1, n + 1)
    return (i / n) ** alpha - ((i - 1) / n) ** alpha


class FWSMOTE:
    def __init__(self, k=5, p=2, alpha=0.5, sampling_strategy="auto", random_state=None):
        self.k, self.p, self.alpha = k, p, alpha
        self.sampling_strategy, self.random_state = sampling_strategy, random_state

    def fit_resample(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        mu, sd = X.mean(0), X.std(0)
        sd[sd == 0] = 1.0
        Z = (X - mu) / sd

        # Feature ranking (order-inducing variable u): higher ANOVA-F = more relevant.
        F, _ = f_classif(Z, y)
        F = np.nan_to_num(F, nan=0.0)
        order = np.argsort(-F)                     # rank 1 = most relevant
        w_by_rank = rim_owa_weights(Z.shape[1], self.alpha)
        w = np.empty_like(w_by_rank)
        w[order] = w_by_rank                       # weight attached to each feature
        self.feature_weights_ = w

        scale = w ** (1.0 / self.p)
        Zw = Z * scale
        nn = NearestNeighbors(n_neighbors=self.k + 1, p=self.p, n_jobs=-1)
        sm = SMOTE(sampling_strategy=self.sampling_strategy, k_neighbors=nn,
                   random_state=self.random_state)
        Zw_res, y_res = sm.fit_resample(Zw, y)
        # imblearn returns the original rows first, then the synthetic ones. Keep the originals
        # bit-for-bit (the float round trip would perturb them) and map only the new rows back.
        n = X.shape[0]
        assert np.allclose(Zw_res[:n], Zw)
        X_new = (Zw_res[n:] / scale) * sd + mu      # exact inverse of the linear maps
        return np.vstack([X, X_new]), y_res


def make_oversampler(name, seed, **kw):
    if name == "fwsmote":
        return FWSMOTE(random_state=seed, **kw)
    if name == "smote":
        return SMOTE(random_state=seed)
    if name == "none":
        return None
    raise ValueError(name)
