import numpy as np
from scipy.stats import rankdata


def compute_auc(labels: np.ndarray, preds: np.ndarray) -> float:
    """Compute AUC using the rank-based method (equivalent to scipy roc_auc_score)."""
    labels = np.asarray(labels, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0
    ranks = rankdata(preds)
    auc = (ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)
    return float(auc)


def compute_gauc(
    labels: np.ndarray,
    preds: np.ndarray,
    user_ids: np.ndarray,
) -> float:
    """Compute Group AUC (GAUC): per-user AUC weighted by user impression count.

    Users with only one class (all positive or all negative) are skipped.
    Uses vectorized numpy groupby (argsort + split) instead of per-user Python loop.
    """
    labels = np.asarray(labels, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    user_ids = np.asarray(user_ids)

    # Sort by user_id to group samples
    order = np.argsort(user_ids, kind="mergesort")
    sorted_users = user_ids[order]
    sorted_labels = labels[order]
    sorted_preds = preds[order]

    # Find group boundaries
    change = np.flatnonzero(np.diff(sorted_users)) + 1
    splits = np.concatenate(([0], change, [len(sorted_users)]))

    total_auc = 0.0
    total_weight = 0

    for i in range(len(splits) - 1):
        s, e = splits[i], splits[i + 1]
        g_labels = sorted_labels[s:e]

        n_pos = g_labels.sum()
        n_neg = (e - s) - n_pos
        # Skip users with single class
        if n_pos == 0 or n_neg == 0:
            continue

        g_preds = sorted_preds[s:e]
        ranks = rankdata(g_preds)
        auc = (ranks[g_labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)

        weight = e - s
        total_auc += auc * weight
        total_weight += weight

    if total_weight == 0:
        return 0.0
    return float(total_auc / total_weight)


def compute_logloss(labels: np.ndarray, preds: np.ndarray, eps: float = 1e-7) -> float:
    """Compute binary cross-entropy (log loss)."""
    labels = np.asarray(labels, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)
    preds = np.clip(preds, eps, 1 - eps)
    loss = -(labels * np.log(preds) + (1 - labels) * np.log(1 - preds))
    return float(loss.mean())


def compute_ne(labels: np.ndarray, preds: np.ndarray, eps: float = 1e-7) -> float:
    """Compute Normalized Entropy (NE).

    NE = average_logloss / background_entropy

    where background_entropy = -(p * log(p) + (1-p) * log(1-p))
    and p is the empirical positive rate. NE < 1 means the model is
    better than predicting the background rate for every sample.

    Reference: He et al., "Practical Lessons from Predicting Clicks on Ads
    at Facebook", KDD 2014.
    """
    labels = np.asarray(labels, dtype=np.float64)
    preds = np.asarray(preds, dtype=np.float64)

    avg_logloss = compute_logloss(labels, preds, eps)

    p = labels.mean()
    p = np.clip(p, eps, 1 - eps)
    background_entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))

    return float(avg_logloss / background_entropy)
