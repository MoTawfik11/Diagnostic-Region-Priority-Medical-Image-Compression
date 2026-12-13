"""The normalized ROI-weighted distortion used in training and validation."""


def weighted_mse(reconstruction, reference, mask, alpha):
    weights = 1 + alpha * mask
    return ((reconstruction - reference).square() * weights).mean() / weights.mean()
