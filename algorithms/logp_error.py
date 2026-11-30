"""Per-token absolute differences between training and rollout log probabilities."""

LOGP_ERROR_BINS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def sum_logp_error_histograms(histograms):
    empty = [0] * (len(LOGP_ERROR_BINS) + 1)
    return [sum(counts) for counts in zip(empty, *histograms, strict=True)]


def count_logp_errors(errors):
    """Count absolute errors in disjoint bins with inclusive upper bounds."""
    import torch

    bins = torch.bucketize(errors, errors.new_tensor(LOGP_ERROR_BINS))
    return torch.bincount(bins, minlength=len(LOGP_ERROR_BINS) + 1).tolist()
