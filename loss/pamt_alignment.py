"""PAMT training-entry Top-K token alignment, without cross-patient negatives."""

import math
import torch.nn.functional as F


def pamt_alignment_loss(pa_tokens, ct_tokens, topk=2, similarity='dot', temperature=1.):
    if similarity not in {'dot', 'cosine'} or not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('Require dot/cosine similarity and finite positive temperature')
    if (pa_tokens.ndim != 3 or ct_tokens.ndim != 3
            or pa_tokens.shape[0] != ct_tokens.shape[0]
            or pa_tokens.shape[-1] != ct_tokens.shape[-1]
            or pa_tokens.size(1) == 0 or not isinstance(topk, int)
            or not 1 <= topk <= ct_tokens.size(1)):
        raise ValueError('Expected matching [B,Q,D]/[B,K,D] tokens and 1 <= topk <= K')
    # Normalization is local to this loss; attention inputs are untouched.
    if similarity == 'cosine':
        pa_tokens = F.normalize(pa_tokens, p=2, dim=-1, eps=1e-12)
        ct_tokens = F.normalize(ct_tokens, p=2, dim=-1, eps=1e-12)
    scores = (pa_tokens @ ct_tokens.transpose(-2, -1)) / temperature
    # Equivalent to sorting keys and CE with target=1 at each of the top-K keys.
    # Deliberately sum, not average, over K: original soft targets sum to K.
    return -F.log_softmax(scores, dim=-1).topk(topk, dim=-1).values.sum(dim=-1).mean()
