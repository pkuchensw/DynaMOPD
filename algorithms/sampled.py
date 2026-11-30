"""OPD estimators over response tokens sampled from the frozen rollout policy."""
import math

from .base import DistillationAlgorithm, TokenBatch


# Keep the exponential finite in float32 even after rounding the log cap.
_MAX_ROLLOUT_IS_CAP = 2.0**127


def _log_rollout_is_cap(options):
    cap = options.get("rollout_is_cap")
    if cap is None:
        return None
    if type(cap) not in (int, float) or not 0 < cap <= _MAX_ROLLOUT_IS_CAP:
        raise ValueError(f"rollout_is_cap must be finite, positive and at most {_MAX_ROLLOUT_IS_CAP:g}")
    return math.log(cap)


def _rollout_importance_weight(batch, log_cap):
    log_ratio = batch.student_logp.detach() - batch.behavior_logp.detach()
    return log_ratio.clamp(max=log_cap).exp()


class SampledReverseKL(DistillationAlgorithm):
    def __init__(self, options):
        super().__init__(options)
        self.log_rollout_is_cap = _log_rollout_is_cap(options)

    def token_loss(self, batch: TokenBatch):
        if self.log_rollout_is_cap is None:
            advantage = (batch.behavior_logp - batch.teacher_logp).detach()
            return batch.student_logp * advantage
        advantage = (batch.student_logp - batch.teacher_logp).detach()
        return batch.student_logp * advantage * _rollout_importance_weight(batch, self.log_rollout_is_cap)


class OnPolicyK1(DistillationAlgorithm):
    """Sampled K1 for one optimizer step at the frozen round policy."""

    def __init__(self, options):
        super().__init__(options)
        self.log_rollout_is_cap = _log_rollout_is_cap(options)

    def token_loss(self, batch: TokenBatch):
        student = batch.student_logp
        negative_advantage = (student - batch.teacher_logp).detach()
        # At the frozen round policy the PPO ratio is one, inside both clipping
        # bounds. Keep its local derivative and the reported K1 loss value.
        loss = negative_advantage * (1 + (student - student.detach()))
        if self.log_rollout_is_cap is not None:
            loss = loss * _rollout_importance_weight(batch, self.log_rollout_is_cap)
        return loss


class SampledForwardKL(DistillationAlgorithm):
    """Teacher cross-entropy gradient at on-policy prefixes, using importance sampling."""

    def __init__(self, options):
        super().__init__(options)
        self.max_weight = options.get("max_importance_weight")
        if self.max_weight is not None and (not math.isfinite(self.max_weight) or self.max_weight <= 0):
            raise ValueError("max_importance_weight must be finite and positive")

    def token_loss(self, batch: TokenBatch):
        log_weight = (batch.teacher_logp - batch.behavior_logp).detach()
        if self.max_weight is not None:
            log_weight = log_weight.clamp(max=math.log(self.max_weight))
        return -batch.student_logp * log_weight.exp()
