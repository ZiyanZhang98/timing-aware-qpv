"""T4/T5 algebra for externally justified every-history conditional envelopes.

These helpers never derive adversarial bounds from an empirical simulation.
"""
from dataclasses import dataclass
import math


def uncertified_score_upper(scores):
    """T3 fallback: with no valid cut/resource certificate use the full simplex.

    Category order is c, w, explicit loss, abort. Geometry alone cannot replace
    this envelope. Its support function is max(scores), preventing a false gap.
    """
    if len(scores) != 4 or not all(math.isfinite(x) for x in scores):
        raise ValueError("supply four finite scores in c,w,l,a order")
    return max(scores)


@dataclass(frozen=True)
class ConditionalEnvelope:
    adversary_upper: float
    honest_lower: float
    score_min: float
    score_max: float
    certificate_reference: str

    def __post_init__(self):
        values = (self.adversary_upper, self.honest_lower, self.score_min, self.score_max)
        if not all(math.isfinite(x) for x in values):
            raise ValueError("envelope must be finite")
        if not self.score_min <= self.adversary_upper < self.honest_lower <= self.score_max:
            raise ValueError("require score_min <= a < h <= score_max")
        if not self.certificate_reference.strip():
            raise ValueError("a conditional model certificate reference is required")


def finite_round_bounds(envelope, rounds, threshold, delta_cal=0., abort_upper=0.):
    if type(rounds) is not int or rounds <= 0:
        raise ValueError("rounds must be a positive integer")
    if not envelope.adversary_upper < threshold < envelope.honest_lower:
        raise ValueError("threshold must lie strictly between a and h")
    if not 0 <= delta_cal < 1 or not 0 <= abort_upper < 1:
        raise ValueError("invalid failure budgets")
    width = envelope.score_max-envelope.score_min
    forge = math.exp(-2*rounds*((threshold-envelope.adversary_upper)/width)**2)
    reject = math.exp(-2*rounds*((envelope.honest_lower-threshold)/width)**2)
    return dict(status="conditional_on_supplied_certificate", certificate=envelope.certificate_reference,
                forge_upper=min(1., delta_cal+forge), reject_upper=min(1., delta_cal+abort_upper+reject))


def design(envelope, alpha, beta, delta_cal=0., abort_upper=0.):
    if not (0 < alpha < 1 and 0 < beta < 1 and 0 <= delta_cal < 1 and 0 <= abort_upper < 1):
        raise ValueError("invalid total error budgets")
    alpha_s, beta_s = alpha-delta_cal-abort_upper, beta-delta_cal
    if alpha_s <= 0 or beta_s <= 0:
        raise ValueError("calibration/abort allocations exhaust error budgets")
    la, lb = math.sqrt(-math.log(alpha_s)), math.sqrt(-math.log(beta_s))
    a, h = envelope.adversary_upper, envelope.honest_lower
    width = envelope.score_max-envelope.score_min
    rounds = math.ceil(width**2*(la+lb)**2/(2*(h-a)**2))
    threshold = (h*lb+a*la)/(la+lb)
    return dict(rounds=rounds, threshold=threshold,
                bounds=finite_round_bounds(envelope, rounds, threshold, delta_cal, abort_upper))
