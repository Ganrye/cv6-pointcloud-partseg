"""Continuous presence adjustment for nonnegative local part probabilities."""
import torch


def adjust(prob, exists, penalty, protect=0, boost=0., power=1.):
    """prob [objects,points,parts], exists [objects,parts], no GT needed.

    Attenuate unlikely labels, optionally protect confident points and
    strengthen likely parts with weak object-wide evidence. Padding stays zero.
    """
    if not penalty and not boost:
        return prob
    e = exists[:, None, :]
    bias = -penalty * (1-e).pow(power)
    if protect:
        bias = bias * (1-prob).clamp_min(0).pow(protect)
    if boost:
        weak = torch.sigmoid((.55-prob.amax(1,keepdim=True))/.08)
        bias = bias + boost * weak * torch.sigmoid((e-.55)/.08)
    weighted = prob * bias.exp()
    return weighted / weighted.sum(-1,keepdim=True).clamp_min(1e-12)


def frequency_adjust(prob, exists, frequency, penalty, boost, protection, exponent):
    """Reduce low-presence scores mostly on optional parts. Smoothly boost
    underrepresented parts that almost always occur in training shapes."""
    peak = prob.amax(1)
    weak = torch.sigmoid((.55-peak)/.08)
    bias = boost*weak*frequency.pow(exponent)
    risk = (1-exists).square()*(1-frequency.pow(exponent))
    bias -= penalty*risk*(1-peak).clamp_min(0).pow(protection)
    weighted = prob*bias.exp()[:,None]
    return weighted/weighted.sum(-1,keepdim=True).clamp_min(1e-12)
