"""Full-vocabulary next-token objectives for AG News."""

from torch.nn import functional as F


def logits(batch, adapter, **kwargs):
    delta = adapter(batch["x"], **kwargs)
    return batch["head"](batch["norm"](batch["residual"] + delta))


def ll_loss(batch, upper_model, lower_model, l2=0.0, **kwargs):
    nll = F.cross_entropy(logits(batch, lower_model, **kwargs), batch["target"], reduction="none")
    weights = upper_model(batch["source"]).flatten().softmax(dim=0)
    penalty = sum(p.square().sum() for p in lower_model.parameters())
    return weights @ nll + 0.5 * l2 * penalty


def ul_loss(batch, upper_model, lower_model, **kwargs):
    return F.cross_entropy(logits(batch, lower_model, **kwargs), batch["target"])
