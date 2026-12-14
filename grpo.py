import torch
from torch.nn.utils.rnn import pad_sequence

from lora import set_lora


def advantages(rewards):
    assert rewards.ndim == 2  # [tasks, group]
    centered = rewards - rewards.mean(1, keepdim=True)
    std = rewards.std(1, correction=0, keepdim=True)
    return torch.where(std > 0, centered / (std + 1e-6), 0.0)


def pack(paths, pad_id, device):
    def padded(key, fill=0):
        rows = [torch.tensor(getattr(p, key)) for p in paths]
        return pad_sequence(rows, batch_first=True, padding_value=fill).to(device)

    ids = padded("input_ids", pad_id)
    lengths = torch.tensor([len(p.input_ids) for p in paths], device=device)
    attention = torch.arange(ids.size(1), device=device) < lengths[:, None]
    actions = padded("action_mask")
    assert ((actions == 0) | (actions == 1)).all()
    actions = actions.bool()
    old = padded("old_logp")
    assert ids.shape == actions.shape == old.shape
    assert not actions[:, 0].any() and actions.any(1).all()
    # Hidden state t predicts token t+1, including the first action after each observation.
    rows, cols = actions[:, 1:].nonzero(as_tuple=True)
    return ids, attention, rows, cols, old[rows, cols + 1]


def score(model, batch, entropy=False):
    ids, attention, rows, cols, _ = batch
    hidden = model.model(input_ids=ids, attention_mask=attention, use_cache=False).last_hidden_state
    states = hidden[rows, cols]
    targets = ids[rows, cols + 1]
    logps, entropies = [], []
    for x, y in zip(states.split(64), targets.split(64)):
        logp = model.lm_head(x).float().log_softmax(-1)
        logps.append(logp.gather(1, y[:, None]).squeeze(1))
        if entropy:
            p = logp.detach()
            entropies.append(-(p.exp() * p).sum(-1))
    return torch.cat(logps), torch.cat(entropies) if entropy else None


@torch.no_grad()
def reference(model, batch):
    set_lora(model, False)
    try:
        return score(model, batch)[0]
    finally:
        set_lora(model, True)


def grpo_loss(logp, old, ref, adv, rows, clip=0.2, beta=0.04):
    assert logp.shape == old.shape == ref.shape == rows.shape
    ratio = (logp - old).exp()
    a = adv[rows]
    gain = torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    d = ref - logp
    kl = torch.expm1(d) - d
    # Equal weight per trajectory even when one assistant writes much longer commands.
    counts = torch.bincount(rows, minlength=len(adv))
    weights = 1.0 / (len(adv) * counts[rows])
    loss = ((beta * kl - gain) * weights).sum()
    return loss, kl.detach()


if __name__ == "__main__":
    from types import SimpleNamespace

    paths = [
        SimpleNamespace(
            input_ids=[7, 8, 9, 6], action_mask=[0, 1, 0, 1], old_logp=[0.0, -1.0, 0.0, -2.0]
        ),
        SimpleNamespace(input_ids=[7, 8], action_mask=[0, 1], old_logp=[0.0, -3.0]),
    ]
    ids, attention, rows, cols, old = pack(paths, 0, "cpu")
    assert ids[rows, cols + 1].tolist() == [8, 6, 8]
    assert old.tolist() == [-1.0, -2.0, -3.0] and attention.sum() == 6
    adv = advantages(torch.tensor([[0.0, 1.0], [1.0, 1.0]]))
    assert torch.allclose(adv, torch.tensor([[-1.0, 1.0], [0.0, 0.0]]), atol=1e-5)
    rows = torch.tensor([0, 1, 1])
    p = torch.zeros(3, requires_grad=True)
    loss, kl = grpo_loss(p, p.detach(), p.detach(), adv[0], rows)
    loss.backward()
    assert not kl.any()
    assert torch.allclose(p.grad, torch.tensor([0.5, -0.25, -0.25]), atol=1e-5)
    loss, kl = grpo_loss(
        torch.tensor([-2.0, 2.0]), torch.zeros(2), torch.zeros(2), adv[0], torch.arange(2), beta=0.0
    )
    assert abs(loss.item() + 0.2) < 1e-5 and (kl > 0).all()
    print("GRPO checks passed")
