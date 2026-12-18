"""Train a REINFORCE policy to choose how to pool EEG window predictions."""

import torch
from torch import nn
from torch.distributions import Categorical


ACTIONS = ('uniform', 'confidence_weighted', 'strong_confidence_weighted')


def subject_features(probabilities):
    """Return state and the class probabilities produced by each action."""
    confidence = probabilities.max(dim=1).values
    weights = (confidence[None] * torch.tensor([0., 4., 12.])[:, None]).softmax(dim=1)
    candidates = weights @ probabilities
    state = torch.cat((candidates.flatten(), probabilities.std(dim=0, unbiased=False),
                       confidence.mean().view(1), confidence.std(unbiased=False).view(1),
                       torch.log1p(torch.tensor([float(len(probabilities))]))))
    return state, candidates


@torch.inference_mode()
def predict_windows(model, cohort, rows, device, batch_size, logits_for):
    model.eval()
    result = []
    for row in rows:
        x = torch.from_numpy(cohort.windows(row))
        probs = torch.cat([logits_for(model, part.to(device)).softmax(-1).cpu()
                           for part in x.split(batch_size)])
        result.append((row['subject_id'], row['label'], probs))
    return result


def pack(rows):
    features, choices = zip(*(subject_features(probs) for _, _, probs in rows))
    return torch.stack(features), torch.stack(choices), torch.tensor([r[1] for r in rows])


def fit_policy(train, val, epochs, seed):
    # Inputs were produced under inference_mode; feature computation outside it
    # creates ordinary tensors suitable for the policy's backward pass.
    tx, tp, ty = pack(train)
    vx, vp, vy = pack(val)
    tr = torch.arange(len(ty))
    vr = torch.arange(len(vy))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        policy = nn.Sequential(nn.LayerNorm(tx.shape[1]), nn.Linear(tx.shape[1], 16),
                               nn.Tanh(), nn.Linear(16, len(ACTIONS)))
        nn.init.zeros_(policy[-1].weight)
        nn.init.zeros_(policy[-1].bias)
        optimizer = torch.optim.Adam(policy.parameters(), lr=.01)
        reward = tp[tr, :, ty].clamp_min(1e-7).log()
        best_loss, best_epoch, best_state, history = float('inf'), 0, None, []
        for epoch in range(epochs + 1):
            if epoch:
                distribution = Categorical(logits=policy(tx))
                action = distribution.sample()
                advantage = reward[tr, action] - (distribution.probs.detach() * reward).sum(1)
                loss = -(distribution.log_prob(action) * advantage).mean() - .005 * distribution.entropy().mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            with torch.no_grad():
                action = policy(vx).argmax(1)
                val_loss = float(-vp[vr, action, vy].clamp_min(1e-7).log().mean())
            history.append({'epoch': epoch, 'validation_nll': val_loss})
            if val_loss < best_loss - 1e-8:
                best_loss, best_epoch = val_loss, epoch
                best_state = {k: v.clone() for k, v in policy.state_dict().items()}
        policy.load_state_dict(best_state)
    return policy.eval(), best_epoch, history


@torch.no_grad()
def apply_policy(policy, rows):
    states, candidates, _ = pack(rows)
    actions = policy(states).argmax(1).tolist()
    uniform = [(sid, label, candidates[i, 0].numpy()) for i, (sid, label, _) in enumerate(rows)]
    selected = [(sid, label, candidates[i, a].numpy()) for i, ((sid, label, _), a) in enumerate(zip(rows, actions))]
    return uniform, selected, {sid: ACTIONS[a] for (sid, _, _), a in zip(rows, actions)}
