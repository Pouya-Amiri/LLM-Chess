"""Offline KL-regularised policy improvement over all legal moves: reward, target distribution,
pool sampler and statistics used by gemma3_270m/rl_train_*.py.
"""
import math
from collections import defaultdict
import torch


LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def practical_score(cp):
    """Expected score from centipawns on the Lichess accuracy curve.

    Stockfish's WDL model is calibrated for engine play and saturates at a few
    pawns (about 29% of pool positions give every move the same WDL), while
    this curve still separates +8 from +3 or -3 from -8.
    """
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def reward_for_move(best_score, played_score, best_cp, played_cp, wdl_weight):
    """Smooth regret in [-1, 1] from Stockfish WDL and practical centipawn losses."""
    wdl_loss = max(0.0, best_score - played_score)
    cp_loss = max(0.0, practical_score(best_cp) - practical_score(played_cp))
    regret = wdl_weight * math.tanh(wdl_loss / 0.20) + (1 - wdl_weight) * math.tanh(cp_loss / 0.20)
    return 1.0 - 2.0 * regret


def target_distribution(reference, rewards, temperature, uniform_mix):
    prior = (1 - uniform_mix) * torch.softmax(reference, 0) + uniform_mix / len(reference)
    return torch.softmax(prior.log() + rewards / temperature, 0)


def position_stats(logprobs, rewards, reference):
    log_legal = torch.log_softmax(logprobs, 0)
    probs = log_legal.exp()
    top = int(logprobs.argmax())
    return {
        "legal_mass": float(torch.logsumexp(logprobs, 0).exp()),
        "expected_reward": float((probs * rewards).sum()),
        "argmax_reward": float(rewards[top]),
        "argmax_best": float(rewards[top] >= rewards.max()),
        "kl_ref": float((probs * (log_legal - torch.log_softmax(reference, 0))).sum()),
    }


def mean_stats(items):
    totals = defaultdict(float)
    for item in items:
        for key, value in item.items():
            totals[key] += value
    return {key: value / len(items) for key, value in totals.items()}


class PoolSampler:
    def __init__(self, size, rng, state=None):
        self.size, self.rng = size, rng
        if state:
            self.order, self.cursor = state["order"], state["cursor"]
            if sorted(self.order) != list(range(size)) or not 0 <= self.cursor <= size:
                raise RuntimeError("invalid saved pool sampler")
        else:
            self.order = list(range(size))
            rng.shuffle(self.order)
            self.cursor = 0

    def next(self):
        if self.cursor == self.size:
            self.rng.shuffle(self.order)
            self.cursor = 0
        index = self.order[self.cursor]
        self.cursor += 1
        return index

    def state(self):
        return {"order": self.order, "cursor": self.cursor}


def lr_lambda(warmup, total, floor):
    def schedule(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = min(1.0, (step - warmup) / max(1, total - warmup))
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * progress))
    return schedule
