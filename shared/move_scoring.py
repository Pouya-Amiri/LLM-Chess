"""Batched log-probabilities of complete UCI move completions.

A position has only ~35 legal moves, so every move can be teacher-forced in one
batch instead of being sampled.  Logits are computed only at completion
positions: Gemma 3's 262k-token vocabulary is never materialised for prompt
tokens.
"""
import torch
import torch.nn.functional as F


def _decoder_and_head(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model, base.lm_head, getattr(base.config, "final_logit_softcapping", None)


def sequence_logprobs(model, prompts, completions, pad_id):
    """Summed completion log-probs for aligned lists of prompt/completion ids.

    Differentiable when grad is enabled. Returns a float32 tensor of length n.
    """
    device = next(model.parameters()).device
    total = max(len(p) + len(c) for p, c in zip(prompts, completions))
    ids = torch.full((len(prompts), total), pad_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), total), dtype=torch.long)
    rows, cols, targets = [], [], []
    for row, (prompt, completion) in enumerate(zip(prompts, completions)):
        sequence = prompt + completion
        ids[row, :len(sequence)] = torch.tensor(sequence)
        mask[row, :len(sequence)] = 1
        for offset, token in enumerate(completion):
            rows.append(row)
            cols.append(len(prompt) + offset - 1)
            targets.append(token)
    ids, mask = ids.to(device), mask.to(device)
    rows = torch.tensor(rows, device=device)
    cols = torch.tensor(cols, device=device)
    targets = torch.tensor(targets, device=device)
    decoder, head, softcap = _decoder_and_head(model)
    hidden = decoder(input_ids=ids, attention_mask=mask, use_cache=False).last_hidden_state
    logits = head(hidden[rows, cols]).float()
    if softcap:
        logits = torch.tanh(logits / softcap) * softcap
    token_logprobs = -F.cross_entropy(logits, targets, reduction="none")
    return torch.zeros(len(prompts), device=device).index_add(0, rows, token_logprobs)


def chunk_positions(move_counts, max_sequences):
    """Split position indices into chunks of at most max_sequences sequences."""
    chunk, size = [], 0
    for index, count in enumerate(move_counts):
        if chunk and size + count > max_sequences:
            yield chunk
            chunk, size = [], 0
        chunk.append(index)
        size += count
    if chunk:
        yield chunk


def position_logprobs(model, prompts, move_completions, pad_id):
    """Per-position tensors of legal-move log-probs from one batched forward."""
    flat_prompts, flat_completions = [], []
    for prompt, completions in zip(prompts, move_completions):
        flat_prompts.extend([prompt] * len(completions))
        flat_completions.extend(completions)
    flat = sequence_logprobs(model, flat_prompts, flat_completions, pad_id)
    return list(flat.split([len(completions) for completions in move_completions]))
