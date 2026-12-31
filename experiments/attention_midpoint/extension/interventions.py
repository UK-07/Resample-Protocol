"""Forward interventions on the probe's query and value projections."""
import torch

CONDITIONS = ("intact", "mean_values", "no_content_query", "no_position", "shift_query",
              "shift_query_and_value", "zero_high_query_values", "zero_random_values")


def scores_for_conditions(probe, query, value, lengths, random_fraction):
    """Score the same prefix under paired controls, with no probe refitting."""
    batch, tokens, heads = query.shape
    position = torch.arange(tokens, device=query.device)[None, :]
    valid = position < lengths[:, None]
    shift = 1 + (random_fraction * (lengths - 1)).long()
    permuted = ((position + shift[:, None]) % lengths[:, None])
    query_shifted = query.gather(1, permuted[:, :, None].expand_as(query))
    value_shifted = value.gather(1, permuted[:, :, None].expand_as(value))
    intact = probe.pool(query, value, lengths)
    mean_values = ((value * valid[:, :, None]).sum(1) / lengths[:, None])
    mean_logits = mean_values.unflatten(-1, (heads, probe.num_classes)).sum(1) + probe.bias
    no_content = probe.pool(torch.zeros_like(query), value, lengths)
    no_position = probe.pool(query, value, lengths, use_position=False)
    shift_query = probe.pool(query_shifted, value, lengths)
    shift_both = probe.pool(query_shifted, value_shifted, lengths)

    # Mask the same number of projected values per head in each pair.
    quota = (lengths.float() * 0.1).ceil().long()
    if probe.pos_slope is not None:
        query = query + (position / (lengths[:, None] - 1).clamp(min=1))[:, :, None] * probe.pos_slope
    rank = query.masked_fill(~valid[:, :, None], -torch.inf).argsort(dim=1, descending=True).argsort(dim=1)
    high_mask = rank < quota[:, None, None]
    # Shift the binary mask within each valid prefix to draw a size-matched control.
    random_mask = high_mask.gather(1, permuted[:, :, None].expand_as(high_mask)) & valid[:, :, None]
    structured_values = value.unflatten(-1, (heads, probe.num_classes))
    # The position term is applied exactly once in the pool.
    high = probe.pool(query, structured_values.masked_fill(high_mask[:, :, :, None], 0).flatten(-2),
                      lengths, use_position=False)
    random = probe.pool(query, structured_values.masked_fill(random_mask[:, :, :, None], 0).flatten(-2),
                        lengths, use_position=False)
    return torch.stack((intact, mean_logits, no_content, no_position, shift_query,
                        shift_both, high, random)).softmax(dim=-1)[..., 0]
