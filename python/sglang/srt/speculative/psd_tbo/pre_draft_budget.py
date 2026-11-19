"""Shared branch-count shapes and overlap budget selection."""


def parse_branch_setting(value):
    if value == "auto":
        return value
    try:
        count = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError("expected auto or a positive branch count") from error
    if count < 1:
        raise ValueError("branch count must be positive")
    return count


def branch_grid(block_size, setting):
    if setting == "auto":
        return sorted({block_size} | {2**i for i in range(block_size.bit_length())})
    if not 1 <= setting <= block_size:
        raise ValueError("branch count must fit the DFlash block")
    return [setting]


def largest_fitting_budget(costs, available, verify_ms, margin):
    """Return a useful branch count and the captured shape that prices it."""
    best = 0, None
    for shape in sorted(costs):
        if margin * costs[shape] <= verify_ms:
            best = min(shape, available), shape
        if shape >= available:
            break
    return best if available else (0, None)
