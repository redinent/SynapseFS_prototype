import torch
from scipy.optimize import linear_sum_assignment
import numpy as np


def align_hungarian(cost_matrix: torch.Tensor, maximize: bool = False) -> torch.Tensor:

    # linear_sum_assignment requires a numpy array, and runs on CPU.
    # We move the tensor to CPU and convert to numpy.
    cost_matrix_np = cost_matrix.detach().cpu().numpy()

    # SciPy's linear_sum_assignment minimizes the cost.
    # If we want to maximize (e.g., cosine similarity), we invert the cost.
    if maximize:
        cost_matrix_np = -cost_matrix_np

    # A checkpoint containing inf/NaN weights (diverged training, masked entries)
    # poisons the similarity matrix, and linear_sum_assignment refuses non-finite
    # entries outright ("matrix contains invalid numeric entries") -- which aborted
    # the whole diff and degraded the checkpoint to a full blob over a single bad
    # weight. Alignment quality on such rows is best-effort by definition; byte
    # exactness never depends on it because the residual coder stores whatever
    # difference remains. Map +inf to "very expensive", -inf to "very attractive",
    # and NaN to "no evidence" so the assignment stays solvable.
    if not np.isfinite(cost_matrix_np).all():
        finite = cost_matrix_np[np.isfinite(cost_matrix_np)]
        span = float(np.abs(finite).max()) if finite.size else 1.0
        big = 3.0 * span + 1.0
        cost_matrix_np = np.nan_to_num(cost_matrix_np, nan=0.0, posinf=big, neginf=-big)

    row_ind, col_ind = linear_sum_assignment(cost_matrix_np)

    # We want to return a permutation array mapping row i to column col_ind[i]
    # Since row_ind is just [0, 1, 2, ... N-1], we can just return col_ind as a tensor.

    # Sort just in case linear_sum_assignment doesn't return strictly monotonic row_ind
    # (Though it usually does)
    sorted_cols = col_ind[np.argsort(row_ind)]

    return torch.tensor(sorted_cols, dtype=torch.long, device=cost_matrix.device)
