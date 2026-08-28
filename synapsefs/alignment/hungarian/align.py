# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
from scipy.optimize import linear_sum_assignment
# pyrefly: ignore [missing-import]
import numpy as np

def align_greedy(cost_matrix: torch.Tensor, maximize: bool = False) -> torch.Tensor:
    N = cost_matrix.shape[0]
    device = cost_matrix.device
    
    cost_np = cost_matrix.detach().cpu().numpy()
    if not maximize:
        cost_np = -cost_np
        
    flat_indices = np.argsort(cost_np, axis=None)[::-1]
    
    row_assigned = np.zeros(N, dtype=bool)
    col_assigned = np.zeros(N, dtype=bool)
    matches = np.empty(N, dtype=np.int64)
    
    assigned_count = 0
    for idx in flat_indices:
        r = idx // N
        c = idx % N
        if not row_assigned[r] and not col_assigned[c]:
            matches[r] = c
            row_assigned[r] = True
            col_assigned[c] = True
            assigned_count += 1
            if assigned_count == N:
                break
                
    return torch.tensor(matches, dtype=torch.long, device=device)

def align_hungarian(cost_matrix: torch.Tensor, maximize: bool = False) -> torch.Tensor:
    """
    Computes the optimal 1-to-1 matching using the Hungarian algorithm.
    Falls back to a fast Greedy approximation for very large dimension sizes (N > 1024)
    to prevent O(N^3) combinatorial explosion in time complexity.
    
    Args:
        cost_matrix: A 2D torch.Tensor representing pairwise distances/costs between neurons.
                     Shape should be (N, M).
        maximize: If True, computes the maximum weight matching (e.g., if matrix is similarities).
                  If False (default), computes the minimum weight matching (e.g., distances).
                  
    Returns:
        A 1D torch.Tensor of shape (N,) where the i-th element contains the index of the 
        matched neuron in the second set (columns).
    """
    N = cost_matrix.shape[0]
    if N > 1024:
        return align_greedy(cost_matrix, maximize)

    # linear_sum_assignment requires a numpy array, and runs on CPU.
    # We move the tensor to CPU and convert to numpy.
    cost_matrix_np = cost_matrix.detach().cpu().numpy()
    
    # SciPy's linear_sum_assignment minimizes the cost.
    # If we want to maximize (e.g., cosine similarity), we invert the cost.
    if maximize:
        cost_matrix_np = -cost_matrix_np
        
    row_ind, col_ind = linear_sum_assignment(cost_matrix_np)
    
    # We want to return a permutation array mapping row i to column col_ind[i]
    # Since row_ind is just [0, 1, 2, ... N-1], we can just return col_ind as a tensor.
    
    # Sort just in case linear_sum_assignment doesn't return strictly monotonic row_ind
    # (Though it usually does)
    sorted_cols = col_ind[np.argsort(row_ind)]
    
    return torch.tensor(sorted_cols, dtype=torch.long, device=cost_matrix.device)
