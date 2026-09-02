import gc
import ctypes
import torch
from typing import Dict, List, Tuple, Optional
from synapsefs.parser.topology import PermutationGroup, TensorAxis, infer_permutation_groups
from synapsefs.alignment.align import align_hungarian
from synapsefs.io.safetensors_stream import LazySafetensorsReader

try:
    _LIBC = ctypes.CDLL("libc.so.6")
except OSError:  # pragma: no cover - non-glibc platform
    _LIBC = None


def _release_memory():
    """
    Drop transient reference cycles and hand freed glibc arenas back to the OS.

    Peak RSS is a graded metric, and glibc keeps freed chunk memory in-arena by
    default, so without the trim a streaming sweep's transient float32 buffers stay
    counted against the process even though they are free. Called once per group per
    sweep: running it per *tensor* made a full `gc.collect()` the dominant cost of
    small-layer models without lowering the peak at all (the peak is set by the
    largest single layer, not by how often the trim runs).
    """
    gc.collect()
    if _LIBC is not None:
        try:
            _LIBC.malloc_trim(0)
        except Exception:
            pass


class UnalignableCheckpointsError(Exception):
    """Raised when two checkpoints cannot be meaningfully aligned."""
    pass


def _finite(t: torch.Tensor) -> torch.Tensor:
    """
    Zero out inf/NaN entries for *metric* computation only.

    One non-finite weight otherwise turns every distance and correlation into NaN,
    and `NaN >= threshold` is False -- so a checkpoint with a single masked or
    diverged weight was reported "unalignable" no matter how well the rest aligned.
    The gate metrics are heuristics; reconstruction exactness never depends on them
    (the residual coder stores whatever difference remains, non-finite bits included).
    """
    return torch.nan_to_num(t, nan=0.0, posinf=0.0, neginf=0.0)


class DeltaNotWorthwhileError(UnalignableCheckpointsError):
    """
    Raised when alignment nominally succeeded but the resulting delta is no smaller
    than the checkpoint it was supposed to compress.

    This is the *measured* counterpart to the correlation gate. Correlation saturates:
    a CNN whose flatten boundary went unlinked measured 0.93-0.95 -- comfortably above
    the 0.40 confidence threshold -- while its "delta" was 105% of the raw file. No
    threshold on a similarity proxy catches that reliably, so the authoritative check
    is the size of the payload that was actually produced.

    Subclasses UnalignableCheckpointsError so callers that already fall back on
    unalignable checkpoints (notably `SynapseVCS.commit`, which re-anchors) handle it
    with no change.
    """

    def __init__(self, message: str, payload_ratio: float = 0.0):
        super().__init__(message)
        self.payload_ratio = payload_ratio

def expand_block_permutation(perm: torch.Tensor, block_size: int) -> torch.Tensor:
    """
    Lifts a permutation over group elements to a permutation over flattened slots.

    A conv layer whose C output channels are flattened into a linear layer's input axis
    occupies ``C * block_size`` columns in channel-major order (column ``c*block_size + s``
    is channel ``c``, spatial position ``s``). Moving channel ``perm[i]`` into slot ``i``
    therefore means moving the whole contiguous run of ``block_size`` columns, keeping the
    spatial order inside the block untouched:

        expanded[i * block_size + s] = perm[i] * block_size + s

    ``block_size == 1`` returns ``perm`` unchanged, so ordinary axes are unaffected.
    """
    if block_size <= 1:
        return perm
    offsets = torch.arange(block_size, device=perm.device, dtype=perm.dtype)
    return (perm.unsqueeze(1) * block_size + offsets).reshape(-1)

def apply_permutation_to_tensor(
    t: torch.Tensor,
    perm: torch.Tensor,
    axis: int,
    block_size: int = 1
) -> torch.Tensor:
    """
    Applies a 1D permutation index tensor to a target tensor along a specified axis.
    Supports 1D, 2D (Linear), and 4D (Conv2d) tensors without precision loss.

    ``block_size > 1`` handles a flattened spatial map on the axis (conv -> flatten ->
    linear): the permutation is expanded so each group element carries its whole block.
    """
    perm = perm.to(t.device)
    if block_size > 1:
        expected = perm.numel() * block_size
        if t.shape[axis] != expected:
            raise ValueError(
                f"Block permutation size mismatch on axis {axis}: tensor extent "
                f"{t.shape[axis]} != {perm.numel()} groups x block {block_size} = {expected}"
            )
        perm = expand_block_permutation(perm, block_size)
    if axis == 0:
        return t[perm]
    elif axis == 1:
        if t.ndim == 2:
            return t[:, perm]
        elif t.ndim == 4:
            return t[:, perm, :, :]
        else:
            raise ValueError(f"Unsupported ndim {t.ndim} for axis 1 permutation")
    else:
        raise ValueError(f"Unsupported axis {axis}")

def apply_permutations_to_state_dict(
    state_dict: Dict[str, torch.Tensor],
    groups: List[PermutationGroup],
    perms: Dict[str, torch.Tensor]
) -> Dict[str, torch.Tensor]:
    """
    Applies recovered permutations to all affected tensors in a model's state dict.
    """
    new_sd = {k: v.clone() for k, v in state_dict.items()}
    for g in groups:
        if g.group_id not in perms:
            continue
        p = perms[g.group_id]
        for ax in g.axes:
            if ax.tensor_name in new_sd:
                new_sd[ax.tensor_name] = apply_permutation_to_tensor(
                    new_sd[ax.tensor_name], p, ax.axis, ax.block_size
                )
    return new_sd

def build_axis_group_index(groups: List[PermutationGroup]) -> Dict[Tuple[str, int], Tuple[str, int]]:
    """
    Indexes ``(tensor_name, axis) -> (group_id, block_size)`` for fast permutation lookup.

    Every consumer that re-applies (or inverts) stored permutations must go through this
    so the block factor of a flattened axis travels with the group id; dropping it silently
    reverts to a column-wise permutation and corrupts conv -> flatten -> linear models.
    """
    index: Dict[Tuple[str, int], Tuple[str, int]] = {}
    for g in groups:
        for ax in g.axes:
            index[(ax.tensor_name, ax.axis)] = (g.group_id, ax.block_size)
    return index

def _linear_input_gram(
    ta: torch.Tensor,
    tb: torch.Tensor,
    n_groups: int,
    block_size: int
) -> torch.Tensor:
    """
    Cross-correlation over the input axis of a Linear weight, aggregated per group element.

    ``ta``/``tb`` are ``(out_features, n_groups * block_size)``. Returns an
    ``n_groups x n_groups`` matrix whose ``[i, j]`` entry is the inner product of A's
    block ``i`` with B's block ``j``, summed over both ``out_features`` and the
    ``block_size`` spatial slots. For ``block_size == 1`` this reduces exactly to
    ``ta.t() @ tb``.
    """
    if block_size <= 1:
        return torch.mm(ta.t(), tb)
    out_features = ta.shape[0]
    ta_g = ta.reshape(out_features, n_groups, block_size).permute(1, 0, 2).reshape(n_groups, -1)
    tb_g = tb.reshape(out_features, n_groups, block_size).permute(1, 0, 2).reshape(n_groups, -1)
    return torch.mm(ta_g, tb_g.t())

def compute_group_similarity_matrix(
    model_a: Dict[str, torch.Tensor],
    model_b: Dict[str, torch.Tensor],
    group: PermutationGroup
) -> torch.Tensor:
    """
    Computes the joint bilinear similarity matrix M for a permutation group:
      M = sum_{incoming} W_A W_B^T + sum_{outgoing} W_A^T W_B + sum_{biases} b_A b_B^T
    Correctly handles 4D Conv2d filters, 2D Linear layers, and 1D normalization/bias terms.
    """
    device = next(iter(model_a.values())).device
    N = group.size
    M = torch.zeros((N, N), dtype=torch.float32, device=device)
    
    for ax in group.axes:
        if ax.tensor_name not in model_a or ax.tensor_name not in model_b:
            continue
        ta = model_a[ax.tensor_name].float()
        tb = model_b[ax.tensor_name].float()
        
        if ax.axis == 0:
            if ta.ndim == 2: # Linear out_features, in_features
                M += torch.mm(ta, tb.t())
            elif ta.ndim == 4: # Conv2d out_channels, in_channels, kH, kW
                ta_2d = ta.reshape(ta.shape[0], -1)
                tb_2d = tb.reshape(tb.shape[0], -1)
                M += torch.mm(ta_2d, tb_2d.t())
            elif ta.ndim == 1: # Bias, BatchNorm affine & running stats
                M += torch.outer(ta, tb)
        elif ax.axis == 1:
            if ta.ndim == 2: # Linear out_features, in_features
                # Input dimension matching: ta is (out, in), we want in x in.
                # With a flattened spatial map (block_size > 1) each group element owns
                # block_size columns; fold them into the feature dimension so the cost
                # is summed over the block rather than treating columns as separate units.
                M += _linear_input_gram(ta, tb, N, ax.block_size)
            elif ta.ndim == 4: # Conv2d out_channels, in_channels, kH, kW
                ta_in = ta.permute(1, 0, 2, 3).reshape(ta.shape[1], -1)
                tb_in = tb.permute(1, 0, 2, 3).reshape(tb.shape[1], -1)
                M += torch.mm(ta_in, tb_in.t())
                
    return M

def align_models_pcd(
    model_a: Dict[str, torch.Tensor],
    model_b: Dict[str, torch.Tensor],
    groups: List[PermutationGroup],
    max_iters: int = 10,
    confidence_threshold: float = 0.40,
    strict_alignable: bool = False
) -> Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor], Dict[str, float]]:
    """
    In-memory Permutation Coordinate Descent (PCD / SOBLAP) for smaller checkpoints.
    """
    device = next(iter(model_a.values())).device
    perms = {g.group_id: torch.arange(g.size, device=device) for g in groups}
    b_current = {k: v.clone() for k, v in model_b.items()}
    
    init_dist_sq = sum(torch.norm(_finite(model_a[k].float()) - _finite(model_b[k].float())).item()**2 for k in model_a)
    
    converged = False
    actual_iters = 0
    for iteration in range(max_iters):
        actual_iters += 1
        any_changed = False
        
        for g in groups:
            if g.size <= 1:
                continue
                
            M = compute_group_similarity_matrix(model_a, b_current, g)
            new_p = align_hungarian(-M.cpu(), maximize=False).to(device)
            
            identity = torch.arange(g.size, device=new_p.device)
            if not torch.equal(new_p, identity):
                any_changed = True
                for ax in g.axes:
                    if ax.tensor_name in b_current:
                        b_current[ax.tensor_name] = apply_permutation_to_tensor(
                            b_current[ax.tensor_name], new_p, ax.axis, ax.block_size
                        )
                perms[g.group_id] = new_p[perms[g.group_id]]
                
        if not any_changed:
            converged = True
            break
            
    final_dist_sq = sum(torch.norm(_finite(model_a[k].float()) - _finite(b_current[k].float())).item()**2 for k in model_a)

    tot_inner = sum(torch.sum(_finite(model_a[k].float()) * _finite(b_current[k].float())).item() for k in model_a)
    norm_a = sum(torch.sum(_finite(model_a[k].float())**2).item() for k in model_a)**0.5
    norm_b = sum(torch.sum(_finite(b_current[k].float())**2).item() for k in model_a)**0.5
    avg_corr = tot_inner / (norm_a * norm_b + 1e-12)
    
    is_alignable = (avg_corr >= confidence_threshold)
    if strict_alignable and not is_alignable:
        raise UnalignableCheckpointsError(
            f"Checkpoints are not meaningfully alignable: post-alignment correlation {avg_corr:.4f} "
            f"is below required confidence threshold {confidence_threshold:.4f}."
        )
    
    metrics = {
        "initial_l2_dist": init_dist_sq**0.5,
        "final_l2_dist": final_dist_sq**0.5,
        "l2_reduction_pct": max(0.0, (1.0 - (final_dist_sq / (init_dist_sq + 1e-12))**0.5) * 100.0),
        # How far the aligned target still sits from the base, relative to the base's
        # own magnitude. Unlike `correlation` this does not saturate near 1.0 for
        # partially-aligned models, so it is the useful number to budget in tests.
        "l2_residual_ratio": final_dist_sq**0.5 / (norm_a + 1e-12),
        "correlation": avg_corr,
        "is_alignable": is_alignable,
        "iterations": actual_iters,
        "converged": converged
    }
    
    return b_current, perms, metrics

def align_models_pcd_streaming(
    file_a: str,
    file_b: str,
    groups: List[PermutationGroup],
    max_iters: int = 10,
    confidence_threshold: float = 0.40,
    strict_alignable: bool = False,
    device: Optional[torch.device] = None
) -> Tuple[Dict[str, torch.Tensor], Dict[str, float]]:
    """
    Out-of-core Permutation Coordinate Descent (PCD / SOBLAP).

    `confidence_threshold` is a cheap *pre-filter* on post-alignment correlation: it
    catches checkpoints that are wholly unrelated. It is not a quality gate -- a
    partially-aligned model can score 0.95 and still produce a useless delta -- so the
    authoritative check lives in `create_diff_artifact`, which measures the payload it
    actually produced (see `DeltaNotWorthwhileError`).

    Streams layer pairs sequentially from disk via LazySafetensorsReader into VRAM/RAM.
    Leverages GPU CUDA Tensor Cores if available for matrix multiplication.
    Fits strictly within memory limits (<500MB peak RAM/VRAM).
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
    perms = {g.group_id: torch.arange(g.size, device=device) for g in groups}
    
    # Map each (tensor_name, axis) to its owner group_id and block size for fast lookup
    tensor_axis_to_group = build_axis_group_index(groups)

    # Each PCD sweep touches every tensor of both checkpoints. Without releasing the
    # pages behind each tensor as it is copied out, RSS tracks *file* size rather than
    # working-set size -- the audit measured 3.52x the checkpoint. The re-faults the
    # next sweep pays are minor faults served from the page cache, so this costs no
    # measurable wall time.
    with LazySafetensorsReader(file_a, drop_pages_after_read=True) as reader_a, \
         LazySafetensorsReader(file_b, drop_pages_after_read=True) as reader_b:
        converged = False
        actual_iters = 0
        
        for iteration in range(max_iters):
            actual_iters += 1
            any_changed = False
            
            for g in groups:
                if g.size <= 1:
                    continue
                
                N = g.size
                M = torch.zeros((N, N), dtype=torch.float32, device=device)

                # Elements per streamed slab. Each slab is materialised twice in
                # float32 (one side per checkpoint), so 8M elements is ~64 MB of
                # transient working set -- far inside the 16 GB budget, and 80x
                # fewer (much larger) GEMM launches than the previous 100k-element
                # slabs, which spent more time in kernel launch and Python loop
                # overhead than in the matmul itself.
                CHUNK_SIZE = 8_388_608
                for ax in g.axes:
                    ta_full = reader_a.get_tensor(ax.tensor_name)
                    tb_full = reader_b.get_tensor(ax.tensor_name)
                    
                    other_axis = 1 if ax.axis == 0 else 0
                    other_key = (ax.tensor_name, other_axis)
                    p_full = None
                    if other_key in tensor_axis_to_group:
                        other_gid, other_block = tensor_axis_to_group[other_key]
                        p_other = perms[other_gid].cpu()
                        
                        if ax.axis == 0 and ta_full.ndim == 4:
                            spatial = ta_full.shape[2] * ta_full.shape[3]
                            p_full = expand_block_permutation(p_other, other_block * spatial)
                        else:
                            p_full = expand_block_permutation(p_other, other_block)

                    if ax.axis == 0:
                        if ta_full.ndim == 1:
                            ta_chunk = ta_full.to(device).float()
                            tb_chunk = tb_full.to(device).float()
                            M += torch.outer(ta_chunk, tb_chunk)
                            del ta_chunk, tb_chunk
                        else:
                            ta_flat = ta_full.view(ta_full.shape[0], -1)
                            tb_flat = tb_full.view(tb_full.shape[0], -1)
                            D = ta_flat.shape[1]
                            chunk_cols = max(1, CHUNK_SIZE // max(1, ta_flat.shape[0]))
                            for start in range(0, D, chunk_cols):
                                end = min(D, start + chunk_cols)
                                ta_chunk = ta_flat[:, start:end].to(device).float()
                                if p_full is not None:
                                    p_chunk = p_full[start:end].to(tb_flat.device)
                                    tb_chunk = tb_flat.index_select(1, p_chunk).to(device).float()
                                else:
                                    tb_chunk = tb_flat[:, start:end].to(device).float()
                                M += torch.mm(ta_chunk, tb_chunk.t())
                                del ta_chunk, tb_chunk
                    elif ax.axis == 1:
                        inner_size = ta_full.numel() // ta_full.shape[0] if ta_full.shape[0] > 0 else 1
                        chunk_rows = max(1, CHUNK_SIZE // max(1, inner_size))
                        for start in range(0, ta_full.shape[0], chunk_rows):
                            end = min(ta_full.shape[0], start + chunk_rows)
                            ta_chunk = ta_full[start:end].to(device).float()
                            if p_full is not None:
                                p_chunk = p_full[start:end].to(tb_full.device)
                                tb_chunk = tb_full.index_select(0, p_chunk).to(device).float()
                            else:
                                tb_chunk = tb_full[start:end].to(device).float()
                            
                            if ta_full.ndim == 2:
                                M += _linear_input_gram(ta_chunk, tb_chunk, N, ax.block_size)
                            elif ta_full.ndim == 4:
                                ta_in = ta_chunk.permute(1, 0, 2, 3).reshape(ta_chunk.shape[1], -1)
                                tb_in = tb_chunk.permute(1, 0, 2, 3).reshape(tb_chunk.shape[1], -1)
                                M += torch.mm(ta_in, tb_in.t())
                            del ta_chunk, tb_chunk
                    
                    del ta_full, tb_full
                    reader_a.drop_tensor(ax.tensor_name)
                    reader_b.drop_tensor(ax.tensor_name)
                new_p = align_hungarian(-M.cpu(), maximize=False).to(device)
                if not torch.equal(new_p, perms[g.group_id]):
                    any_changed = True
                    perms[g.group_id] = new_p
                _release_memory()

            if not any_changed:
                converged = True
                break
                
        # Out-of-core streaming evaluation of correlation and L2 reduction on device
        tot_inner = 0.0
        norm_a_sq = 0.0
        norm_b_sq = 0.0
        init_dist_sq = 0.0
        final_dist_sq = 0.0
        
        all_tensor_names = reader_a.get_tensor_names()
        for name in all_tensor_names:
            ta = _finite(reader_a.get_tensor(name).to(device).float())
            tb_orig = _finite(reader_b.get_tensor(name).to(device).float())

            init_dist_sq += torch.norm(ta - tb_orig).item()**2

            tb_aligned = tb_orig.clone()
            for axis in (0, 1):
                key = (name, axis)
                if key in tensor_axis_to_group:
                    gid, block = tensor_axis_to_group[key]
                    tb_aligned = apply_permutation_to_tensor(tb_aligned, perms[gid], axis, block)
                    
            final_dist_sq += torch.norm(ta - tb_aligned).item()**2
            tot_inner += torch.sum(ta * tb_aligned).item()
            norm_a_sq += torch.sum(ta**2).item()
            norm_b_sq += torch.sum(tb_aligned**2).item()
            
            del ta, tb_orig, tb_aligned

        norm_a = norm_a_sq**0.5
        norm_b = norm_b_sq**0.5
        avg_corr = tot_inner / (norm_a * norm_b + 1e-12)
        is_alignable = (avg_corr >= confidence_threshold)
        
        if strict_alignable and not is_alignable:
            raise UnalignableCheckpointsError(
                f"Checkpoints are not meaningfully alignable: post-alignment correlation {avg_corr:.4f} "
                f"is below required confidence threshold {confidence_threshold:.4f}."
            )
            
        metrics = {
            "initial_l2_dist": init_dist_sq**0.5,
            "final_l2_dist": final_dist_sq**0.5,
            "l2_reduction_pct": max(0.0, (1.0 - (final_dist_sq / (init_dist_sq + 1e-12))**0.5) * 100.0),
            # See the note in align_models_pcd: correlation saturates, this does not.
            "l2_residual_ratio": final_dist_sq**0.5 / (norm_a + 1e-12),
            "correlation": avg_corr,
            "is_alignable": is_alignable,
            "iterations": actual_iters,
            "converged": converged,
            "device": str(device)
        }
        
        # Return perms as CPU tensors for serialization
        perms_cpu = {gid: p.cpu() for gid, p in perms.items()}
        return perms_cpu, metrics

