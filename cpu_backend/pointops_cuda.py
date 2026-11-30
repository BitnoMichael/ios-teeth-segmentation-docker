"""Pure-PyTorch CPU implementation of the `pointops_cuda` extension API.

The image ships the real CUDA extension (built from the official Point
Transformer sources).  This module is a drop-in replacement with the exact same
function signatures, used only when ``POINT_OPS_BACKEND=cpu`` is requested — e.g.
for a CPU-only Hugging Face job, for debugging, or to smoke-test the pipeline
without a GPU.

Semantics follow the CUDA kernels 1:1:

* ``knnquery_cuda``    -> squared euclidean distances, neighbours sorted ascending
* ``furthestsampling_cuda`` -> classic farthest point sampling (first point kept)
* ``grouping_forward_cuda`` -> gather of the k neighbours of every query point
* ``interpolation_forward_cuda`` -> inverse-distance weighted interpolation

All tensors are filled in place, exactly like the CUDA kernels do.
"""
import torch


def _blocks(offset, new_offset):
    """Yield (start_n, end_n, start_m, end_m) per batch.

    ``offset`` / ``new_offset`` are cumulative end offsets of length b (b = batch
    size), which is the convention used by the model code:
    ``offset = torch.tensor([point_size * (i + 1) for i in range(batch_size)])``.
    """
    b = int(offset.numel())
    for bi in range(b):
        start_n = 0 if bi == 0 else int(offset[bi - 1])
        end_n = int(offset[bi])
        start_m = 0 if bi == 0 else int(new_offset[bi - 1])
        end_m = int(new_offset[bi])
        yield start_n, end_n, start_m, end_m


def knnquery_cuda(m, nsample, xyz, new_xyz, offset, new_offset, idx, dist2):
    """idx: (m, nsample) int32, dist2: (m, nsample) float32 — filled in place."""
    for start_n, end_n, start_m, end_m in _blocks(offset, new_offset):
        if end_m <= start_m:
            continue
        query = new_xyz[start_m:end_m].float()          # (mq, 3)
        ref = xyz[start_n:end_n].float()                 # (nr, 3)
        # squared euclidean distances, (mq, nr)
        d2 = torch.cdist(query.unsqueeze(0), ref.unsqueeze(0)).squeeze(0) ** 2
        k = min(nsample, ref.shape[0])
        vals, ids = torch.topk(d2, k, dim=1, largest=False, sorted=True)
        if k < nsample:  # pad by repeating the farthest neighbour
            vals = torch.cat([vals, vals[:, -1:].expand(-1, nsample - k)], dim=1)
            ids = torch.cat([ids, ids[:, -1:].expand(-1, nsample - k)], dim=1)
        idx[start_m:end_m, :] = (ids + start_n).to(idx.dtype)
        dist2[start_m:end_m, :] = vals.to(dist2.dtype)


def furthestsampling_cuda(b, n, xyz, offset, new_offset, tmp, idx):
    """idx: (m) int32 — filled in place with the sampled point indices."""
    for start_n, end_n, start_m, end_m in _blocks(offset, new_offset):
        if end_m <= start_m:
            continue
        pts = xyz[start_n:end_n].float()                # (nr, 3)
        nr = pts.shape[0]
        idx[start_m] = start_n
        dist = torch.full((nr,), 1e10, dtype=torch.float32, device=pts.device)
        for j in range(start_m + 1, end_m):
            last = int(idx[j - 1])
            d = ((pts - pts[last]) ** 2).sum(dim=1)
            dist = torch.minimum(dist, d)
            best_local = int(torch.argmax(dist))
            idx[j] = start_n + best_local
        tmp[start_n:end_n] = dist


def grouping_forward_cuda(m, nsample, c, input, idx, output):
    """output: (m, nsample, c) — filled in place."""
    idx_l = idx.long()
    output.copy_(input[idx_l.reshape(-1)].reshape(m, nsample, c).float())


def grouping_backward_cuda(m, nsample, c, grad_output, idx, grad_input):
    idx_l = idx.long().reshape(-1)
    grad_input.index_add_(0, idx_l, grad_output.reshape(-1, c).float())


def interpolation_forward_cuda(n, c, k, input, idx, weight, output):
    """output: (n, c) — filled in place."""
    idx_l = idx.long()
    for i in range(k):
        output += input[idx_l[:, i]] * weight[:, i].unsqueeze(-1)


def interpolation_backward_cuda(n, c, k, grad_output, idx, weight, grad_input):
    idx_l = idx.long()
    for i in range(k):
        grad_input.index_add_(0, idx_l[:, i], grad_output * weight[:, i].unsqueeze(-1))


def subtraction_forward_cuda(n, nsample, c, input1, input2, idx, output):
    idx_l = idx.long()
    output.copy_((input1.unsqueeze(1) - input2[idx_l]).reshape(n, nsample, c).float())


def subtraction_backward_cuda(n, nsample, c, idx, grad_output, grad_input1, grad_input2):
    idx_l = idx.long()
    grad_input1.copy_(grad_output.sum(dim=1))
    grad_input2.index_add_(0, idx_l.reshape(-1), -grad_output.reshape(-1, c).float())


def aggregation_forward_cuda(n, nsample, c, w_c, input, position, weight, idx, output):
    """output: (n, c) — filled in place.

    Mirrors the CUDA kernel:
        output[i, k] = sum_j (input[idx[i, j], k] + position[i, j, k]) * weight[i, j, k % w_c]
    """
    idx_l = idx.long()
    out = torch.zeros_like(output)
    for j in range(nsample):
        gathered = input[idx_l[:, j]]                     # (n, c)
        pos = position[:, j, :]                          # (n, c)
        w = weight[:, j, :]                              # (n, w_c)
        if w_c < c:
            w = w.repeat(1, (c + w_c - 1) // w_c)[:, :c]  # column k uses w[k % w_c]
        out += (gathered + pos) * w
    output.copy_(out)


def aggregation_backward_cuda(n, nsample, c, w_c, input, position, weight, idx,
                               grad_output, grad_input, grad_position, grad_weight):
    raise NotImplementedError("CPU backend only implements the forward pass")
