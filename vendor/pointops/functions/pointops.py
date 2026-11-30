"""Device-aware Python wrapper for the `pointops` CUDA extension.

Derived from the official implementation shipped in
https://github.com/POSTECH-CVLab/point-transformer (lib/pointops/functions/pointops.py).

Two differences against the upstream file:

* upstream allocates every intermediate tensor with ``torch.cuda.FloatTensor`` /
  ``torch.cuda.IntTensor``, i.e. it can only run on a CUDA device.  Here the
  allocations follow the device of the input tensors, so the exact same code
  path also works with the pure-PyTorch CPU fallback shipped in
  ``cpu_backend/pointops_cuda.py``;
* ``queryandgroup`` returns the tuple ``(grouped, idx)`` instead of only
  ``grouped`` — this is the API the CrossTooth model was written against
  (``x_k, idx = pointops.queryandgroup(...)`` followed by
  ``x_v, _ = pointops.queryandgroup(..., idx=idx)``).

On a GPU the numerics are identical to upstream: the heavy lifting is still done
by the compiled ``pointops_cuda`` extension.
"""
from typing import Tuple

import torch
from torch.autograd import Function
import torch.nn as nn

import pointops_cuda


def _device_of(*tensors):
    for t in tensors:
        if t is not None:
            return t.device
    return torch.device("cpu")


class FurthestSampling(Function):
    @staticmethod
    def forward(ctx, xyz, offset, new_offset):
        """
        input: xyz: (n, 3), offset: (b), new_offset: (b)
        output: idx: (m)
        """
        assert xyz.is_contiguous()
        n, b, n_max = xyz.shape[0], offset.shape[0], offset[0]
        for i in range(1, b):
            n_max = max(offset[i] - offset[i - 1], n_max)
        device = _device_of(xyz)
        idx = torch.zeros(int(new_offset[b - 1].item()), dtype=torch.int32, device=device)
        tmp = torch.full((n,), 1e10, dtype=torch.float32, device=device)
        pointops_cuda.furthestsampling_cuda(b, n_max, xyz, offset, new_offset, tmp, idx)
        del tmp
        return idx


furthestsampling = FurthestSampling.apply


class KNNQuery(Function):
    @staticmethod
    def forward(ctx, nsample, xyz, new_xyz, offset, new_offset):
        """
        input: xyz: (n, 3), new_xyz: (m, 3), offset: (b), new_offset: (b)
        output: idx: (m, nsample), dist2: (m, nsample)
        """
        if new_xyz is None:
            new_xyz = xyz
        assert xyz.is_contiguous() and new_xyz.is_contiguous()
        m = new_xyz.shape[0]
        device = _device_of(new_xyz, xyz)
        idx = torch.zeros((m, nsample), dtype=torch.int32, device=device)
        dist2 = torch.zeros((m, nsample), dtype=torch.float32, device=device)
        pointops_cuda.knnquery_cuda(m, nsample, xyz, new_xyz, offset, new_offset, idx, dist2)
        return idx, torch.sqrt(dist2)


knnquery = KNNQuery.apply


class Grouping(Function):
    @staticmethod
    def forward(ctx, input, idx):
        """
        input: input: (n, c), idx : (m, nsample)
        output: (m, nsample, c)
        """
        assert input.is_contiguous() and idx.is_contiguous()
        m, nsample, n, c = idx.shape[0], idx.shape[1], input.shape[0], input.shape[1]
        device = _device_of(input)
        output = torch.zeros((m, nsample, c), dtype=torch.float32, device=device)
        pointops_cuda.grouping_forward_cuda(m, nsample, c, input, idx, output)
        ctx.n = n
        ctx.save_for_backward(idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        n = ctx.n
        idx, = ctx.saved_tensors
        m, nsample, c = grad_output.shape
        device = _device_of(grad_output)
        grad_input = torch.zeros((n, c), dtype=torch.float32, device=device)
        pointops_cuda.grouping_backward_cuda(m, nsample, c, grad_output, idx, grad_input)
        return grad_input, None


grouping = Grouping.apply


def queryandgroup(nsample, xyz, new_xyz, feat, idx, offset, new_offset, use_xyz=True):
    """Group the features of the k nearest neighbours of every query point.

    input: xyz: (n, 3), new_xyz: (m, 3), feat: (n, c), idx: (m, nsample),
           offset: (b), new_offset: (b)
    output: (grouped, idx)

        grouped -> (m, nsample, 3 + c) when ``use_xyz`` is True (the neighbour
                   coordinates come first), otherwise (m, nsample, c)
        idx     -> (m, nsample) indices of the neighbours

    NOTE: the upstream point-transformer wrapper returns only ``grouped``; the
    CrossTooth model expects the tuple ``(grouped, idx)`` and reuses ``idx`` for
    the value branch (``x_v, _ = pointops.queryandgroup(..., idx=idx)``), so the
    tuple return is what the model was written against.
    """
    assert xyz.is_contiguous() and new_xyz.is_contiguous() and feat.is_contiguous()
    if new_xyz is None:
        new_xyz = xyz
    if idx is None:
        idx, _ = knnquery(nsample, xyz, new_xyz, offset, new_offset)  # (m, nsample)

    n, m, c = xyz.shape[0], new_xyz.shape[0], feat.shape[1]
    grouped_xyz = xyz[idx.view(-1).long(), :].view(m, nsample, 3)  # (m, nsample, 3)
    grouped_xyz = grouped_xyz - new_xyz.unsqueeze(1)               # (m, nsample, 3)
    grouped_feat = feat[idx.view(-1).long(), :].view(m, nsample, c)  # (m, nsample, c)

    if use_xyz:
        return torch.cat((grouped_xyz, grouped_feat), -1), idx  # (m, nsample, 3+c)
    else:
        return grouped_feat, idx


class Subtraction(Function):
    @staticmethod
    def forward(ctx, input1, input2, idx):
        """
        input: input1: (n, c), input2: (n, c), idx: (n, nsample)
        output:  (n, nsample, c)
        """
        assert input1.is_contiguous() and input2.is_contiguous()
        n, c = input1.shape
        nsample = idx.shape[-1]
        device = _device_of(input1)
        output = torch.zeros((n, nsample, c), dtype=torch.float32, device=device)
        pointops_cuda.subtraction_forward_cuda(n, nsample, c, input1, input2, idx, output)
        ctx.save_for_backward(idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        idx, = ctx.saved_tensors
        n, nsample, c = grad_output.shape
        device = _device_of(grad_output)
        grad_input1 = torch.zeros((n, c), dtype=torch.float32, device=device)
        grad_input2 = torch.zeros((n, c), dtype=torch.float32, device=device)
        pointops_cuda.subtraction_backward_cuda(n, nsample, c, idx, grad_output, grad_input1, grad_input2)
        return grad_input1, grad_input2, None


subtraction = Subtraction.apply


class Aggregation(Function):
    @staticmethod
    def forward(ctx, input, position, weight, idx):
        """
        input: input: (n, c), position: (n, nsample, c), weight : (n, nsample, c'), idx: (n, nsample)
        output: (n, c)
        """
        assert input.is_contiguous() and position.is_contiguous() and weight.is_contiguous()
        n, nsample, c = position.shape
        w_c = weight.shape[-1]
        device = _device_of(input)
        output = torch.zeros((n, c), dtype=torch.float32, device=device)
        pointops_cuda.aggregation_forward_cuda(n, nsample, c, w_c, input, position, weight, idx, output)
        ctx.save_for_backward(input, position, weight, idx)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        input, position, weight, idx = ctx.saved_tensors
        n, nsample, c = position.shape
        w_c = weight.shape[-1]
        device = _device_of(grad_output)
        grad_input = torch.zeros((n, c), dtype=torch.float32, device=device)
        grad_position = torch.zeros((n, nsample, c), dtype=torch.float32, device=device)
        grad_weight = torch.zeros((n, nsample, w_c), dtype=torch.float32, device=device)
        pointops_cuda.aggregation_backward_cuda(n, nsample, c, w_c, input, position, weight, idx, grad_output, grad_input, grad_position, grad_weight)
        return grad_input, grad_position, grad_weight, None


aggregation = Aggregation.apply


def interpolation(xyz, new_xyz, feat, offset, new_offset, k=3):
    """
    input: xyz: (m, 3), new_xyz: (n, 3), feat: (m, c), offset: (b), new_offset: (b)
    output: (n, c)
    """
    assert xyz.is_contiguous() and new_xyz.is_contiguous() and feat.is_contiguous()
    idx, dist = knnquery(k, xyz, new_xyz, offset, new_offset)  # (n, 3), (n, 3)
    dist_recip = 1.0 / (dist + 1e-8)                           # (n, 3)
    norm = torch.sum(dist_recip, dim=1, keepdim=True)
    weight = dist_recip / norm                                # (n, 3)

    device = _device_of(new_xyz, feat)
    new_feat = torch.zeros((new_xyz.shape[0], feat.shape[1]), dtype=torch.float32, device=device)
    for i in range(k):
        new_feat += feat[idx[:, i].long(), :] * weight[:, i].unsqueeze(-1)
    return new_feat


class Interpolation(Function):
    @staticmethod
    def forward(ctx, xyz, new_xyz, input, offset, new_offset, k=3):
        """
        input: xyz: (m, 3), new_xyz: (n, 3), input: (m, c), offset: (b), new_offset: (b)
        output: (n, c)
        """
        assert xyz.is_contiguous() and new_xyz.is_contiguous() and input.is_contiguous()
        idx, dist = knnquery(k, xyz, new_xyz, offset, new_offset)  # (n, k), (n, k)
        dist_recip = 1.0 / (dist + 1e-8)
        norm = torch.sum(dist_recip, dim=1, keepdim=True)
        weight = dist_recip / norm

        n, c, m = new_xyz.shape[0], input.shape[1], input.shape[0]
        device = _device_of(new_xyz, input)
        output = torch.zeros((n, c), dtype=torch.float32, device=device)
        pointops_cuda.interpolation_forward_cuda(n, c, k, input, idx, weight, output)
        ctx.m, ctx.k = m, k
        ctx.save_for_backward(idx, weight)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        idx, weight = ctx.saved_tensors
        n, c = grad_output.shape
        k = ctx.k
        device = _device_of(grad_output)
        grad_input = torch.zeros((ctx.m, c), dtype=torch.float32, device=device)
        pointops_cuda.interpolation_backward_cuda(n, c, k, grad_output, idx, weight, grad_input)
        return None, None, grad_input, None, None, None
