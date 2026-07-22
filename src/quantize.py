import torch
import numpy as np


def quantize_phi(phi, bits):
    """COIN++ uniform quantization: clip to mean +/- 3 std, uniform bins.

    Returns (codes, lo, hi) where codes is a uint8 numpy array of integer
    codes in [0, 2**bits - 1], and (lo, hi) are the clipping bounds needed
    for dequantization.
    """
    if bits > 8:
        raise ValueError("bits must be <= 8 for uint8 storage")
    mu = phi.mean().item()
    sigma = phi.std().item()
    lo = mu - 3 * sigma
    hi = mu + 3 * sigma
    n_bins = 2 ** bits
    normalized = ((phi - lo) / (hi - lo)).clamp(0, 1)
    codes = torch.round(normalized * (n_bins - 1)).detach().cpu().numpy().astype(np.uint8)
    return codes, lo, hi


def dequantize_phi(codes, bits, lo, hi, device="cpu"):
    """Convert integer codes back to float phi tensor.

    Returns a float32 tensor on the specified device.
    """
    n_bins = 2 ** bits
    normalized = torch.from_numpy(codes.astype(np.float32)) / (n_bins - 1)
    return (normalized * (hi - lo) + lo).to(device)
