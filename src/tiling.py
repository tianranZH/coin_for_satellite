import torch
import numpy as np


def sample_random_tiles(img, tile_size, n_tiles):
    h, w = img.shape
    tiles = []
    for _ in range(n_tiles):
        x = np.random.randint(0, w - tile_size + 1)
        y = np.random.randint(0, h - tile_size + 1)
        tile = img[y:y + tile_size, x:x + tile_size]
        tiles.append(tile)
    return np.stack(tiles)


def _pad_amount(length, tile_size, stride):
    if stride == tile_size:
        return (tile_size - length % tile_size) % tile_size
    return (stride - (length - tile_size) % stride) % stride


def tile_image(img, tile_size, stride=None):
    """Split a 2-D image into (n_tiles, tile_size, tile_size) with reflection padding."""
    if stride is None:
        stride = tile_size
    h, w = img.shape
    pad_h = _pad_amount(h, tile_size, stride)
    pad_w = _pad_amount(w, tile_size, stride)
    padded = torch.nn.functional.pad(
        torch.from_numpy(img).unsqueeze(0).unsqueeze(0).float(),
        (0, pad_w, 0, pad_h), mode='reflect'
    )
    patches = torch.nn.functional.unfold(
        padded, kernel_size=tile_size, stride=stride
    )
    n_patches = patches.shape[-1]
    tiles = patches.reshape(tile_size, tile_size, n_patches).permute(2, 0, 1)
    return tiles.numpy(), (h, w)


def untile_image(tiles, spatial_shape, tile_size, stride=None, margin=0):
    """Reassemble (n_tiles, tile_size, tile_size) tiles into a 2-D image.

    When margin > 0, each tile is cropped by `margin` pixels on each side and
    the inner regions are stitched directly (no blending).  Boundary tiles keep
    their full extent on the image edge.

    When margin == 0 and tiles overlap, a simple average is used.
    """
    if stride is None:
        stride = tile_size
    h, w = spatial_shape
    pad_h = _pad_amount(h, tile_size, stride)
    pad_w = _pad_amount(w, tile_size, stride)
    padded_h, padded_w = h + pad_h, w + pad_w

    tiles_t = torch.from_numpy(np.asarray(tiles)).float()
    n_patches = tiles_t.shape[0]

    if margin > 0:
        n_cols = (padded_w - tile_size) // stride + 1
        n_rows = (padded_h - tile_size) // stride + 1
        out = torch.zeros(padded_h, padded_w)
        idx = 0
        for row in range(n_rows):
            for col in range(n_cols):
                top = margin if row > 0 else 0
                bot = tile_size - (margin if row < n_rows - 1 else 0)
                left = margin if col > 0 else 0
                right = tile_size - (margin if col < n_cols - 1 else 0)
                oy = row * stride + top
                ox = col * stride + left
                out[oy:oy + (bot - top), ox:ox + (right - left)] = \
                    tiles_t[idx, top:bot, left:right]
                idx += 1
        return out[:h, :w].numpy()

    patches = tiles_t.permute(1, 2, 0).reshape(1, -1, n_patches)
    folded = torch.nn.functional.fold(
        patches, output_size=(padded_h, padded_w),
        kernel_size=tile_size, stride=stride
    )

    if stride < tile_size:
        ones = torch.ones_like(patches)
        divisor = torch.nn.functional.fold(
            ones, output_size=(padded_h, padded_w),
            kernel_size=tile_size, stride=stride
        )
        folded = folded / divisor

    return folded[0, 0, :h, :w].numpy()
