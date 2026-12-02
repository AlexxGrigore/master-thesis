"""Preprocessing applied to predicted flux bitmaps before centroid extraction."""

import math

import torch


def preprocess_predicted_flux(
    flux: torch.Tensor,
    blur_sigma: float,
    denoise_rounds: int = 0,
) -> torch.Tensor:
    """Peak-normalize, optionally denoise and Gaussian-blur, peak-normalize ``[N, H, W]`` flux.

    ``denoise_rounds`` > 0 inserts that many bilinear up/down-sampling passes before the blur,
    i.e. the contour-loss denoising pipeline. Those passes remove the spatially correlated part
    of the Monte-Carlo ray noise, which a Gaussian alone leaves behind: on BA72 the upper-edge
    jitter between two renders of the same scene drops from 1.18 mrad (blur only) to 0.39 mrad
    (2 rounds + sigma 4.5). The sigma/rounds default to a no-op, preserving prior behavior; the
    loss-comparison runs set them from cfg (see new_outputs/real_image_noise/PREPROC_MATCH.md,
    where sigma 4.5 matches the roughness of real PAINT flux images).
    """

    def peak_normalize(images: torch.Tensor) -> torch.Tensor:
        peak = images.amax(dim=(-2, -1), keepdim=True).clamp_min(1e-12)
        return images / peak

    normalized = peak_normalize(flux.clamp_min(0.0))
    if denoise_rounds > 0:
        height, width = normalized.shape[-2:]
        x = normalized.unsqueeze(1)
        for _ in range(denoise_rounds):
            x = torch.nn.functional.interpolate(x, scale_factor=2, mode="bilinear",
                                                align_corners=False)
            x = torch.nn.functional.interpolate(x, size=(height, width), mode="bilinear",
                                                align_corners=False)
        normalized = peak_normalize(x.squeeze(1))
    if blur_sigma <= 0:
        return normalized
    # 3 sigma keeps 99.7% of the kernel mass; the old 4 sigma only widened the kernel (37 taps at
    # sigma 4.5). 3 sigma also matches loss_axis_bias.gaussian_blur, i.e. the exact filter the
    # sigma was chosen with when matching real PAINT image roughness.
    radius = max(1, int(math.ceil(3 * blur_sigma)))
    coordinates = torch.arange(
        -radius,
        radius + 1,
        device=flux.device,
        dtype=flux.dtype,
    )
    kernel_1d = torch.exp(-0.5 * (coordinates / blur_sigma).square())
    kernel_1d = kernel_1d / kernel_1d.sum()
    # Separable (two 1D passes) and chunked over the batch. A single 2D conv with this kernel
    # allocates an im2col workspace of batch x pixels x kernel^2 floats, which at sigma 4.5
    # (37x37 kernel) reached ~8 GB for one split and was what made parallel runs panic the machine.
    row = kernel_1d.view(1, 1, 1, -1)
    col = kernel_1d.view(1, 1, -1, 1)
    chunks = []
    for start in range(0, normalized.shape[0], 16):
        x = normalized[start:start + 16].unsqueeze(1)
        x = torch.nn.functional.conv2d(x, row, padding=(0, radius))
        x = torch.nn.functional.conv2d(x, col, padding=(radius, 0))
        chunks.append(x.squeeze(1))
    blurred = torch.cat(chunks) if len(chunks) > 1 else chunks[0]
    return peak_normalize(blurred)
