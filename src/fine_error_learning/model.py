"""
Shared transformer residual model for fine_error_learning.

One shared model across all heliostats. Per heliostat, each calibration
measurement becomes one token:

    token_i = Linear( concat( CNN(flux_i) [d_img], scalars_i [8] ) )  →  d_model

(with ``use_flux=False`` the CNN is skipped and the image features are zero —
the images-on/off ablation is a config flag, not a code edit).

A pre-norm ``nn.TransformerEncoder`` with NO positional encoding (permutation
invariance by design) processes the token set; ``src_key_padding_mask`` and
masked mean pooling handle heliostats with fewer than K real measurements.

The pooled vector is concatenated with the normalized warm-start vector θ_KR
(24) and the heliostat position (3), and an MLP predicts the 24-D correction
Δθ. The final layer is zero-initialized (Δθ = 0 at epoch 0, so training starts
exactly at the stage-1 warm start). Unbounded mode scales the raw output by
``output_gain × PARAMETER_SCALE`` — Adam's ~lr-sized first steps would
otherwise move Δθ by ~0.05 rad/m at once and throw the beam off target; a
tanh × bounds fallback (old scheme) is kept behind the ``bounded_head`` flag.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from fine_error_learning import pipeline as fel_pipeline
from fine_error_learning.data import N_SCALARS

_CNN_OUT_CHANNELS = 64


def _flux_moments(flux: torch.Tensor) -> torch.Tensor:
    """Return [total, cx, cy, var_x, var_y, cov_xy] for ``[B, K, H, W]``."""
    _, _, height, width = flux.shape
    weights = flux.clamp_min(0.0)
    total = weights.sum(dim=(-2, -1)).clamp_min(1e-12)
    x = torch.linspace(-1.0, 1.0, width, device=flux.device, dtype=flux.dtype)
    y = torch.linspace(-1.0, 1.0, height, device=flux.device, dtype=flux.dtype)
    cx = (weights * x.view(1, 1, 1, width)).sum(dim=(-2, -1)) / total
    cy = (weights * y.view(1, 1, height, 1)).sum(dim=(-2, -1)) / total
    dx = x.view(1, 1, 1, width) - cx[:, :, None, None]
    dy = y.view(1, 1, height, 1) - cy[:, :, None, None]
    var_x = (weights * dx.square()).sum(dim=(-2, -1)) / total
    var_y = (weights * dy.square()).sum(dim=(-2, -1)) / total
    cov_xy = (weights * dx * dy).sum(dim=(-2, -1)) / total
    return torch.stack([torch.log1p(total), cx, cy, var_x, var_y, cov_xy], dim=-1)


def _flux_summaries(flux: torch.Tensor) -> torch.Tensor:
    """Return six moments, or six GT-minus-prediction comparison summaries."""
    if flux.ndim == 4:
        return _flux_moments(flux)
    gt, predicted = flux[:, :, 0], flux[:, :, 1]
    gt_moments = _flux_moments(gt)
    predicted_moments = _flux_moments(predicted)
    moment_delta = gt_moments[..., 1:] - predicted_moments[..., 1:]
    pixel_mse = (gt - predicted).square().mean(dim=(-2, -1), keepdim=False)
    return torch.cat([moment_delta, pixel_mse.unsqueeze(-1)], dim=-1)


class FluxCNN(nn.Module):
    """
    Lightweight shared CNN encoder for grayscale flux images.

    Architecture (for a 256×256 input):
        Conv2d(1→16,  k=3, stride=2, pad=1) → GELU   → 128×128
        Conv2d(16→32, k=3, stride=2, pad=1) → GELU   → 64×64
        Conv2d(32→64, k=3, stride=2, pad=1) → GELU   → 32×32
        AdaptiveAvgPool2d(1)                           → [64]
        Linear(64 → d_img)
    """

    def __init__(self, d_img: int, in_channels: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, _CNN_OUT_CHANNELS, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Linear(_CNN_OUT_CHANNELS, d_img)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Args:
            images: (N, H, W) float32, values in [0, 1]
        Returns:
            (N, d_img)
        """
        x = images.unsqueeze(1) if images.ndim == 3 else images
        x = self.conv(x)         # (N, 64, 1, 1)
        x = x.flatten(1)         # (N, 64)
        return self.proj(x)      # (N, d_img)


class FelTransformerModel(nn.Module):
    """
    Set-transformer residual model: measurement set → 24-D Δθ.

    forward():
        flux       : [B, K, H, W] or None (when use_flux=False)
        scalars    : [B, K, 8]  — standardized incident-ray xyz + motor + target center
        mask       : [B, K] bool — True for real measurements, False for padding
        theta_kr   : [B, 24] — frozen warm-start vector (normalized internally)
        positions  : [B, 3]  — absolute heliostat ENU position (normalized internally)
        returns    : [B, 24] Δθ in the pipeline's parameter ordering
    """

    def __init__(
        self,
        d_model: int = 128,
        n_heads: int = 4,
        n_layers: int = 2,
        d_ff: int = 512,
        dropout: float = 0.1,
        d_img: int = 64,
        use_flux: bool = True,
        bounded_head: bool = False,
        output_gain: float = 0.01,
        query_decoder: bool = False,
        active_output_indices: tuple[int, ...] | None = None,
        paired_images: bool = False,
        use_flux_summaries: bool = False,
        query_residual_bound_mrad: float = 3.0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.d_img = d_img
        self.use_flux = use_flux
        self.bounded_head = bounded_head
        self.query_decoder = query_decoder
        self.paired_images = paired_images
        self.use_flux_summaries = use_flux_summaries
        self.active_output_indices = active_output_indices
        n_outputs = (
            len(active_output_indices)
            if active_output_indices is not None
            else fel_pipeline.N_PARAMS
        )

        # Token construction
        self.cnn = FluxCNN(d_img, in_channels=2 if paired_images else 1) if use_flux else None
        summary_features = 6 if use_flux_summaries else 0
        self.token_proj = nn.Linear(d_img + N_SCALARS + summary_features, d_model)

        # Transformer encoder (pre-norm, batch-first, no positional encoding)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        # Experiment B: query-conditioned decoder. A query token built from a
        # (standardized) sun direction cross-attends to the encoder memory →
        # Δθ conditioned on sun position instead of one static Δθ per heliostat.
        if query_decoder:
            self.query_proj = nn.Linear(N_SCALARS, d_model)
            decoder_layer = nn.TransformerDecoderLayer(
                d_model=d_model,
                nhead=n_heads,
                dim_feedforward=d_ff,
                dropout=dropout,
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=1)
            self.query_head = nn.Linear(d_model, 2)
            nn.init.zeros_(self.query_head.weight)
            nn.init.zeros_(self.query_head.bias)
            self.register_buffer(
                "query_residual_bound",
                torch.tensor(float(query_residual_bound_mrad) / 1000.0),
            )

        # Output head: (d_model + 24 + 3) → 24, final layer zero-initialized
        self.head = nn.Sequential(
            nn.Linear(d_model + fel_pipeline.N_PARAMS + 3, 256),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(256, 64),
            nn.GELU(),
            nn.Linear(64, n_outputs),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

        self.register_buffer("param_scale", fel_pipeline.PARAMETER_SCALE.clone())
        self.register_buffer("residual_bounds", fel_pipeline.RESIDUAL_BOUNDS.clone())
        # Unbounded mode: Δθ = raw × output_scale. Adam takes ~lr-sized steps on
        # the head weights regardless of gradient magnitude, so without a small
        # gain the very first step already moves Δθ by ~0.05 rad/m — physically
        # enormous (the beam leaves the target) and training diverges. The gain
        # keeps per-step Δθ at ~1e-4 × scale while staying unbounded in range.
        self.register_buffer(
            "output_scale", fel_pipeline.PARAMETER_SCALE.clone() * output_gain
        )
        if active_output_indices is not None:
            self.register_buffer(
                "active_output_scale",
                self.output_scale[list(active_output_indices)].clone(),
            )

    def _encode(
        self,
        flux: torch.Tensor | None,
        scalars: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Token construction + encoder. Returns memory [B, K, d_model]."""
        device = self.param_scale.device
        batch_size, k = scalars.shape[:2]

        if self.use_flux and flux is not None:
            image_features = self.cnn(flux.reshape(batch_size * k, *flux.shape[2:]))
            image_features = image_features.reshape(batch_size, k, self.d_img)
        else:
            image_features = scalars.new_zeros(batch_size, k, self.d_img)

        token_parts = [image_features, scalars]
        if self.use_flux_summaries:
            if flux is None:
                raise ValueError("Flux summaries require flux inputs.")
            token_parts.append(_flux_summaries(flux))
        tokens = self.token_proj(torch.cat(token_parts, dim=-1))
        # src_key_padding_mask: True marks positions to IGNORE (padding).
        return self.encoder(tokens, src_key_padding_mask=~mask.to(device))

    def _apply_head(self, combined: torch.Tensor) -> torch.Tensor:
        raw = self.head(combined)
        if self.active_output_indices is not None:
            delta = raw.new_zeros(*raw.shape[:-1], fel_pipeline.N_PARAMS)
            if self.bounded_head:
                values = torch.tanh(raw) * self.residual_bounds[
                    list(self.active_output_indices)
                ]
            else:
                values = raw * self.active_output_scale
            delta[..., list(self.active_output_indices)] = values
            return delta
        if self.bounded_head:
            return torch.tanh(raw) * self.residual_bounds
        return raw * self.output_scale

    def _globals(self, theta_kr: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        device = self.param_scale.device
        return torch.cat(
            [
                theta_kr.to(device) / self.param_scale,
                positions.to(device) / fel_pipeline.POSITION_SCALE_M,
            ],
            dim=-1,
        )

    def forward(
        self,
        flux: torch.Tensor | None,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        theta_kr: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        device = self.param_scale.device
        encoded = self._encode(flux, scalars, mask)

        # Masked mean pooling over real tokens only.
        weights = mask.to(device).unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)

        combined = torch.cat([pooled, self._globals(theta_kr, positions)], dim=-1)
        return self._apply_head(combined)

    def forward_queries(
        self,
        flux: torch.Tensor | None,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        theta_kr: torch.Tensor,
        positions: torch.Tensor,
        query_features: torch.Tensor,
    ) -> torch.Tensor:
        """Predict a query-conditioned correction for the transformer variant."""
        device = self.param_scale.device
        memory = self._encode(flux, scalars, mask)
        queries = self.query_proj(query_features.to(device))
        decoded = self.decoder(
            tgt=queries,
            memory=memory,
            memory_key_padding_mask=~mask.to(device),
        )
        _, query_count, _ = decoded.shape
        globals_q = self._globals(theta_kr, positions).unsqueeze(1).expand(
            -1, query_count, -1
        )
        weights = mask.to(device).unsqueeze(-1).to(memory.dtype)
        pooled = (memory * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        static_combined = torch.cat(
            [pooled, self._globals(theta_kr, positions)], dim=-1
        )
        static_delta = self._apply_head(static_combined).unsqueeze(1).expand(
            -1, query_count, -1
        )
        query_values = torch.tanh(self.query_head(decoded)) * self.query_residual_bound
        query_delta = query_values.new_zeros(
            query_values.shape[0], query_values.shape[1], fel_pipeline.N_PARAMS
        )
        query_delta[..., 13:15] = query_values
        return static_delta + query_delta


class FelDeepSets6Model(nn.Module):
    """Small static FEL residual model for the identifiable pointing DoFs.

    Each calibration measurement is represented by eight scalar inputs and six
    flux moments (total intensity, centroid, and covariance). A shared MLP
    encodes the unordered measurement set; masked mean pooling produces one
    heliostat embedding. The head predicts corrections only for the four
    rotation and two actuator-initial-angle parameters used by Stage 1.
    """

    _ORIENTATION_INDICES = (0, 1, 2, 3, 13, 14)

    def __init__(self, d_model: int = 64, d_ff: int = 128, dropout: float = 0.05,
                 output_gain: float = 0.01) -> None:
        super().__init__()
        self.d_model = d_model
        self.token_mlp = nn.Sequential(
            nn.Linear(N_SCALARS + 6, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.GELU(),
        )
        self.head = nn.Sequential(
            nn.Linear(d_model + fel_pipeline.N_PARAMS + 3, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, 6),
        )
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)
        self.register_buffer("param_scale", fel_pipeline.PARAMETER_SCALE.clone())
        self.register_buffer(
            "orientation_scale",
            fel_pipeline.PARAMETER_SCALE[list(self._ORIENTATION_INDICES)].clone()
            * output_gain,
        )

    @staticmethod
    def _flux_moments(flux: torch.Tensor) -> torch.Tensor:
        """Return scale-stable [total, cx, cy, var_x, var_y, cov_xy] moments."""
        return _flux_moments(flux)

    def forward(
        self,
        flux: torch.Tensor | None,
        scalars: torch.Tensor,
        mask: torch.Tensor,
        theta_kr: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        """Predict a full 24-D residual with only the six pointing entries active."""
        if flux is None:
            raise ValueError("FelDeepSets6Model requires flux moments.")
        moments = self._flux_moments(flux)
        tokens = self.token_mlp(torch.cat([scalars, moments], dim=-1))
        weights = mask.unsqueeze(-1).to(tokens.dtype)
        pooled = (tokens * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        globals_ = torch.cat(
            [
                theta_kr / self.param_scale,
                positions / fel_pipeline.POSITION_SCALE_M,
            ],
            dim=-1,
        )
        orientation_delta = self.head(torch.cat([pooled, globals_], dim=-1))
        orientation_delta = orientation_delta * self.orientation_scale
        delta = orientation_delta.new_zeros(
            orientation_delta.shape[0], fel_pipeline.N_PARAMS
        )
        delta[:, self._ORIENTATION_INDICES] = orientation_delta
        return delta


def build_model(cfg) -> nn.Module:
    """Construct the configured FEL architecture."""
    architecture = getattr(cfg, "ARCHITECTURE", "transformer")
    if architecture == "deepsets6":
        return FelDeepSets6Model(
            d_model=cfg.D_MODEL,
            d_ff=cfg.D_FF,
            dropout=cfg.DROPOUT,
            output_gain=getattr(cfg, "OUTPUT_GAIN", 0.01),
        )
    if architecture == "transformer":
        return FelTransformerModel(
            d_model=cfg.D_MODEL,
            n_heads=cfg.N_HEADS,
            n_layers=cfg.N_LAYERS,
            d_ff=cfg.D_FF,
            dropout=cfg.DROPOUT,
            d_img=cfg.D_IMG,
            use_flux=cfg.USE_FLUX,
            bounded_head=cfg.BOUNDED_HEAD,
            output_gain=getattr(cfg, "OUTPUT_GAIN", 0.01),
            query_decoder=getattr(cfg, "QUERY_DECODER", False),
            active_output_indices=getattr(cfg, "ACTIVE_OUTPUT_INDICES", None),
            paired_images=getattr(cfg, "PAIRED_IMAGES", False),
            use_flux_summaries=getattr(cfg, "USE_FLUX_SUMMARIES", False),
            query_residual_bound_mrad=getattr(cfg, "QUERY_RESIDUAL_BOUND_MRAD", 3.0),
        )
    raise ValueError(f"Unsupported FEL architecture: {architecture!r}")
