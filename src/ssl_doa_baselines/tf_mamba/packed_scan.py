# The Mamba projection/convolution path is adapted from mamba-ssm 2.1.0.
# Copyright (c) 2023, Tri Dao, Albert Gu. Licensed under Apache-2.0;
# see MAMBA_LICENSE. Changes: local short-scan packing and guarded fallback.
"""Opt-in CUDA training backends for TF-Mamba's two sequence axes.

This uses mamba-ssm's installed causal convolution and selective scan. Only
the scan is packed: convolution and projections stay independent per row.
No installed module, global function or trainable parameter is replaced.
"""

import torch
import torch.nn.functional as F
from mamba_ssm import Mamba
from mamba_ssm.modules.mamba_simple import causal_conv1d_fn
from mamba_ssm.ops.selective_scan_interface import selective_scan_fn


def packed_selective_scan(u, delta, A, B, C, D, z, delta_bias, *, pack_size=16):
    """Scan FP32 rows independently, using reset tokens between packed rows.

    The caller supplies Mamba's real, strictly negative A and variable B/C
    of shape (batch, state, length). Unsupported numerical reset values fall
    back to the ordinary scan. No last-state/incremental API is exposed.
    """
    batch, channels, length = u.shape
    group = min(pack_size, batch)

    def ordinary():
        return selective_scan_fn(u, delta, A, B, C, D, z=z,
                                 delta_bias=delta_bias, delta_softplus=True)

    if group <= 1:
        return ordinary()
    # exp(-128) is zero in FP32, including the closest-to-zero element of A.
    # Include the bias scale so subtracting/adding a large bias cannot erase
    # the reset delta through cancellation. Reset values carry no gradients.
    a_max = A.detach().amax()
    reset = (-128.0 / a_max + 2 * delta_bias.detach().abs().amax()).clamp_min(128.0)
    valid = (a_max < 0) & torch.isfinite(A).all() & torch.isfinite(reset)
    if not bool(valid):
        return ordinary()

    padding = (-batch) % group
    packed_batch = (batch + padding) // group

    def pack(x):
        return (x.reshape(packed_batch, group, x.shape[1], length + 1)
                .permute(0, 2, 1, 3)
                .reshape(packed_batch, x.shape[1], group * (length + 1)))

    def zero_pad(x):
        return F.pad(x, (0, 1, 0, 0, 0, padding))

    reset_raw = (reset - delta_bias[None, :, None]).expand(batch, channels, 1)
    padded_delta = torch.cat([delta, reset_raw], dim=-1)
    packed_delta = pack(F.pad(padded_delta, (0, 0, 0, 0, 0, padding)))
    result = selective_scan_fn(
        pack(zero_pad(u)), packed_delta, A, pack(zero_pad(B)), pack(zero_pad(C)),
        D, z=pack(zero_pad(z)), delta_bias=delta_bias, delta_softplus=True,
    )
    return (result.reshape(packed_batch, channels, group, length + 1)
            .permute(0, 2, 1, 3).reshape(batch + padding, channels, length + 1)
            [:batch, :, :length].contiguous())


class PackedShortMamba(Mamba):
    """Mamba with unchanged parameters and a short-scan training fast path.

    Projection order follows Mamba 2.1's non-fused path. The original forward
    handles evaluation, AMP, long sequences and incremental inference.
    """

    def __init__(self, *args, scan_pack_size=16, **kwargs):
        super().__init__(*args, **kwargs)
        self.scan_pack_size = scan_pack_size

    def forward(self, hidden_states, inference_params=None):
        if (not self.training or not torch.is_grad_enabled()
                or inference_params is not None or torch.is_autocast_enabled()
                or hidden_states.device.type != "cuda"
                or hidden_states.dtype != torch.float32
                or self.in_proj.weight.dtype != torch.float32
                or not 1 <= hidden_states.shape[1] <= 64
                or hidden_states.shape[0] <= 1 or causal_conv1d_fn is None):
            return super().forward(hidden_states, inference_params=inference_params)

        batch, length, dim = hidden_states.shape
        # Match the original weight @ (D, batch*length) projection and layout.
        xz = self.in_proj.weight @ hidden_states.reshape(-1, dim).t()
        xz = xz.reshape(2 * self.d_inner, batch, length).permute(1, 0, 2)
        if self.in_proj.bias is not None:
            xz = xz + self.in_proj.bias.to(xz.dtype)[None, :, None]
        x, z = xz.chunk(2, dim=1)
        x = causal_conv1d_fn(x, self.conv1d.weight.squeeze(1), self.conv1d.bias,
                            activation=self.activation)
        projected = self.x_proj(x.transpose(1, 2).reshape(-1, self.d_inner))
        dt, B, C = projected.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = self.dt_proj.weight @ dt.t()
        delta = delta.reshape(self.d_inner, batch, length).permute(1, 0, 2)
        B = B.reshape(batch, length, self.d_state).transpose(1, 2).contiguous()
        C = C.reshape(batch, length, self.d_state).transpose(1, 2).contiguous()
        y = packed_selective_scan(
            x, delta, -self.A_log.float().exp(), B, C, self.D.float(), z,
            self.dt_proj.bias.float(), pack_size=self.scan_pack_size,
        )
        return self.out_proj(y.transpose(1, 2))


class PaddedFrequencyMamba(Mamba):
    """Pad one causal direction after BiMamba has selected its traversal order."""

    def forward(self, hidden_states, inference_params=None):
        length = hidden_states.shape[1]
        if (self.training and torch.is_grad_enabled() and hidden_states.is_cuda
                and inference_params is None and length == 253):
            padded = F.pad(hidden_states, (0, 0, 0, 256 - length))
            return super().forward(padded)[:, :length]
        return super().forward(hidden_states, inference_params=inference_params)


class AlignedShortMamba(Mamba):
    """Training-only, channel-contiguous convolution and aligned scan groups."""

    def __init__(self, *args, scan_pack_size=7, pad_to_256=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.scan_pack_size = scan_pack_size
        self.pad_to_256 = pad_to_256

    def forward(self, hidden_states, inference_params=None):
        if (not self.training or not torch.is_grad_enabled()
                or inference_params is not None or not hidden_states.is_cuda
                or self.in_proj.weight.dtype != torch.float32
                or self.d_inner % 8 or causal_conv1d_fn is None
                or not 1 <= hidden_states.shape[1] <= 64
                or hidden_states.shape[0] <= 1):
            return super().forward(hidden_states, inference_params=inference_params)

        batch, length, _ = hidden_states.shape
        # Leave at least one reset position and align each row to four tokens.
        # 34 -> 36, so seven rows fit the <=256-token CUDA scan specialization.
        width = (length // 4 + 1) * 4
        group = min(self.scan_pack_size, 256 // width, batch)
        padding = (-batch) % group
        groups = (batch + padding) // group
        span = group * width

        A = -self.A_log.float().exp()
        bias = self.dt_proj.bias.float()
        # A single raw delta must reset every channel after bias addition
        # and rounding to the actual scan dtype. Fall back on overflow.
        a_max = A.detach().amax()
        bias_max = bias.detach().abs().amax()
        raw = (-160.0 / a_max + 2 * bias_max).clamp_min(160.0)
        dtype = (torch.get_autocast_gpu_dtype() if torch.is_autocast_enabled()
                 else hidden_states.dtype)
        reset = raw.to(dtype)
        if not bool(torch.isfinite(A).all() & torch.isfinite(reset)
                    & (a_max < 0) & ((reset.float() - bias_max) * a_max <= -128)):
            return super().forward(hidden_states)

        # Pad the narrow input once. Convolution still sees separate rows.
        h = F.pad(hidden_states, (0, 0, 0, width - length, 0, padding))
        x, z = self.in_proj(h).chunk(2, dim=-1)
        x = causal_conv1d_fn(x.transpose(1, 2), self.conv1d.weight.squeeze(1),
                            self.conv1d.bias, activation=self.activation).transpose(1, 2)
        # Causal history and conv bias can make padded outputs nonzero.
        x[:, length:] = 0
        projected = self.x_proj(x.reshape(-1, self.d_inner))
        dt, B, C = projected.split([self.dt_rank, self.d_state, self.d_state], dim=-1)
        delta = (self.dt_proj.weight @ dt.t()).view(self.d_inner, batch + padding, width)
        delta[:, :, length:] = reset
        delta = delta.view(self.d_inner, groups, span).transpose(0, 1)

        def pack(tensor):
            return tensor.reshape(groups, span, -1).transpose(1, 2).contiguous()

        u, B, C, z = pack(x), pack(B), pack(C), pack(z)
        # Append only after the last reset. Never move a row boundary or
        # introduce padding into the independent causal convolutions.
        pad_scan = self.pad_to_256 and span == 252
        if pad_scan:
            u, delta, B, C, z = (F.pad(v, (0, 256 - span)) for v in (u, delta, B, C, z))
        y = selective_scan_fn(u, delta, A, B, C, self.D.float(),
                              z=z, delta_bias=bias, delta_softplus=True)
        if pad_scan:
            y = y[:, :, :span]
        out = self.out_proj(y.transpose(1, 2))
        return out.reshape(batch + padding, width, -1)[:batch, :length]
