"""Training-time augmentations from the paper, adapted to variable-length masked tokens.

- Mixup (originally ``randperm_audio`` in the old token_encoder.py): each clip's audio tokens
  are blended with another clip from the batch, ``x = lam * x + (1 - lam) * x[perm]`` with one
  ``lam`` per batch drawn from an asymmetric Beta(0.4, 0.4), so ``lam`` is in [0.5, 1] and the
  original clip dominates. Captions are not mixed.
- Spectrogram noise: the clip's mel spectrogram is resized to the shape of its audio tokens
  and added to them before the final projection into the decoder (training only).
"""

from typing import Any, Dict, Iterable, Union

import torch
from torch import Tensor
from torch.distributions.beta import Beta
from torch.nn import functional as F


def sample_lambda(alpha: float = 0.4, asymmetric: bool = True, size: Iterable[int] = ()) -> Tensor:
    """Mixing ratio. With ``asymmetric`` it is always in [0.5, 1]."""
    size = torch.Size(size)
    dtype = torch.get_default_dtype()
    if alpha == 0.0:
        if asymmetric:
            return torch.full(size, 1.0, dtype=dtype)
        return torch.rand(size).ge(0.5).to(dtype)
    beta = Beta(torch.as_tensor(alpha, dtype=dtype), torch.as_tensor(alpha, dtype=dtype))
    lam = beta.sample(size)
    if asymmetric:
        lam = torch.max(lam, 1.0 - lam)
    return lam


def randperm_diff(size: int, device: Union[str, torch.device, None] = None,
                  generator: Union[None, int, torch.Generator] = None) -> Tensor:
    """Random permutation with no fixed points, so no clip is mixed with itself."""
    if size < 2:
        raise ValueError(f"Invalid argument {size=} < 2 for randperm_diff.")
    if isinstance(generator, int):
        generator = torch.Generator().manual_seed(generator)
    kwargs: Dict[str, Any] = dict(generator=generator, device=device)
    arange = torch.arange(size, device=device)
    perm = torch.randperm(size, **kwargs)
    while perm.eq(arange).any():
        perm = torch.randperm(size, **kwargs)
    return perm


def mask_aware_mixup(tokens: Tensor, mask: Tensor, alpha: float = 0.4):
    """Mix padded token sequences [B, T, H] across the batch.

    Padded positions are zero, so where only the partner clip has tokens the result is
    ``(1 - lam) * partner``. The returned mask is the union of both clips' masks.
    Batches of one clip are returned unchanged.
    """
    if tokens.shape[0] < 2:
        return tokens, mask, None
    lam = sample_lambda(alpha, asymmetric=True).to(device=tokens.device, dtype=tokens.dtype)
    perm = randperm_diff(tokens.shape[0], tokens.device)
    mixed = tokens * lam + tokens[perm] * (1.0 - lam)
    mixed_mask = mask | mask[perm]
    return mixed.masked_fill(~mixed_mask.unsqueeze(-1), 0), mixed_mask, {"perm": perm, "lam": lam}


def resize_spec(specs: Tensor, spec_lengths, token_lengths, width: int,
                layout: str = "freq_as_tokens") -> Tensor:
    """Resize each clip's mel spectrogram [n_mels, frames] to its own [T_i, width] and pad.

    ``freq_as_tokens`` reproduces the original code: mel bins are stretched over the token
    axis and time over the feature axis. ``time_as_tokens`` aligns time with the tokens and
    stretches the mel bins over the feature axis.
    specs [B, n_mels, max_frames]; returns [B, max(token_lengths), width], zero past T_i.
    """
    if layout not in ("freq_as_tokens", "time_as_tokens"):
        raise ValueError(f"Unknown spec layout {layout!r}.")
    batch = specs.shape[0]
    max_tokens = max(int(t) for t in token_lengths)
    out = specs.new_zeros(batch, max_tokens, width)
    for i in range(batch):
        spec = specs[i, :, :int(spec_lengths[i])]  # [n_mels, frames]
        if layout == "time_as_tokens":
            spec = spec.transpose(0, 1)  # [frames, n_mels]
        tokens = int(token_lengths[i])
        if tokens == 0 or spec.numel() == 0:
            continue
        out[i, :tokens] = F.interpolate(
            spec[None, None], size=(tokens, width), mode="bilinear", align_corners=False
        )[0, 0]
    return out
