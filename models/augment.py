"""The two training-time tricks from the ASE-SDA paper, adapted to our pipeline.

The original code assumed every clip was exactly 94 tokens long. Since the encoder
refactor, clips have different lengths (padded + a mask), so both tricks had to be
rewritten to respect the mask.

1. Mixup (was randperm_audio in the old token_encoder.py): every clip gets blended with
   another random clip from the same batch:  x = lam * x + (1 - lam) * x[other].
   lam is always between 0.5 and 1, so the original clip is always the "main" sound and
   the other clip just acts like background noise. The captions are NOT mixed, so the
   model learns to describe the main sound and ignore the extra stuff.

2. Spectrogram noise: the clip's mel spectrogram is stretched to the same shape as its
   audio tokens and added on top of them right before the final projection into the
   decoder. The paper treats this as a kind of "noise" that also gives the decoder some
   low-level frequency information back. Only used during training.
"""

from typing import Any, Dict, Iterable, Union

import torch
from torch import Tensor
from torch.distributions.beta import Beta
from torch.nn import functional as F


def sample_lambda(alpha: float = 0.4, asymmetric: bool = True, size: Iterable[int] = ()) -> Tensor:
    """Pick the mixing weight lam from a Beta(alpha, alpha) distribution.

    With alpha = 0.4 most values land close to 0 or 1, so most of the time the mix is
    pretty light. asymmetric=True flips anything below 0.5, so lam is always in [0.5, 1].
    (Same behaviour as the original sample_lambda in the ASE-SDA code.)
    """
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
    """Shuffle the batch indices so that no clip ends up paired with itself.

    We just keep reshuffling until nothing is in its original spot. With batch size 8
    this only takes a couple of tries.
    """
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
    """Mixup for padded token sequences [B, T, H] with a mask [B, T].

    The tricky part compared to the original: two clips can have different lengths.
    Padded positions are zero, so if clip A is shorter than its partner B, the end of
    the mixed clip is just (1 - lam) * B. We treat those positions as real (the mask
    becomes A's mask OR B's mask), otherwise the model would ignore part of the mix.
    One lam is used for the whole batch, like in the paper's code.
    """
    # Can't mix a single clip with "another" one, so just return it untouched.
    if tokens.shape[0] < 2:
        return tokens, mask, None
    lam = sample_lambda(alpha, asymmetric=True).to(device=tokens.device, dtype=tokens.dtype)
    perm = randperm_diff(tokens.shape[0], tokens.device)
    mixed = tokens * lam + tokens[perm] * (1.0 - lam)
    mixed_mask = mask | mask[perm]
    # Keep padding at exactly zero so it doesn't leak anything.
    return mixed.masked_fill(~mixed_mask.unsqueeze(-1), 0), mixed_mask, {"perm": perm, "lam": lam}


def resize_spec(specs: Tensor, spec_lengths, token_lengths, width: int,
                layout: str = "freq_as_tokens") -> Tensor:
    """Stretch each clip's mel spectrogram to the size of its own audio tokens.

    specs is [B, n_mels, max_frames] (padded in the collator), and the result is
    [B, max(token_lengths), width] with zeros after each clip's real length, so it can
    be added straight onto the audio tokens.

    Two ways to line them up (the paper mentions both):
    - "freq_as_tokens" is what the original code actually does: the 64 mel bins get
      stretched over the token axis and time gets stretched over the 768 features.
      It looks a bit odd, but we keep it as the default to stay close to the paper.
    - "time_as_tokens" is the more intuitive version: time lines up with the tokens and
      the mel bins are stretched over the features.

    We go clip by clip because every clip has a different number of frames and tokens.
    """
    if layout not in ("freq_as_tokens", "time_as_tokens"):
        raise ValueError(f"Unknown spec layout {layout!r}.")
    batch = specs.shape[0]
    max_tokens = max(int(t) for t in token_lengths)
    out = specs.new_zeros(batch, max_tokens, width)
    for i in range(batch):
        # Cut off this clip's padding first, so it doesn't get stretched into the result.
        spec = specs[i, :, :int(spec_lengths[i])]  # [n_mels, frames]
        if layout == "time_as_tokens":
            spec = spec.transpose(0, 1)  # [frames, n_mels]
        tokens = int(token_lengths[i])
        if tokens == 0 or spec.numel() == 0:
            continue
        # Treat the spectrogram like a 1-channel image and resize it with bilinear interpolation.
        out[i, :tokens] = F.interpolate(
            spec[None, None], size=(tokens, width), mode="bilinear", align_corners=False
        )[0, 0]
    return out
