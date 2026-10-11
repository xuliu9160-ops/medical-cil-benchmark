from __future__ import annotations
from typing import NamedTuple, Any
from pathlib import Path
import torch
PAD_VALUE = 0

class Letterboxed(NamedTuple):
    """A squared radiograph and the width of the border that squared it."""

    array: Any  # (size, size) uint8 ndarray
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int

    @property
    def pad_pixels(self) -> int:
        return (self.pad_left + self.pad_right + self.pad_top + self.pad_bottom) * len(
            self.array
        ) - (self.pad_left + self.pad_right) * (self.pad_top + self.pad_bottom)

def letterbox_uint8(image, size: int = 224, pad_value: int = PAD_VALUE) -> Letterboxed:
    """PIL "L" image -> square uint8 array, aspect preserved, nothing cropped.

    Candidate C of freeze report §28.1: the aspect ratio is an *inherited*
    property of the acquisition, and squashing it away (candidate A) converts it
    into a distortion of the anatomy that is correlated with AP/PA and cannot be
    measured afterwards. Here it survives as a border of a stated width, which
    can be recorded per row and controlled for.

    **Resize first, then pad -- not pad then resize.** Ruled 2026-09-08, after
    the first wording of the ruling said the opposite and the order was put back
    with a measurement. The difference is not cosmetic: padding in source space
    puts the resampling kernel across the anatomy/border boundary, so the
    constant is mixed into the outermost anatomy pixels and, symmetrically,
    anatomy leaks into the nominal border. Measured on 120 seeded images
    (2026-09-08 17:31):
    pad-then-resize leaves non-zero pixels inside the nominal pad region on
    **107 of 120** images, 3.669% of all pad pixels, reaching one pixel deep;
    resize-then-pad leaves the pad region exactly ``pad_value`` on **113 of
    113** padded images. The two differ by up to **171 grey levels** at the
    boundary. Only this order makes the law 11 assertion absolute instead of
    absolute-except-a-one-pixel-band, and only this order keeps the synthetic
    constant from touching the anatomy at all -- which is the same objection
    that rules out reflection padding, one pixel wide instead of many.

    This is now the ruled order, not a flagged deviation: freeze report §28.2,
    DM-011 §5.
    """
    import numpy as np
    from PIL import Image

    scale = size / max(image.size)
    width = max(1, round(image.width * scale))
    height = max(1, round(image.height * scale))
    inner = image.resize((width, height), Image.BILINEAR)
    canvas = Image.new("L", (size, size), pad_value)
    left = (size - width) // 2
    top = (size - height) // 2
    canvas.paste(inner, (left, top))
    array = np.frombuffer(canvas.tobytes(), dtype=np.uint8).reshape(size, size)
    # A copy, because `frombuffer` aliases a buffer PIL owns and will free.
    return Letterboxed(
        array.copy(), left, top, size - width - left, size - height - top
    )

def decode_radiograph_uint8(path: Path, size: int = 224):
    """JPEG on disk -> ``(size, size)`` uint8 ndarray. The only place 2D pixels are made.

    Pulled out of :class:`Radiograph2DLoader` so the cache builder and the
    loader cannot drift: the cache holds exactly what this returns, and the
    un-cached path calls the same function. A cache that is *almost* what the
    loader would have produced is worse than no cache, because nothing in a
    training run would ever say so.

    ``preprocessing/mimic_2d_v1.yaml`` is the written form of what happens here;
    the digest in `mimic_2d_v1` covers both this module and that file.
    """
    from PIL import Image

    with Image.open(path) as handle:
        # "L" and not "1": the release stores 8-bit grayscale, and mode "1"
        # would binarise it.
        return letterbox_uint8(handle.convert("L"), size).array

class Radiograph2DLoader:
    size=224
    mean=.5
    std=.25
    def _normalise(self, array) -> torch.Tensor:
            tensor = torch.as_tensor(array).reshape(1, self.size, self.size)
            return (tensor.to(torch.float32) / 255.0 - self.mean) / self.std
