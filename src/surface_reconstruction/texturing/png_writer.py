from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from array_type import UInt8Array


def _chunk(kind: bytes, data: bytes) -> bytes:
    """Return a PNG chunk: length, type, data, and CRC."""
    checksum = zlib.crc32(kind + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", checksum)


@dataclass(frozen=True)
class PngWriter:
    """
    Lossless PNG encoding of 8-bit RGB images, with the standard library only.

    Every row but the first is stored as its difference to the row above (the Up
    filter), which smooth textures compress well.

    Parameters
    ----------
    compression_level : int, default 6
        zlib compression level, 0 to 9.

    Raises
    ------
    ValueError
        If the level is out of range.
    """

    compression_level: int = 6

    def __post_init__(self) -> None:
        """Validate the level."""
        if not 0 <= self.compression_level <= 9:
            raise ValueError("Invalid compression level: it must be in [0, 9].")

    def encode(self, image: UInt8Array) -> bytes:
        """
        Return the PNG file of an image.

        Parameters
        ----------
        image : UInt8Array
            RGB image, (H, W, 3), at least one pixel.

        Returns
        -------
        bytes
            The file contents.

        Raises
        ------
        ValueError
            If the image is not a nonempty (H, W, 3) array of 8-bit values.
        """
        if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
            raise ValueError("Invalid image: it must be a nonempty (H, W, 3) array.")
        if image.dtype != np.uint8:
            raise ValueError("Invalid image: it must hold unsigned 8-bit values.")
        height, width = len(image), int(np.size(image, 1))
        rows = image.reshape(height, width * 3)
        filtered = rows.copy()
        filtered[1:] = rows[1:] - rows[:-1]
        types = np.full((height, 1), 2, dtype=np.uint8)
        types[0] = 0
        raw = np.concatenate([types, filtered], axis=1).tobytes()
        header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
        return b"".join(
            [
                b"\x89PNG\r\n\x1a\n",
                _chunk(b"IHDR", header),
                _chunk(b"IDAT", zlib.compress(raw, self.compression_level)),
                _chunk(b"IEND", b""),
            ]
        )

    def write(self, path: str | Path, image: UInt8Array) -> None:
        """
        Write an image to a PNG file.

        Parameters
        ----------
        path : str or Path
            Output path.
        image : UInt8Array
            RGB image, (H, W, 3).
        """
        _ = Path(path).write_bytes(self.encode(image))
