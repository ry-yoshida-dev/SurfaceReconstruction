from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

import numpy as np
from array_type import Float64Array, Int64Array, NumericArray, UInt8Array

from .png_writer import PngWriter


@dataclass(frozen=True, eq=False)
class TexturedMesh:
    """
    A triangle mesh with texture coordinates on pages of a texture atlas.

    Parameters
    ----------
    vertices : Float64Array
        Vertex positions, (V, 3).
    faces : Int64Array
        Vertex indices of every triangle, (F, 3).
    texture_coordinates : Float64Array
        Texture coordinates (u, v) of every face corner in [0, 1], (F, 3, 2), with
        v pointing up from the bottom of the page as OBJ expects.
    face_pages : Int64Array
        Page of every face, (F,).
    pages : tuple[UInt8Array, ...]
        RGB texture images, (H, W, 3) each.
    """

    vertices: Float64Array
    faces: Int64Array
    texture_coordinates: Float64Array
    face_pages: Int64Array
    pages: tuple[UInt8Array, ...]

    @property
    def face_count(self) -> int:
        """Return the number of faces F."""
        return len(self.faces)

    def write_obj(self, path: str | Path, png_writer: PngWriter | None = None) -> None:
        """
        Write the mesh as OBJ with its material file and PNG pages beside it.

        Parameters
        ----------
        path : str or Path
            Path of the OBJ file; the MTL file and pages take its stem.
        png_writer : PngWriter or None, default None
            Encoder of the pages; None uses the default settings.
        """
        target = Path(path)
        writer = PngWriter() if png_writer is None else png_writer
        stem = target.stem
        material_lines: list[str] = []
        for index, image in enumerate(self.pages):
            name = f"{stem}_{index}.png"
            writer.write(target.with_name(name), image)
            material_lines += [
                f"newmtl page_{index}",
                "Ka 1 1 1",
                "Kd 1 1 1",
                "Ks 0 0 0",
                "illum 1",
                f"map_Kd {name}",
                "",
            ]
        _ = target.with_suffix(".mtl").write_text("\n".join(material_lines))
        corners = np.arange(3 * self.face_count, dtype=np.int64).reshape(-1, 3) + 1
        indices = np.stack([self.faces + 1, corners], axis=2).reshape(-1, 6)
        order = np.argsort(self.face_pages, kind="stable")
        sorted_pages = self.face_pages[order]
        is_start = np.ones(len(order), dtype=np.bool_)
        is_start[1:] = np.not_equal(sorted_pages[1:], sorted_pages[:-1])
        starts = np.flatnonzero(is_start)
        stops = np.concatenate([starts[1:], np.array([len(order)], dtype=np.int64)])
        with target.open("w") as file:
            _ = file.write(f"mtllib {stem}.mtl\n")
            self._write_rows(file, "v %.17g %.17g %.17g\n", self.vertices)
            self._write_rows(
                file, "vt %.9g %.9g\n", self.texture_coordinates.reshape(-1, 2)
            )
            for position in range(len(starts)):
                start, stop = starts.item(position), stops.item(position)
                _ = file.write(f"usemtl page_{sorted_pages.item(start)}\n")
                self._write_rows(
                    file, "f %d/%d %d/%d %d/%d\n", indices[order[start:stop]]
                )

    @staticmethod
    def _write_rows(file: TextIO, row_format: str, rows: NumericArray) -> None:
        """Write the rows of an array with one format string per row."""
        block = 1 << 16
        for start in range(0, len(rows), block):
            chunk = rows[start : start + block]
            values: list[float] = chunk.reshape(-1).tolist()
            _ = file.write((row_format * len(chunk)) % tuple(values))
