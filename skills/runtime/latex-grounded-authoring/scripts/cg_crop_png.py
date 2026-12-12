#!/usr/bin/env python3
"""Crop and enlarge an 8-bit grayscale or RGB PNG using only the standard library."""

from __future__ import annotations

import argparse
import struct
import zlib
from pathlib import Path


def _read_png(path: Path) -> tuple[int, int, int, bytes]:
    raw = path.read_bytes()
    if raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    pos = 8
    width = height = color_type = bit_depth = None
    compressed = bytearray()
    while pos < len(raw):
        length = struct.unpack(">I", raw[pos : pos + 4])[0]
        kind = raw[pos + 4 : pos + 8]
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if kind == b"IHDR":
            width, height, bit_depth, color_type, compression, filtering, interlace = struct.unpack(">IIBBBBB", data)
            if bit_depth != 8 or compression or filtering or interlace or color_type not in (0, 2, 4, 6):
                raise ValueError("only non-interlaced 8-bit grayscale/RGB PNG is supported")
        elif kind == b"IDAT":
            compressed.extend(data)
        elif kind == b"IEND":
            break
    if width is None or height is None or bit_depth is None or color_type is None:
        raise ValueError("PNG header is missing")
    channels = {0: 1, 2: 3, 4: 2, 6: 4}[color_type]
    stride = width * channels
    decoded = zlib.decompress(bytes(compressed))
    rows: list[bytearray] = []
    offset = 0
    previous = bytearray(stride)
    for _ in range(height):
        filter_type = decoded[offset]
        offset += 1
        current = bytearray(decoded[offset : offset + stride])
        offset += stride
        for i in range(stride):
            left = current[i - channels] if i >= channels else 0
            up = previous[i]
            up_left = previous[i - channels] if i >= channels else 0
            if filter_type == 1:
                current[i] = (current[i] + left) & 255
            elif filter_type == 2:
                current[i] = (current[i] + up) & 255
            elif filter_type == 3:
                current[i] = (current[i] + ((left + up) // 2)) & 255
            elif filter_type == 4:
                estimate = left + up - up_left
                distances = (abs(estimate - left), abs(estimate - up), abs(estimate - up_left))
                predictor = (left, up, up_left)[distances.index(min(distances))]
                current[i] = (current[i] + predictor) & 255
            elif filter_type != 0:
                raise ValueError(f"unsupported PNG filter {filter_type}")
        rows.append(current)
        previous = current
    return width, height, channels, b"".join(rows)


def _write_png(path: Path, width: int, height: int, channels: int, pixels: bytes) -> None:
    color_type = {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    scanlines = bytearray()
    stride = width * channels
    for row in range(height):
        scanlines.append(0)
        scanlines.extend(pixels[row * stride : (row + 1) * stride])

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(bytes(scanlines), 9)) + chunk(b"IEND", b""))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--box", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    parser.add_argument("--scale", type=int, default=2)
    args = parser.parse_args()
    if args.scale < 1:
        raise SystemExit("--scale must be positive")
    width, height, channels, pixels = _read_png(args.input)
    left, top, right, bottom = args.box or (0, 0, width, height)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width, right), min(height, bottom)
    if right <= left or bottom <= top:
        raise SystemExit("crop box is empty")
    src_stride = width * channels
    crop_width, crop_height = right - left, bottom - top
    crop = bytearray(crop_width * crop_height * channels)
    for row in range(crop_height):
        start = (top + row) * src_stride + left * channels
        crop[row * crop_width * channels : (row + 1) * crop_width * channels] = pixels[start : start + crop_width * channels]
    enlarged = bytearray(crop_width * args.scale * crop_height * args.scale * channels)
    out_width = crop_width * args.scale
    for row in range(crop_height):
        source_row = crop[row * crop_width * channels : (row + 1) * crop_width * channels]
        for repeat in range(args.scale):
            target = (row * args.scale + repeat) * out_width * channels
            for col in range(crop_width):
                pixel = source_row[col * channels : (col + 1) * channels]
                for copy in range(args.scale):
                    start = target + (col * args.scale + copy) * channels
                    enlarged[start : start + channels] = pixel
    args.output.parent.mkdir(parents=True, exist_ok=True)
    _write_png(args.output, out_width, crop_height * args.scale, channels, bytes(enlarged))
    print(f"wrote {args.output} ({out_width}x{crop_height * args.scale})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
