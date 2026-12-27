"""A tiny built-in bitmap font for labeling preview images. Pure numpy."""

from __future__ import annotations

import numpy as np

_FONT = {
    "A": "0E11111F111111", "B": "1E11111E11111E", "C": "0E11101010110E", "D": "1E11111111111E",
    "E": "1F10101E10101F", "F": "1F10101E101010", "G": "0E11101713110F", "H": "1111111F111111",
    "I": "0E04040404040E", "J": "0702020202120C", "K": "11121418141211", "L": "1010101010101F",
    "M": "111B1515111111", "N": "11191513111111", "O": "0E11111111110E", "P": "1E11111E101010",
    "Q": "0E11111115120D", "R": "1E11111E141211", "S": "0F10100E01011E", "T": "1F040404040404",
    "U": "1111111111110E", "V": "1111111111 0A04".replace(" ", ""), "W": "1111111515150A", "X": "11110A040A1111",
    "Y": "11110A04040404", "Z": "1F01020408101F",
    "0": "0E11131519110E", "1": "040C040404040E", "2": "0E11010204081F", "3": "1F02040201110E",
    "4": "02060A121F0202", "5": "1F101E0101110E", "6": "0608101E11110E", "7": "1F010204080808",
    "8": "0E11110E11110E", "9": "0E11110F01020C",
    " ": "00000000000000", ".": "0000000000000C", ",": "00000000000408", ":": "00000C00000C00",
    "-": "0000001F000000", "_": "0000000000001F", "/": "01010204081010", "(": "02040808080402",
    ")": "08040202020408", "=": "00001F001F0000", "+": "0004041F040400", "%": "18190204081303",
    "'": "04040000000000", "#": "0A0A1F0A1F0A0A", "<": "02040810080402", ">": "08040201020408",
}


def draw_text(img: np.ndarray, text: str, x: int, y: int, scale: int = 2, color=(0.0, 0.0, 0.0)) -> None:
    """Draw ``text`` into ``img`` (float RGB, top row first) with the built-in bitmap font."""
    col = np.asarray(color, np.float32)
    cx = x
    for chx in text.upper():
        glyph = _FONT.get(chx, _FONT["-"])
        for row in range(7):
            bits = int(glyph[row * 2:row * 2 + 2], 16)
            for bit in range(5):
                if bits & (1 << (4 - bit)):
                    y0, x0 = y + row * scale, cx + bit * scale
                    if 0 <= y0 < img.shape[0] - scale and 0 <= x0 < img.shape[1] - scale:
                        img[y0:y0 + scale, x0:x0 + scale, :3] = col
        cx += 6 * scale
