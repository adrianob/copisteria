"""Octave lines found in the picture: a figure 8 with a row of dots or dashes behind it.

The detector puts one symbol into each cell of its grid and reads a line across the page from one of them, so it
misses most of the long ones, or their ends. A row of small marks at one height with an even spacing is easy to find
in the ink instead, and the 8 at its start tells it from the dashes behind "cresc.". (From homr's octave_lines.py.)
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# sizes in staff spaces
MARK = (2.5, 0.5)                  # a dot or dash: width and height at most
GAP, HIDDEN = 2.5, 6.0             # between two of them; where a slur or stem crossing the line hides some
SLOPE = 0.3                        # from one to the next, up or down
MARKS_MIN = 4                      # marks that make a line behind an 8,
MARKS_ALONE = 6                    # and behind something that only looks like the 8 of another line of the page
EVEN = 0.4                         # how far their spacing may be from its median
FIGURE, FIGURE_GAP = (0.8, 3.0), 5.0     # the 8's height, and the room behind it
ALIKE, SLACK = 0.7, 0.5            # how well a figure must match the other one, and how far off it may be
REACH, BELOW = 10.0, 6.0           # from the staff; a line is of the staff under it unless that is so much further away


@dataclass
class Line:
    x0: float
    x1: float
    y: float


@dataclass
class _Mark:
    x0: float
    x1: float
    y: float


def _follow(first: _Mark, marks: list[_Mark], sp: float) -> list[_Mark]:
    row = [first]
    for m in marks:
        last = row[-1]
        gap = m.x0 - last.x1
        if gap <= 0 or abs(m.y - last.y) > SLOPE * sp:
            continue
        if gap > (GAP if len(row) < MARKS_MIN else HIDDEN) * sp:
            break
        if len(row) > 1:
            step = float(np.median([b.x0 - a.x0 for a, b in zip(row, row[1:])]))
            if m.x0 - last.x0 < (1 - EVEN) * step:
                continue
        row.append(m)
    return row


def _is_even(row: list[_Mark]) -> bool:
    steps = np.array([b.x0 - a.x0 for a, b in zip(row, row[1:])])
    return bool(np.mean(np.abs(steps / np.median(steps) - 1) < EVEN) >= 0.75)


def _is_an_8(part: np.ndarray) -> bool:
    _, tree = cv2.findContours(part, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    return tree is not None and sum(1 for h in tree[0] if h[3] >= 0) == 2


def _looks_like(ink: np.ndarray, figure: tuple, x: int, y: int, sp: float) -> bool:
    left, top, w, h = figure
    slack = max(1, round(SLACK * sp))
    if x < slack or y < slack:
        return False
    place = ink[y - slack:y + h + slack, x - slack:x + w + slack]
    if place.shape[0] < h or place.shape[1] < w:
        return False
    return float(cv2.matchTemplate(place, ink[top:top + h, left:left + w], cv2.TM_CCOEFF_NORMED).max()) >= ALIKE


def find(gray: np.ndarray, sp: float) -> list[Line]:
    """The lines behind an 8 on a page (grey, dark ink); ``sp``: its staff space."""
    ink = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, int(4 * sp) | 1, 15)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    marks, figures = [], []
    for n, (x, y, w, h, area) in enumerate(stats):
        if n == 0 or area < 2:
            continue
        if h <= max(2, MARK[1] * sp) and w <= MARK[0] * sp:
            marks.append(_Mark(x, x + w, y + h / 2))
        elif FIGURE[0] * sp <= h <= FIGURE[1] * sp and w <= 1.2 * h and \
                _is_an_8(np.pad((labels[y:y + h, x:x + w] == n).astype(np.uint8), 1)):
            figures.append((x, y, w, h))
    marks.sort(key=lambda m: m.x0)
    lines: list[Line] = []

    def add(x0, x1, y):
        if not any(abs(y - o.y) < sp and x0 < o.x1 and o.x0 < x1 for o in lines):
            lines.append(Line(float(x0), float(x1), float(y)))

    clear = []
    for x, y, w, h in sorted(figures):
        rows = [_follow(m, marks[i + 1:], sp) for i, m in enumerate(marks)
                if 0 < m.x0 - (x + w) < FIGURE_GAP * sp and y - 0.3 * h <= m.y <= y + 1.3 * h]
        rows = [r for r in rows if len(r) >= MARKS_MIN and _is_even(r)]
        if rows:
            best = max(rows, key=len)
            add(x, best[-1].x1, best[0].y)
            clear.append(((x, y, w, h), best[0]))
    if clear:
        for i, m in enumerate(marks):
            for figure, first in clear:
                x, y = round(m.x0 - first.x0) + figure[0], round(m.y - first.y) + figure[1]
                if _looks_like(ink, figure, x, y, sp):
                    row = _follow(m, marks[i + 1:], sp)
                    if len(row) >= MARKS_ALONE and _is_even(row):
                        add(x, row[-1].x1, m.y)
                    break
    return lines


def on_staves(lines: list[Line], staves: list) -> list[tuple[int, Line, bool]]:
    """(staff, line, whether it is under it) of each line that is near a staff."""
    out = []
    for line in lines:
        near = []
        for k, st in enumerate(staves):
            if line.x1 < st.x0 or line.x0 > st.x1:
                continue
            for away, more, under in (((st.y0 - line.y) / st.sp, 0.0, False), ((line.y - st.y1) / st.sp, BELOW, True)):
                if 0 < away < REACH:
                    near.append((away + more, k, under))
        if near:
            _, k, under = min(near)
            out.append((k, line, under))
    return out
