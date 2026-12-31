from types import SimpleNamespace

import cv2
import numpy as np

from copisteria import octave_lines

SP = 20


def page(figure: str, dashes: int, y: int = 100) -> np.ndarray:
    im = np.full((600, 1400), 255, np.uint8)
    cv2.putText(im, figure, (100, y + 15), cv2.FONT_HERSHEY_SIMPLEX, 1.3, 0, 3)
    for k in range(dashes):
        cv2.rectangle(im, (150 + 30 * k, y - 1), (165 + 30 * k, y + 1), 0, -1)
    return im


def test_an_8_with_dashes_behind_it():
    line, = octave_lines.find(page("8", 30), SP)
    assert abs(line.x0 - 100) < 10 and abs(line.x1 - 1035) < 10 and abs(line.y - 100) < 3


def test_dashes_behind_a_word_and_a_lone_8_are_none():
    assert octave_lines.find(page("c", 30), SP) == []
    assert octave_lines.find(page("8", 2), SP) == []


def test_a_line_belongs_to_the_staff_under_it():
    staves = [SimpleNamespace(x0=50, x1=1300, y0=y, y1=y + 4 * SP, sp=SP) for y in (0, 200, 400)]
    line = lambda y: octave_lines.Line(100, 900, y)                                         # noqa: E731
    assert [(k, under) for k, _, under in octave_lines.on_staves([line(150), line(380), line(520)], staves)] == \
        [(1, False), (2, False), (2, True)]
