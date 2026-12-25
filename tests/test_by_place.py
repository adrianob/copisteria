"""Onsets settled by where the heads stand on the page, and pedal signs told apart."""
from collections import namedtuple
from fractions import Fraction

from copisteria import front, write
from copisteria.read import Reading

from .test_decode_refine import _bar, _note, _notes
from .test_front_write import _dist, det, staff_row

Beam = namedtuple("Beam", "box cy")
F = Fraction


def _sure(x, onset, typ="quarter", p=0.98, voice=1, **more):
    beat, frac = [(1 - p) / 15] * 16, [(1 - p) / 47] * 48
    beat[int(onset)] = p
    frac[round((onset - int(onset)) * 48)] = p
    return write.Event(x=x, kind="note", typ=typ, voice=voice, seen=(x, 100.0, onset, p),
                       dist={"beat": beat, "frac": frac, "tup": [1.0] + [0.0] * 7}, **more)


def _unsure(x, onset, typ="eighth", voice=1):
    return write.Event(x=x, kind="note", typ=typ, voice=voice, seen=(x, 100.0, onset, 0.8), dist=_dist(onset))


def test_heads_in_one_column_start_together():
    low, high = _sure(100, 2.0), _unsure(102, 1.5, voice=2)
    write._by_place([low, high], [], 10.0, F(4))
    assert high.onset == low.onset == 2.0


def test_what_is_known_of_a_tie_stays_with_its_note():
    evs = [_sure(100, 0.0), _unsure(200, 1.0)]
    for e in evs:
        e.seen = (*e.seen, 0.25)
    write._by_place(evs, [], 10.0, F(4))
    assert [e.seen[4:] for e in evs] == [(0.25,)] * 2


def test_a_note_starts_between_its_neighbours():
    # read on the first beat, though it stands to the right of the second
    evs = [_sure(100, 0.0), _sure(200, 1.0), _unsure(300, 0.0), _sure(400, 3.0)]
    evs[2].dist["beat"][2] = 0.3
    write._by_place(evs, [], 10.0, F(4))
    assert evs[2].onset == 2.0


def _seven(first_read, others=()):
    """Seven eighths under one beam from x 300, in the last quarter of a bar of four"""
    run = [_unsure(300 + 30 * k, first_read if k == 0 else 3.0 + k * 0.125) for k in range(7)]
    run[0].dist = _dist(first_read)
    run[0].dist["beat"][3] = max(run[0].dist["beat"][3], 0.2)
    evs = [_sure(0, 0.0, voice=2), _sure(100, 1.0, voice=2), *others, *run]
    write._by_place(evs, [Beam((300, 40, 480, 50), 60)], 10.0, F(4))
    return run


def test_an_unusual_group_is_spread_evenly():
    assert [e.at for e in _seven(3.0)] == [3 + F(k, 7) for k in range(7)]


def test_a_group_starts_after_the_notes_to_its_left():
    # its first note was read on the third beat, but a note further left starts later than that
    run = _seven(2.0, [_sure(200, 2.5, voice=2)])
    assert [e.at for e in run] == [3 + F(k, 7) for k in range(7)]


def test_plain_eighths_are_not_a_group():
    evs = [_sure(100 + 50 * k, k / 2, "eighth") for k in range(8)]
    write._by_place(evs, [Beam((100, 40, 450, 50), 60)], 10.0, F(4))
    assert [e.at for e in evs] == [None] * 8 and [e.onset for e in evs] == [k / 2 for k in range(8)]


def test_ruling_out_the_rest_does_not_make_a_note_surer():
    evs = [_sure(100, 0.0), _unsure(300, 0.0), _sure(400, 3.0)]
    before = evs[1].dist["beat"][1] * max(evs[1].dist["frac"])
    write._by_place(evs, [], 10.0, F(4))
    assert evs[1].seen[3] <= 0.9 and before < 0.9


def test_a_wide_pedal_mark_presses_and_a_square_one_releases():
    dets = staff_row(100, [0, 300]) + [det("note_quarter", (x, 115, x + 10, 125), staff_position=0) for x in (50, 120, 190)]
    dets += [det("pedal", (45, 160, 70, 175)), det("pedal", (188, 160, 202, 174))]
    L = front.build(dets, 400, 300)
    tok = {s.i: _bar(L) if s.fam == "measure" else _note(0) if s.fam == "note" else
           {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": s.cls}} for s in L.syms}
    root, _ = _notes(write.write(Reading(layout=L, tok=tok)))
    bar = [e.find(".//pedal").get("type") if e.find(".//pedal") is not None else e.tag for e in root.find(".//measure")
           if e.tag == "note" or e.find(".//pedal") is not None]
    assert bar[:5] == ["start", "note", "note", "stop", "note"]
