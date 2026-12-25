"""The writer's alteration decode and chord handling; the optional refinement pass."""
import xml.etree.ElementTree as ET

import torch

from copisteria import front, read, write
from copisteria.model import EvidenceNet
from copisteria.read import Reading

from .test_front_write import det, staff_row


def _bar(L):
    return {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "measure"}, "key": {"v": 0}, "time": {"v": "4/4"},
            "clef": {"v": "G2"}}


def _note(pos, alter="key", p=0.6, chord=0.0, typ="note_quarter"):
    return {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": typ}, "dots": {"v": 0}, "pos": {"v": pos},
            "voice": {"v": 1}, "tup": {"v": "none"}, "alter": {"v": alter, "p": p}, "grace": {"v": "none"},
            "chord": chord, "tie": 0.0}


def _notes(xml):
    """The written notes and rests the page shows (a rest written as not printed only completes a bar)."""
    root = ET.fromstring(xml.split("\n", 2)[2])
    return root, [n for n in root.findall(".//note") if n.get("print-object") != "no"]


def test_accidental_carries_along_its_line_unless_the_model_is_sure():
    # F5 (top line, y 100) three times; a sharp before the first; the model reads the later two as the key's
    dets = staff_row(100, [0, 300]) + [det("note_quarter", (x, 95, x + 10, 105), staff_position=4) for x in (50, 120, 190)]
    dets.append(det("accid_sharp", (35, 85, 45, 115)))
    L = front.build(dets, 400, 300)
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = _bar(L)
        elif s.fam == "accid":
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "accid_sharp"}}
        else:
            tok[s.i] = _note(4, p=0.99 if s.cx > 150 else 0.6)     # the last one: the model is sure it is natural
    _, notes = _notes(write.write(Reading(layout=L, tok=tok)))
    assert [n.findtext("pitch/step") + str(n.findtext("pitch/octave")) for n in notes] == ["F5"] * 3
    assert [n.findtext("pitch/alter") for n in notes] == ["1", "1", None]
    assert notes[0].findtext("accidental") == "sharp" and notes[1].find("accidental") is None


def _line_of_fs(key, alters, glyph_at, glyph="accid_natural"):
    """F5s from left to right, all read surely, one with an accidental: their sounding alterations"""
    xs = [50 + 70 * k for k in range(len(alters))]
    dets = staff_row(100, [0, 400]) + [det("note_quarter", (x, 95, x + 10, 105), staff_position=4) for x in xs]
    dets.append(det(glyph, (xs[glyph_at] - 15, 85, xs[glyph_at] - 5, 115)))
    L = front.build(dets, 500, 300)
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = {**_bar(L), "key": {"v": key}}
        elif s.fam == "accid":
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": glyph}}
        else:
            tok[s.i] = _note(4, alter=alters[round((s.box[0] - 50) / 70)], p=0.995)
    _, notes = _notes(write.write(Reading(layout=L, tok=tok)))
    return [int(n.findtext("pitch/alter") or 0) for n in notes]


def test_a_printed_accidental_says_the_notes_before_it_were_different():
    # in G major: were the first two natural already, the natural before the third would say nothing
    assert _line_of_fs(1, [0, 0, 0], glyph_at=2) == [1, 1, 0]
    assert _line_of_fs(0, [1, 1, 1], glyph_at=1, glyph="accid_sharp") == [0, 1, 1]


def test_an_accidental_the_key_has_anyway_says_nothing_about_the_notes_before_it():
    # a sharp in G major takes back an alteration, or only reminds: the first F keeps what was read
    assert _line_of_fs(1, [0, "key"], glyph_at=1, glyph="accid_sharp") == [0, 1]


def test_a_note_says_where_it_is_and_how_likely_it_is_tied():
    L = front.build(staff_row(100, [0, 300]) + [det("note_quarter", (50, 95, 60, 105), staff_position=4)], 400, 300)
    tok = {s.i: _bar(L) if s.fam == "measure" else {**_note(4), "tie": 0.02, "onset": 0.0, "onset_p": 0.9} for s in L.syms}
    assert "<!-- imgpos: 55, 100 onset: 0.000 sure: 0.900 tie: 0.020 -->" in write.write(Reading(layout=L, tok=tok))


def _one_f(glyph, sure, alter="key"):
    dets = staff_row(100, [0, 300]) + [det("note_quarter", (50, 95, 60, 105), staff_position=4), det(glyph, (35, 95, 45, 105))]
    L = front.build(dets, 400, 300)
    tok = {s.i: _bar(L) if s.fam == "measure" else {"real": {"p": 1.0, "det": sure, "ev": 0}, "cls": {"v": glyph}} if s.fam == "accid"
           else _note(4, alter=alter, p=0.995) for s in L.syms}
    return write.write(Reading(layout=L, tok=tok))


def test_a_fingering_taken_for_a_double_sharp_changes_nothing():
    # digits beside a head look like one to the detector, but not surely
    assert _notes(_one_f("accid_dsharp", 0.7))[1][0].findtext("pitch/alter") is None
    assert not int(_notes(_one_f("accid_dsharp", 0.7, alter=2))[1][0].findtext("pitch/alter") or 0)     # the model believed it too
    assert _notes(_one_f("accid_dsharp", 0.95, alter=2))[1][0].findtext("pitch/alter") == "2"
    assert _notes(_one_f("accid_sharp", 0.7, alter=1))[1][0].findtext("pitch/alter") == "1"


def test_there_is_no_double_sharp_without_a_sign():
    assert _line_of_fs(0, [2, 0, 1], glyph_at=2, glyph="accid_sharp") == [0, 0, 1]


def test_a_flat_pairs_with_the_head_at_its_bowl():
    # a flat's box centre sits about half a staff space above its head: the head (B4, y 120) gets it, not the C5
    # above it a little further right
    dets = staff_row(100, [0, 300]) + [det("note_quarter", (50, 115, 60, 125), staff_position=0),
                                      det("note_quarter", (62, 110, 72, 120), staff_position=1),
                                      det("accid_flat", (40, 100, 47, 126))]
    L = front.build(dets, 400, 300)
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = _bar(L)
        elif s.fam == "accid":
            tok[s.i] = {"real": {"p": 1.0, "det": 1.0, "ev": 0}, "cls": {"v": "accid_flat"}}
        else:
            tok[s.i] = _note(0 if s.cx < 61 else 1)
    _, notes = _notes(write.write(Reading(layout=L, tok=tok)))
    by_step = {n.findtext("pitch/step"): n.findtext("pitch/alter") for n in notes}
    assert by_step == {"B": "-1", "C": None}


def test_words_on_a_chord_member_do_not_break_the_chord():
    dets = staff_row(100, [0, 300]) + [det("note_quarter", (50, 115, 60, 125), staff_position=0),
                                      det("note_quarter", (52, 105, 62, 115), staff_position=2),
                                      det("note_quarter", (150, 115, 160, 125), staff_position=0)]
    L = front.build(dets, 400, 300)
    tok = {}
    for s in L.syms:
        if s.fam == "measure":
            tok[s.i] = _bar(L)
        else:
            tok[s.i] = _note(0 if s.cy > 116 else 2, chord=1.0 if s.cx == 57 else 0.0)
    texts = [{"text": "dolce", "role": "dir", "xyxy": [57, 60, 80, 70]}]  # nearest the member in x
    root, notes = _notes(write.write(Reading(layout=L, tok=tok), texts=texts))
    meas = root.find(".//measure")
    kids = [c.tag for c in meas if c.tag in ("note", "direction")]
    assert kids[:3] == ["direction", "note", "note"]                     # the words before the chord's root
    assert notes[1].find("chord") is not None and notes[2].find("chord") is None


def test_a_refinement_pass_fresh_from_its_base_reads_as_the_base():
    # the optional refinement pass (zero-initialised second pass) changes nothing until it is trained
    torch.manual_seed(0)
    base = EvidenceNet().eval()
    dets = staff_row(100, [0, 150, 300]) + [det("note_quarter", (x, 115, x + 10, 125), staff_position=0)
                                           for x in (30, 80, 180, 230)]
    fresh = EvidenceNet(refine=2, fb=39).eval()
    fresh.load_state_dict(base.state_dict(), strict=False)
    fresh.init_refine_from_base()
    fresh.onset_trained = base.onset_trained = True
    a = read.read(dets, 400, 300, base, attention=False)
    b = read.read(dets, 400, 300, fresh, attention=False)
    notes = [i for i in a.tok if a.layout.syms[i].fam == "note"]
    assert len(notes) == 4
    assert all(abs(a.tok[i]["real"]["p"] - b.tok[i]["real"]["p"]) < 1e-5 for i in a.tok)
    assert all(a.tok[i]["onset"] == b.tok[i]["onset"] for i in notes)


def test_part_names_are_decoded_from_where_texts_sit_and_what_they_say(monkeypatch):
    from copisteria import links
    monkeypatch.setattr(links, "load", lambda: None)
    # two unbraced staves whose bar lines line up: one system, two parts (staff space 10, staves start at x 100)
    dets = staff_row(100, [100, 200, 300]) + staff_row(180, [100, 201, 300])
    dets += [det("note_quarter", (x, 115, x + 10, 125), staff_position=0) for x in (130, 230)]
    dets += [det("note_quarter", (x, 195, x + 10, 205), staff_position=0) for x in (130, 230)]
    L = front.build(dets, 400, 400)
    tok = {}
    for s in L.syms:
        tok[s.i] = _bar(L) if s.fam == "measure" else _note(0)
    texts = [{"text": "SSS", "role": "label", "xyxy": [5, 20, 40, 30]},            # noise high on the page
             {"text": "4", "role": "label", "xyxy": [100, 85, 106, 95]},           # a bar number over the staff
             {"text": "Violin", "role": "label", "xyxy": [40, 114, 78, 126]},      # beside the first staff
             {"text": "do", "role": "labelAbbr", "xyxy": [132, 222, 146, 232]},    # a lyric under the second staff
             {"text": "Cello", "role": "label", "xyxy": [45, 194, 80, 206]}]       # beside the second
    root, _ = _notes(write.write(Reading(layout=L, tok=tok), texts=texts))
    assert [e.text for e in root.iter("part-name")] == ["Violin", "Cello"]
    # a part with only noise beside it takes no name
    texts2 = [{"text": "SSS", "role": "label", "xyxy": [40, 114, 78, 126]}, texts[4]]
    root, _ = _notes(write.write(Reading(layout=L, tok=tok), texts=texts2))
    assert [e.text for e in root.iter("part-name")] == ["Part 1", "Cello"]


def test_a_short_bar_is_completed_with_an_unprinted_rest():
    # three quarters in a 4/4 bar that is neither a piece's first nor a closing bar: the fourth beat is time the
    # page's notes leave, written as a rest that is not printed
    dets = staff_row(100, [0, 150, 300]) + [det("note_quarter", (x, 115, x + 10, 125), staff_position=0)
                                           for x in (20, 60, 100, 170, 210, 250, 280)]
    L = front.build(dets, 400, 300)
    tok = {s.i: (_bar(L) if s.fam == "measure" else _note(0)) for s in L.syms}
    root = ET.fromstring(write.write(Reading(layout=L, tok=tok)).split("\n", 2)[2])
    ms = root.findall(".//measure")
    hidden = [n for m in ms for n in m.findall("note") if n.get("print-object") == "no"]
    assert len(hidden) == 1 and hidden[0].find("rest") is not None
    assert root.find(".//time").get("print-object") == "no"          # the page prints no meter: written, not shown
