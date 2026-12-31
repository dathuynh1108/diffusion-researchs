"""Check that the frozen routing extraction never selects reserved subjects."""

from types import SimpleNamespace

import pytest

from face.studies import routing_data as routing


def test_only_requested_people_and_expected_views(monkeypatch, tmp_path):
    def read_views(path, ids, pixels, people, digest):
        assert path.name == "subjects_8000-9999_72_imgs.zip"
        assert digest == "9510e30f07eb3ec523df95cf83fa5401a3a8fd0c9c0970fbb548d1d2718b9651"
        assert list(people) == list(range(8000, 9600))
        ids.update(map(str, people))
        pixels.update(range(32000))
        return SimpleNamespace(labels=[s for s in people for _ in range(20)])

    monkeypatch.setattr(routing.data, "read_views", read_views)
    panel, ids, pixels = routing._fresh(tmp_path)
    assert len(ids) == 1600
    assert len(panel.labels) == len(pixels) == 32000


def test_fail_closed_on_truncated_inventories_or_out_of_order_views(monkeypatch, tmp_path):
    def wrong_order(path, ids, pixels, people, digest):
        ids.update(map(str, people))
        pixels.update(range(32000))
        return SimpleNamespace(labels=[s for s in reversed(people) for _ in range(20)])

    monkeypatch.setattr(routing.data, "read_views", wrong_order)
    with pytest.raises(ValueError, match="input order"):
        routing._fresh(tmp_path)
    monkeypatch.setattr(routing.data, "read_views", lambda *args: None)
    with pytest.raises(ValueError, match="inventory"):
        routing._fresh(tmp_path)


def test_disjoint_checks_both_ids_and_pixels():
    old = ({"1", "2"}, {b"old"})
    routing._disjoint(old, {"3"}, {b"new"})
    with pytest.raises(ValueError, match="identity"):
        routing._disjoint(old, {"2"}, {b"new"})
    with pytest.raises(ValueError, match="pixels"):
        routing._disjoint(old, {"3"}, {b"old"})


def test_guard_checkpoint_and_output(tmp_path):
    model = tmp_path / "last.pt"
    model.write_bytes(b"wrong endpoint")
    with pytest.raises(FileExistsError):
        routing.prepare(tmp_path, model, tmp_path)
    with pytest.raises(ValueError, match="Incorrect A0"):
        routing.prepare(tmp_path, model, tmp_path / "new")
