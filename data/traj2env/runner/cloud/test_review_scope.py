"""Visible files describe the expected interface. Hidden tests define reward."""

import pytest

from atlas.evolution.review import arrange_evidence


def test_disjoint_sections(tmp_path):
    (tmp_path / "environment/checks").mkdir(parents=True)
    (tmp_path / "tests").mkdir()
    public = "def test_public():\n    assert sample(3) == 3\n"
    private = "def test_held_out():\n    assert sample(-1) == 0\n"
    (tmp_path / "environment/checks/test_public.py").write_text(public)
    (tmp_path / "tests/test_outputs.py").write_text(private)
    marker = "\n\n## Hidden Verifier (`tests/`)\n"
    previews = "\n\n## /workspace/ Starter File Previews\n"
    start = "instruction and file manifest" + previews + public[:12]
    end = "### test_outputs.py\n" + private
    visible, hidden = arrange_evidence(tmp_path, start + marker + end).split(marker)
    assert visible.startswith("instruction and file manifest")
    assert visible.count(public) == 1 and public not in hidden
    assert private not in visible and hidden == end
    (tmp_path / "tests/_vendor").mkdir()
    helper = "def runner_support(): return 42\n"
    (tmp_path / "tests/_vendor/pytest.py").write_text(helper)
    updated = arrange_evidence(tmp_path, start + marker + end)
    assert updated.endswith(end) and updated.count(helper) == 1
    assert helper not in updated.split(marker)[0]
    with pytest.raises(ValueError, match="test_outputs.py"):
        arrange_evidence(tmp_path, start + marker + end[:-5])
    with pytest.raises(AssertionError):
        arrange_evidence(tmp_path, start + marker + end + marker)


@pytest.mark.parametrize(
    "first,final",
    [("PASS", "FAIL"), ("FAIL", "FAIL"), ("FAIL", "PASS"), ("PASS", "PASS")],
)
def test_same_crosscheck_for_each_initial_decision(tmp_path, monkeypatch, first, final):
    import json
    from atlas.evolution.review import FINAL_PROTOCOL, PROTOCOL, REVIEWER, Review
    from cloud.calibration import Log

    (tmp_path / "environment").mkdir()
    (tmp_path / "environment/app.py").write_text("raise NotImplementedError\n")
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_outputs.py").write_text("graded()\n")
    monkeypatch.setenv("ATLAS_REVIEW_PATH", str(tmp_path))
    (tmp_path / "port").write_text("1")
    (tmp_path / "local.key").write_text("dummy")

    marker = "\n\n## Hidden Verifier (`tests/`)\n"
    msgs = [
        {"role": "system", "content": "independent review"},
        {"role": "user", "content": "instruction" + marker + "graded()\n"},
    ]
    calls = []

    def request(self, spec, loc, port, headers, protocol, draft_hash=None):
        calls.append(protocol)
        if protocol == PROTOCOL:
            assert draft_hash is None and len(spec["messages"]) == 2
        else:
            assert protocol == FINAL_PROTOCOL and draft_hash == "earlier"
            assert len(spec["messages"]) == 4
            assert json.loads(spec["messages"][2]["content"])["verdict"] == first
        return {
            "draft_sha256": draft_hash,
            "request_sha256": "earlier" if draft_hash is None else "later",
            "verdict": {"verdict": first if draft_hash is None else final},
            "elapsed_sec": 1,
        }

    monkeypatch.setattr(Review, "_request", request)
    log = Log()
    result = Review(tmp_path).complete(
        model=REVIEWER, messages=msgs, stage_label="blind_parity_judge", trajectory=log
    )
    assert calls == [PROTOCOL, FINAL_PROTOCOL]
    assert len(log.items) == 1 and log.items[0]["draft_sha256"] == "earlier"
    assert result["elapsed_sec"] == 2
    assert json.loads(result["content"])["verdict"] == final
