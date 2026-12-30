import json
from unittest.mock import Mock

import pytest
from typer.testing import CliRunner

from framescope.analyzers.video.semantics import Semantics
from framescope.analyzers.video.semantics.description import describe_frame
from framescope.analyzers.video.shots import Shots
from framescope.infrastructure.models.registry import ModelUnavailable
from framescope.infrastructure.models.runtime import IncompleteVisionOutput
from framescope.interfaces.cli import app
from framescope.pipeline import VideoAnalysis

CORE = {"scene": "street", "subjects": ["person"], "action": "standing", "uncertain": []}
PERSON = {
    "position": "left",
    "appearance": "hat",
    "clothing": "coat",
    "pose": "standing",
    "expression": "unknown",
    "gaze": "right",
}
ELEMENTS = {
    "people": [PERSON],
    "objects": [
        {"name": "cup", "position": "right", "appearance": "white", "material": "glass"}
    ],
    "setting": ["daylight"],
    "interactions": ["person holds cup"],
    "effects": [],
    "visible_text": [{"position": "top", "text": "Exit 2"}],
}


def test_anchor_details_and_window(make_video):
    model = Mock(model="local", max_images=3)
    model.generate.side_effect = [
        json.dumps({**CORE, **ELEMENTS, "people": [PERSON, PERSON]}),
        json.dumps({"lines": ["Exit 2"]}),
        json.dumps(CORE),
    ]
    events = list(VideoAnalysis(Shots, enrich=Semantics(model)).analyze(make_video([0] * 4)))
    frame, window = [e for e in events if e.topic.startswith("video.semantics.")]
    assert frame.data["description"] == window.data["description"] == CORE
    assert frame.data["elements"] == ELEMENTS
    assert frame.data["elements_status"] == "completed"
    assert "elements" not in window.data
    assert frame.data["text_check"] == "matched"
    assert model.generate.call_count == 3
    assert "visible_text" in model.generate.call_args_list[0].args[2]["required"]
    assert "Exit 2" not in model.generate.call_args_list[1].args[1]
    assert "visible_text" not in model.generate.call_args_list[2].args[2]["properties"]
    assert "jpeg" not in frame.model_dump_json()


@pytest.mark.parametrize(
    "bad",
    [
        {"people": [{"position": "x"}]},
        {"effects": [""]},
        {"objects": [1]},
        {"setting": ["x"] * 5},
        {"unexpected": True},
    ],
)
def test_invalid_elements_keep_core(bad):
    model = Mock()
    model.generate.return_value = json.dumps({**CORE, **ELEMENTS, **bad})
    result, status = describe_frame(model, b"x")
    assert status == "unavailable" and result.model_dump() == CORE
    model.generate.assert_called_once()


@pytest.mark.parametrize(
    ("failure", "status"), [(IncompleteVisionOutput("cut off"), "incomplete"), ("{", "invalid")]
)
def test_single_retry(failure, status):
    model = Mock()
    model.generate.side_effect = [failure, json.dumps(CORE)]
    result, state = describe_frame(model, b"x")
    assert result.model_dump() == CORE and state == status
    assert model.generate.call_count == 2


def test_service_outage_is_not_retried():
    model = Mock()
    model.generate.side_effect = ModelUnavailable("offline")
    with pytest.raises(ModelUnavailable, match="offline"):
        describe_frame(model, b"x")
    model.generate.assert_called_once()


def test_basic_cli(make_video, monkeypatch):
    model = Mock(model="local", max_images=3)
    model.generate.return_value = json.dumps(CORE)
    monkeypatch.setattr("framescope.interfaces.cli.Runtime.vision", lambda *a, **kw: model)
    args = ["analyze", str(make_video([0, 0, 0])), "--basic-semantics"]
    assert CliRunner().invoke(app, args).exit_code == 1
    output = CliRunner().invoke(app, args + ["--semantics"])
    assert output.exit_code == 0
    assert "elements_status" not in output.output
    assert all("people" not in c.args[2]["properties"] for c in model.generate.call_args_list)


@pytest.mark.parametrize(
    ("reply", "status"),
    [
        ('{"lines":[]}', "disagreed"),
        ('{"lines":["Exit 2"]}', "partial"),
        ('{"lines":["Exit 20"]}', "disagreed"),
        (ModelUnavailable("cut off"), "failed"),
        ("{}", "failed"),
    ],
)
def test_text_check(reply, status):
    from framescope.analyzers.video.semantics.description import FrameDescription, check_text

    frame = FrameDescription.model_validate(
        {
            **CORE,
            **ELEMENTS,
            "visible_text": [
                *ELEMENTS["visible_text"],
                {"position": "left", "text": "green light"},
            ],
        }
    )
    model = Mock()
    model.generate.side_effect = [reply]
    assert check_text(model, b"x", frame) == status
    assert [v.text for v in frame.visible_text] == (["Exit 2"] if status == "partial" else [])
    assert frame.objects[0].name == "cup"


def test_no_text_no_second_request():
    from framescope.analyzers.video.semantics.description import FrameDescription, check_text

    frame = FrameDescription.model_validate({**CORE, **ELEMENTS, "visible_text": []})
    model = Mock()
    assert check_text(model, b"x", frame) == "no_candidates"
    model.generate.assert_not_called()
