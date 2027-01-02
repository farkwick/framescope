from unittest.mock import Mock, patch

import cv2
import numpy as np
import pytest

from framescope.analyzers.video.targets.ground import Grounder
from framescope.infrastructure.models import ModelUnavailable, Runtime
from framescope.infrastructure.models.runtime import IncompleteVisionOutput


@pytest.fixture
def local() -> tuple[Grounder, Mock]:
    session = Mock()
    with patch.object(Runtime, "vision", return_value=session) as vision:
        ground = Grounder("qwen3-vl:2b", "http://127.0.0.1:12345")
        vision.assert_called_once_with("qwen3-vl:2b", port=12345)
    return ground, session


def test_locate_multiple_and_absent(local: tuple[Grounder, Mock]):
    ground, session = local
    rgb = np.full((1024, 2048, 3), (255, 0, 0), dtype=np.uint8)
    session.generate.return_value = '{"boxes":[[0,20,300,400],[200,300,1000,1000]]}'
    assert ground(rgb, "红色汽车") == [(0, 0.02, 0.3, 0.4), (0.2, 0.3, 1, 1)]
    images, prompt, _ = session.generate.call_args.args
    assert "红色汽车" in prompt
    bgr = cv2.imdecode(np.frombuffer(images[0], np.uint8), cv2.IMREAD_COLOR)
    assert bgr is not None
    assert bgr.shape == (512, 1024, 3)
    assert bgr[0, 0, 2] > 250
    session.generate.return_value = '{"boxes":[]}'
    assert ground(rgb, "大象") == []


@pytest.mark.parametrize(
    "response",
    [
        "invalid",
        "{}",
        '{"boxes":[[1,2,3]]}',
        '{"boxes":[[1,2,3,1001]]}',
        '{"boxes":[[-1,2,3,4]]}',
        '{"boxes":[[1,2,1,4]]}',
        '{"boxes":[[1,5,3,4]]}',
        '{"boxes":[[false,2,3,4]]}',
        '{"boxes":[[0,2.5,3,4]]}',
    ],
)
def test_malformed_proposals_are_not_absence(local: tuple[Grounder, Mock], response: str):
    ground, session = local
    session.generate.return_value = response
    with pytest.raises(ValueError):
        ground(np.zeros((16, 16, 3), dtype=np.uint8), "car")
    assert session.generate.call_count == 2


def test_duplicate_boxes_do_not_create_false_ambiguity(local: tuple[Grounder, Mock]):
    ground, session = local
    session.generate.return_value = (
        '{"boxes":[[10,20,310,420],[10,20,310,420],[11,21,311,421],[40,20,340,420]]}'
    )
    assert ground(np.zeros((48, 64, 3), dtype=np.uint8), "狗") == [
        (0.01, 0.02, 0.31, 0.42),
        (0.04, 0.02, 0.34, 0.42),
    ]
    session.generate.assert_called_once()


@pytest.mark.parametrize("bad", [IncompleteVisionOutput("truncated"), '{"boxes":[[9,2,1,4]]}'])
def test_single_corrective_retry(local: tuple[Grounder, Mock], bad):
    ground, session = local
    session.generate.side_effect = [bad, '{"boxes":[[1,2,3,4]]}']
    assert ground(np.zeros((64, 64, 3), dtype=np.uint8), "cat") == [
        (0.001, 0.002, 0.003, 0.004)
    ]
    first, second = session.generate.call_args_list
    assert first.args[0] == second.args[0]
    assert first.args[1] != second.args[1]


def test_unavailable_service_does_not_retry(local: tuple[Grounder, Mock]):
    ground, session = local
    session.generate.side_effect = ModelUnavailable("offline")
    with pytest.raises(ModelUnavailable, match="offline"):
        ground(np.zeros((64, 64, 3), dtype=np.uint8), "cat")
    session.generate.assert_called_once()


def test_invalid_inputs_do_not_run_inference(local: tuple[Grounder, Mock]):
    ground, session = local
    with pytest.raises(ValueError):
        ground(np.zeros((16, 16, 3), dtype=np.uint8), " ")
    with pytest.raises(ValueError):
        ground(np.zeros((16, 16), dtype=np.uint8), "car")
    session.generate.assert_not_called()
    with pytest.raises(ValueError):
        Grounder("model", "http://example.org:11434")
