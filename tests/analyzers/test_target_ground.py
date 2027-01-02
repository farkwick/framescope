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


def test_refine_maps_back_to_original_and_uses_context(local):
    ground, session = local
    ground.refine = True
    session.generate.side_effect = [
        '{"boxes":[[250,250,500,500]]}',
        '{"boxes":[[260,240,760,740]]}',
    ]
    rgb = np.zeros((1200, 2000, 3), dtype=np.uint8)
    query = "树左边穿白衣服的人拿着的杯子"
    boxes, details = ground.locate_with_evidence(rgb, query)
    assert boxes[0] == pytest.approx((0.255, 0.245, 0.505, 0.495))
    assert details[0]["crop_xyxy"] == [0.125, 0.125, 0.625, 0.625]
    assert details[0]["status"] == "refined"
    images, prompt, _ = session.generate.call_args.args
    assert query in prompt and len(images) == 2


@pytest.mark.parametrize(
    ("response", "status"),
    [
        ('{"boxes":[]}', "unconfirmed"),
        ('{"boxes":[[10,10,120,120]]}', "unconfirmed"),
        ('{"boxes":[[200,200,800,800],[120,120,500,400]]}', "ambiguous"),
        ("invalid", "failed"),
    ],
)
def test_refine_preserves_original_when_inconclusive(local, response, status):
    ground, session = local
    ground.refine = True
    session.generate.side_effect = ['{"boxes":[[100,0,300,200]]}', response, response]
    boxes, details = ground.locate_with_evidence(np.zeros((200, 200, 3), np.uint8), "狗")
    assert boxes == [(0.1, 0, 0.3, 0.2)]
    assert details[0]["status"] == status
    assert details[0]["crop_xyxy"][1] == 0


def test_many_candidates_are_preserved_without_extra_calls(local):
    ground, session = local
    ground.refine = True
    session.generate.return_value = (
        '{"boxes":[[0,0,12,12],[0,0,20,20],[0,0,30,30],[0,0,40,40],[0,0,50,50]]}'
    )
    boxes, details = ground.locate_with_evidence(np.zeros((200, 200, 3), np.uint8), "狗")
    assert len(boxes) == 5 and all(row["status"] == "skipped" for row in details)
    session.generate.assert_called_once()


def test_two_dogs_do_not_collapse_on_crop_review(local):
    ground, session = local
    ground.refine = True
    session.generate.side_effect = [
        '{"boxes":[[455,542,525,761],[525,519,647,789]]}',
        '{"boxes":[[0,200,300,790],[500,260,990,830]]}',
        '{"boxes":[]}',
    ]
    boxes, details = ground.locate_with_evidence(np.zeros((480, 854, 3), np.uint8), "狗")
    assert boxes == [(0.455, 0.542, 0.525, 0.761), (0.525, 0.519, 0.647, 0.789)]
    assert [record["status"] for record in details] == ["ambiguous", "unconfirmed"]
