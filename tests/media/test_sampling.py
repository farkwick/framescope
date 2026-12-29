from framescope.media.sampling import SampleClock


def test_grid_does_not_drift_at_25fps():
    clock = SampleClock(500000)
    assert [i for i in range(101) if clock.due(-93000 + 40000 * i)] == [
        0,
        13,
        25,
        38,
        50,
        63,
        75,
        88,
        100,
    ]


def test_reset_and_sparse_timestamps():
    clock = SampleClock(100)
    assert clock.due(-80)
    assert clock.due(-30, reset=True)
    assert not clock.due(20)
    assert clock.due(70)
    assert clock.due(1050)
    assert not clock.due(1060)
    assert clock.due(1070)
    every = SampleClock(0)
    assert all(every.due(i) for i in range(5))
