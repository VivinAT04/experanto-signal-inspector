import json

import numpy as np
import pytest

from demo import open_recordings, write_sequence

from signal_inspector import (
    detect_intervals,
    inspect_experiment,
    write_reports,
)


@pytest.fixture
def experiment(tmp_path):

    values = np.column_stack([
        np.arange(5, dtype=float),
        np.full(5, np.nan),
    ])

    write_sequence(
        tmp_path,
        "neural",
        values,
        rate=1,
    )

    with open_recordings(
        tmp_path,
        ["neural"],
    ) as exp:

        yield exp


@pytest.mark.parametrize(
    "status,expected",
    [
        ([2, 2, 2], []),
        ([1, 1, 1], [3]),
        ([2, 1, 2], [1]),
        ([0, 1, 1], [1, 2]),
        ([0, 2, 0], [1, 1]),
        ([], []),
    ],
)
def test_gap_detection(status, expected):

    result = detect_intervals(
        np.arange(len(status)),
        status,
    )

    assert [
        interval["samples"]
        for interval in result
    ] == expected


def test_alignment(experiment):

    times = np.array([-1., 0.5, 1.5, 5.])

    result = inspect_experiment(
        experiment,
        times,
    )

    neural = result["devices"]["neural"]

    np.testing.assert_array_equal(
        neural["status"],
        [[0, 0], [2, 1], [2, 1], [0, 0]],
    )

    np.testing.assert_allclose(
        neural["values"][1:3, 0],
        [0.5, 1.5],
    )

    assert result["summary"]["common_returned"] == 50
    assert result["summary"]["missing_channels"] == 1


def test_unknown_device(experiment):

    with pytest.raises(KeyError):

        inspect_experiment(
            experiment,
            [0.5, 1.5],
            devices=["unknown"],
        )


@pytest.mark.parametrize(
    "times",
    [
        [],
        [1],
        [1, 0],
        [1, 1],
        [0, np.nan],
        [0, np.inf],
        [[0, 1], [2, 3]],
    ],
)
def test_invalid_time_grid(experiment, times):

    with pytest.raises(ValueError):

        inspect_experiment(
            experiment,
            times,
        )


def test_memory_budget(experiment):

    with pytest.raises(ValueError):

        inspect_experiment(
            experiment,
            [0.5, 1.5],
            max_cells=1,
        )


def test_invalid_labels(experiment):

    with pytest.raises(ValueError):

        inspect_experiment(
            experiment,
            [0.5, 1.5],
            labels={"neural": ["C3"]},
        )


def test_duplicate_devices(experiment):

    with pytest.raises(ValueError):

        inspect_experiment(
            experiment,
            [0.5, 1.5],
            devices=["neural", "neural"],
        )


def test_no_imputation(experiment):

    experiment.devices["neural"].keep_nans = False

    with pytest.raises(ValueError):

        inspect_experiment(
            experiment,
            [0.5, 1.5],
        )


def test_no_returned_samples(experiment):

    result = inspect_experiment(
        experiment,
        [-3., -2.],
    )

    assert result["summary"]["common_returned"] == 0

    assert np.all(
        result["devices"]["neural"]["status"] == 0
    )


def test_input_not_modified(experiment):

    times = np.array([0.5, 1.5, 2.5])

    original = times.copy()

    inspect_experiment(
        experiment,
        times,
    )

    np.testing.assert_array_equal(times, original)


def test_export(experiment, tmp_path):

    result = inspect_experiment(
        experiment,
        [0.5, 1.5],
        labels={"neural": ["C3", "C4"]},
    )

    path = write_reports(
        result,
        tmp_path / "reports",
    )

    assert path.exists()

    text = path.read_text()

    encoded = text.split(
        "const data = ", 1
    )[1]

    payload, _ = json.JSONDecoder().raw_decode(
        encoded
    )

    assert payload["devices"][0]["channels"][0]["label"] == "C3"

    assert payload["devices"][0]["channels"][1]["values"] == [
        None, None
    ]

    assert (path.parent / "channel_metrics.csv").exists()

    assert (path.parent / "missing_intervals.csv").exists()

    assert (path.parent / "quality_metrics.json").exists()


def test_html_payload_escaping(experiment, tmp_path):

    malicious = "</script><script>alert(1)</script>"

    result = inspect_experiment(
        experiment,
        [0.5, 1.5],
        labels={"neural": [malicious, "C4"]},
    )

    path = write_reports(
        result,
        tmp_path / "escaped",
    )

    assert malicious not in path.read_text()
