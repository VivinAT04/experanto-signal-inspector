import json
import os
import tempfile

from contextlib import contextmanager
from pathlib import Path

import numpy as np
import yaml

from experanto.experiment import Experiment
from experanto.interpolators import Interpolator

from signal_inspector import (
    inspect_experiment,
    write_reports,
)


ROOT = Path(__file__).resolve().parent


def write_sequence(
    root,
    name,
    data,
    rate,
    start=0,
    shifts=None,
):

    folder = root / name

    (folder / "meta").mkdir(
        parents=True,
        exist_ok=True,
    )

    data = np.asarray(data, dtype=float)

    times = start + np.arange(len(data)) / rate

    np.save(folder / "data.npy", data)
    np.save(folder / "timestamps.npy", times)

    if shifts is not None:

        np.save(
            folder / "meta" / "phase_shifts.npy",
            np.asarray(shifts, dtype=float),
        )

    metadata = {
        "modality": "sequence",
        "start_time": float(start),
        "end_time": float(times[-1]),
        "sampling_rate": float(rate),
        "n_signals": data.shape[1],
        "n_timestamps": len(data),
        "dtype": str(data.dtype),
        "phase_shift_per_signal": shifts is not None,
        "is_mem_mapped": False,
    }

    (folder / "meta.yml").write_text(
        yaml.safe_dump(metadata)
    )

    return times


@contextmanager
def open_recordings(root, names):

    devices = {}

    try:

        for name in names:

            devices[name] = Interpolator.create(
                str(root / name),
                interpolation_mode="linear",
                keep_nans=True,
            )

        config = {
            name: {"interpolation": device}
            for name, device in devices.items()
        }

        yield Experiment(
            root_folder=str(root),
            modality_config=config,
        )

    finally:

        for device in devices.values():
            device.close()


def synthetic_demo():

    with tempfile.TemporaryDirectory() as temporary:

        root = Path(temporary)

        neural_times = np.arange(1001) / 100

        neural = np.column_stack([
            2 * neural_times + 1,
            np.sin(neural_times),
            np.full(len(neural_times), np.nan),
        ])

        neural[400:600, 1] = np.nan

        write_sequence(
            root,
            "neural",
            neural,
            rate=100,
        )

        behaviour_times = 2 + np.arange(151) / 25

        shifts = np.array([0., 0.02])

        behaviour = (
            2 * (
                behaviour_times[:, None]
                + shifts[None, :]
            ) + 1
        )

        write_sequence(
            root,
            "behaviour",
            behaviour,
            rate=25,
            start=2,
            shifts=shifts,
        )

        auxiliary_times = 1 + np.arange(401) / 50

        auxiliary = np.column_stack([
            np.cos(auxiliary_times),
            np.sin(auxiliary_times),
        ])

        write_sequence(
            root,
            "auxiliary",
            auxiliary,
            rate=50,
            start=1,
        )

        times = np.arange(1001) / 100

        with open_recordings(
            root,
            ["neural", "behaviour", "auxiliary"],
        ) as experiment:

            result = inspect_experiment(
                experiment,
                times,
            )

        assert result["summary"]["devices"] == 3
        assert result["summary"]["channels"] == 7
        assert result["summary"]["missing_channels"] == 1

        interior = (times >= 3) & (times <= 7)

        expected = 2 * times[interior] + 1

        np.testing.assert_allclose(
            result["devices"]["neural"]["values"][interior, 0],
            expected,
            atol=1e-9,
        )

        for i in range(2):

            np.testing.assert_allclose(
                result["devices"]["behaviour"]["values"][interior, i],
                expected,
                atol=1e-9,
            )

        gap = (times >= 4.1) & (times <= 5.9)

        assert np.all(
            result["devices"]["neural"]["status"][gap, 1] == 1
        )

        assert np.all(
            result["devices"]["behaviour"]["status"][times < 2] == 0
        )

        report = write_reports(
            result,
            ROOT / "results" / "synthetic",
            title="Synthetic multimodal validation",
        )

        print("PASS: Synthetic multimodal validation")
        print(result["summary"])
        print("Report:", report)


def eeg_demo():

    import pyedflib

    source = Path(
        os.environ.get("EEG_EDF", "real-data/S001R03.edf")
    )

    reader = pyedflib.EdfReader(str(source))

    try:

        rates = reader.getSampleFrequencies()

        assert np.allclose(rates, rates[0])

        rate = float(rates[0])

        labels = [
            f"{reader.getLabel(i)} ({reader.getPhysicalDimension(i)})"
            for i in range(reader.signals_in_file)
        ]

        count = int(rate * 10)

        original = np.column_stack([
            reader.readSignal(i, 0, count)
            for i in range(reader.signals_in_file)
        ])

    finally:

        reader.close()

    assert rate == 160
    assert original.shape == (1600, 64)
    assert np.isfinite(original).all()

    damaged = original.copy()

    damaged[:, 0] = np.nan
    damaged[640:960, 1] = np.nan

    for name, data in [
        ("original_eeg", original),
        ("controlled_missing_eeg", damaged),
    ]:

        with tempfile.TemporaryDirectory() as temporary:

            root = Path(temporary)

            write_sequence(
                root,
                "eeg",
                data,
                rate,
            )

            times = (
                np.arange(len(data) - 1) + 0.5
            ) / rate

            with open_recordings(
                root,
                ["eeg"],
            ) as experiment:

                result = inspect_experiment(
                    experiment,
                    times,
                    labels={"eeg": labels},
                )

        expected = (data[:-1] + data[1:]) / 2

        np.testing.assert_allclose(
            result["devices"]["eeg"]["values"],
            expected,
            atol=1e-8,
            rtol=1e-9,
            equal_nan=True,
        )

        channels = result["devices"]["eeg"]["channels"]

        if name == "original_eeg":

            assert all(
                channel["finite"] == len(times)
                for channel in channels
            )

            assert result["summary"]["gap_count"] == 0

        else:

            assert channels[0]["entirely_missing"]
            assert channels[0]["nonfinite"] == 1599
            assert channels[1]["nonfinite"] == 321

            assert all(
                channel["finite"] == len(times)
                for channel in channels[2:]
            )

            assert result["summary"]["gap_count"] == 2

        finite = np.isfinite(expected)

        error = np.abs(
            result["devices"]["eeg"]["values"][finite]
            - expected[finite]
        )

        output = ROOT / "results" / name

        report = write_reports(
            result,
            output,
            title=f"PhysioNet EEG — {name.replace('_', ' ')}",
        )

        provenance = {
            "dataset": "EEG Motor Movement/Imagery Dataset",
            "version": "1.0.0",
            "recording": "S001R03",
            "source": (
                "https://physionet.org/content/eegmmidb/1.0.0/"
            ),
            "sampling_rate": rate,
            "recording_seconds": 10,
            "controlled_missing_values": name != "original_eeg",
            "maximum_absolute_error": float(error.max()),
        }

        (output / "provenance.json").write_text(
            json.dumps(provenance, indent=2)
        )

        print("PASS:", name)
        print(result["summary"])
        print("Maximum interpolation error:", float(error.max()))
        print("Report:", report)


if __name__ == "__main__":

    synthetic_demo()

    if Path(
        os.environ.get("EEG_EDF", "real-data/S001R03.edf")
    ).is_file():
        eeg_demo()
    else:
        print("EEG recording not supplied; EEG demo skipped.")

    print("\nALL DEMONSTRATION VALIDATIONS PASSED")
