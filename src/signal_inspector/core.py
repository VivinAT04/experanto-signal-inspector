"""Sequence-data diagnostics using the Experanto interpolation API."""

import numpy as np

from experanto.interpolators import SequenceInterpolator


STATUS_NAMES = {
    0: "Unavailable",
    1: "Nonfinite",
    2: "Finite",
}


def detect_intervals(times, status):
    """Identify contiguous runs of unavailable or nonfinite output."""

    times = np.asarray(times, dtype=float)
    status = np.asarray(status)

    if times.ndim != 1 or status.shape != times.shape:
        raise ValueError("Timestamp and status shapes must match")

    if not np.isfinite(times).all():
        raise ValueError("Timestamps must be finite")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be strictly increasing")

    if not np.isin(status, [0, 1, 2]).all():
        raise ValueError("Unknown status code")

    if not len(times):
        return []

    boundaries = np.r_[
        0,
        np.flatnonzero(status[1:] != status[:-1]) + 1,
        len(times),
    ]

    intervals = []

    for start, end in zip(
        boundaries[:-1], boundaries[1:]
    ):

        code = int(status[start])

        if code != 2:
            intervals.append({
                "type": STATUS_NAMES[code],
                "start": float(times[start]),
                "end": float(times[end - 1]),
                "samples": int(end - start),
            })

    return intervals


def inspect_experiment(
    experiment,
    timestamps,
    devices=None,
    labels=None,
    max_cells=2_000_000,
):
    """Inspect sequence devices on a common query grid.

    Status codes
    ------------
    0 : No returned sample.
    1 : Returned sample containing a nonfinite value.
    2 : Returned finite value.

    Notes
    -----
    This function does not impute missing values or modify the experiment.
    Sequence interpolators must have keep_nans=True.

    The caller remains responsible for closing the Experiment devices.
    """

    times = np.array(
        timestamps,
        dtype=float,
        copy=True,
    )

    if times.ndim != 1 or len(times) < 2:
        raise ValueError(
            "At least two one-dimensional timestamps are required"
        )

    if not np.isfinite(times).all():
        raise ValueError("Timestamps must be finite")

    if np.any(np.diff(times) <= 0):
        raise ValueError("Timestamps must be strictly increasing")

    if len(times) > 20_000:
        raise ValueError("Query grid exceeds prototype limit")

    if max_cells <= 0:
        raise ValueError("max_cells must be positive")

    if devices is None:

        names = [
            name
            for name, device in experiment.devices.items()
            if isinstance(device, SequenceInterpolator)
        ]

    else:

        names = (
            [devices]
            if isinstance(devices, str)
            else list(devices)
        )

    if not names:
        raise ValueError("No sequence devices selected")

    if len(set(names)) != len(names):
        raise ValueError("Duplicate device names")

    labels = labels or {}

    total_channels = 0

    for name in names:

        if name not in experiment.devices:
            raise KeyError(f"Unknown device: {name}")

        device = experiment.devices[name]

        if not isinstance(device, SequenceInterpolator):
            raise TypeError(
                f"{name} is not a supported sequence modality"
            )

        if not device.keep_nans:
            raise ValueError(
                f"{name} must use keep_nans=True"
            )

        if device.n_signals <= 0:
            raise ValueError(f"{name} has no channels")

        total_channels += device.n_signals

    if len(times) * total_channels > max_cells:
        raise ValueError(
            "Query exceeds configured channel-sample budget"
        )

    common_returned = np.ones(
        len(times),
        dtype=bool,
    )

    common_finite = np.ones(
        len(times),
        dtype=bool,
    )

    results = {}

    missing_channels = 0
    total_gaps = 0

    for name in names:

        values, indices = experiment.interpolate(
            times.copy(),
            device=name,
            return_valid=True,
        )

        values = np.asarray(values)
        indices = np.asarray(indices)

        device = experiment.devices[name]

        expected_shape = (
            len(indices),
            device.n_signals,
        )

        if indices.ndim != 1:
            raise ValueError("Invalid returned index dimensions")

        if not np.issubdtype(
            indices.dtype, np.integer
        ):
            raise TypeError("Returned indices must be integers")

        if values.shape != expected_shape:
            raise ValueError("Unexpected interpolation output shape")

        if (
            np.any(indices < 0)
            or np.any(indices >= len(times))
            or np.any(np.diff(indices) <= 0)
        ):
            raise ValueError("Invalid interpolation indices")

        aligned = np.full(
            (len(times), device.n_signals),
            np.nan,
            dtype=float,
        )

        aligned[indices] = values

        returned = np.zeros(
            len(times),
            dtype=bool,
        )

        returned[indices] = True

        status = np.zeros(
            aligned.shape,
            dtype=np.uint8,
        )

        status[indices] = np.where(
            np.isfinite(values),
            2,
            1,
        )

        common_returned &= returned
        common_finite &= (status == 2).all(axis=1)

        names_for_channels = labels.get(
            name,
            [
                f"Channel {i}"
                for i in range(device.n_signals)
            ],
        )

        if len(names_for_channels) != device.n_signals:
            raise ValueError("Incorrect channel label count")

        channels = []

        for i in range(device.n_signals):

            codes = status[:, i]

            finite = int(np.count_nonzero(codes == 2))
            nonfinite = int(np.count_nonzero(codes == 1))
            unavailable = int(np.count_nonzero(codes == 0))

            gaps = detect_intervals(times, codes)

            entirely_missing = finite == 0

            missing_channels += int(entirely_missing)
            total_gaps += len(gaps)

            channels.append({
                "index": i,
                "label": str(names_for_channels[i]),
                "finite": finite,
                "nonfinite": nonfinite,
                "unavailable": unavailable,
                "coverage": round(
                    100 * finite / len(times),
                    3,
                ),
                "entirely_missing": entirely_missing,
                "gaps": gaps,
            })

        results[name] = {
            "values": aligned,
            "status": status,
            "returned": returned,
            "channels": channels,
            "sampling_rate": float(device.sampling_rate),
            "valid_range": tuple(
                float(x)
                for x in experiment.get_valid_range(name)
            ),
        }

    return {
        "timestamps": times,
        "devices": results,
        "summary": {
            "devices": len(results),
            "channels": total_channels,
            "timestamps": len(times),
            "common_returned": round(
                100 * common_returned.mean(), 3
            ),
            "all_channels_finite": round(
                100 * common_finite.mean(), 3
            ),
            "missing_channels": missing_channels,
            "gap_count": total_gaps,
        },
    }
