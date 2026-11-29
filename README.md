# Experanto Signal Inspector

An independent scientific software prototype for inspecting
neuroscience sequence recordings using Experanto.

This project is not an official Experanto package.

## Motivation

Multimodal neuroscience recordings can contain different
sampling frequencies, recording boundaries, channel-specific
phase shifts and missing values.

The Signal Inspector helps researchers inspect interpolated
outputs and identify data availability problems before
downstream analysis and machine learning.

## Features

- Reusable Python diagnostic API.
- Interactive signal visualisation.
- Device and electrode selection.
- Time-range zooming.
- Automatic missing-interval detection.
- Channel-level finite-output metrics.
- Distinction between nonfinite and unavailable samples.
- Offline interactive HTML reports.
- CSV and JSON exports.
- Installable Python package.

## Architecture

    Neuroscience recordings
              |
    Experanto interpolation
              |
    Diagnostic engine
              |
    Channel and interval metrics
              |
    HTML / CSV / JSON reports

## Installation

Use Python 3.12 for the tested configuration.

Clone this repository:

    git clone https://github.com/VivinAT04/experanto-signal-inspector.git

    cd experanto-signal-inspector

    python3.12 -m venv .venv

    source .venv/bin/activate

Install the tested Experanto source revision:

    python -m pip install "experanto @ git+https://github.com/sensorium-competition/experanto.git@09fd691607375d165ca38ecaaa634519ebcde265"

Install the inspector and demonstration dependencies:

    python -m pip install -e .
    python -m pip install pytest pyedflib PyYAML

## Python API

    from signal_inspector import inspect_experiment
    from signal_inspector import write_reports

    result = inspect_experiment(
        experiment,
        timestamps,
        devices=["responses"]
    )

    write_reports(
        result,
        "reports",
        title="Recording diagnostics"
    )

The caller supplies an Experanto Experiment and an
increasing sequence of query timestamps.

Sequence interpolators must use keep_nans=True.

The caller remains responsible for closing devices.

## Status definitions

| Status | Meaning |
|--------|---------|
| 0 | No returned sample |
| 1 | Returned nonfinite value |
| 2 | Returned finite value |

Finite interpolated outputs are not necessarily direct
observations.

## Scientific validation

### Synthetic multimodal recordings

- Three recording devices.
- Seven signal channels.
- Different sampling frequencies.
- Different recording boundaries.
- Known channel phase shifts.
- Controlled missing-data conditions.

Linear and phase-shifted interpolation outputs were
validated against known reference signals.

### Real EEG recordings

Dataset: PhysioNet EEG Motor Movement/Imagery Dataset.

Recording: S001R03.

- 64 EEG electrodes.
- 160 Hz original sampling frequency.
- Ten-second recording segment.
- 1,599 interpolated query timestamps.

The original segment contained finite values across
all 64 channels.

In a deliberately modified copy:

- One completely missing electrode was detected.
- One partially missing electrode was detected.
- All remaining 62 electrodes retained finite outputs.

Maximum observed absolute difference from the reference
linear interpolation calculation was approximately 3.46e-11.

Dataset source:
https://physionet.org/content/eegmmidb/1.0.0/

## Run the demonstration

Synthetic demonstration:

    python demo.py

To include the public EEG recording:

    mkdir -p real-data

    curl -fL https://physionet.org/files/eegmmidb/1.0.0/S001/S001R03.edf -o real-data/S001R03.edf

    python demo.py

Generated reports are stored in the results directory.

Downloaded EEG recordings are not distributed with
this repository.

## Automated tests

    python -m pytest tests -v

Initial local validation: 23 passing package tests.

## Performance benchmark

    python benchmark.py

Measured on an Apple Silicon Mac using synthetic recordings:

| Channels | Query points | Channel samples | Median runtime | Peak traced memory |
|----------|--------------|-----------------|----------------|--------------------|
| 16 | 2,000 | 32,000 | 0.602 ms | 1.412 MiB |
| 64 | 10,000 | 640,000 | 5.498 ms | 20.541 MiB |
| 128 | 10,000 | 1,280,000 | 11.213 ms | 40.072 MiB |
| 256 | 6,000 | 1,536,000 | 16.560 ms | 47.507 MiB |

Timing excludes file loading and HTML generation.
Memory values are traced allocations, not total process RSS.
These results are hardware- and workload-dependent.

## Build the Python package

    python -m pip wheel --no-deps --wheel-dir dist .

## Limitations

- Currently supports sequence modalities.
- Does not independently verify physical clock synchronisation.
- Does not establish physiological signal quality.
- Missing intervals represent affected query timestamps.
- Real-data validation covers one EEG recording segment.
- Automated browser compatibility testing remains outstanding.
- Query size and channel-sample budgets are bounded.
- Maintainer review and upstream integration remain pending.

## Acknowledgements

Built using the Experanto scientific software framework:

https://github.com/sensorium-competition/experanto

The prototype was developed with AI assistance, with local
execution, testing and validation performed by the contributor.

The upstream Experanto MIT licence notice is retained in
THIRD_PARTY_LICENSES.

## Licence

MIT. See LICENSE.
