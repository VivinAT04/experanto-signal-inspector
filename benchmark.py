import csv
import statistics
import tempfile
import time
import tracemalloc

from pathlib import Path

import numpy as np

from demo import (
    open_recordings,
    write_sequence,
)

from signal_inspector import inspect_experiment


ROOT = Path(__file__).resolve().parent

rng = np.random.default_rng(42)

rows = []

for channels, samples in [
    (16, 2001),
    (64, 10001),
    (128, 10001),
    (256, 6001),
]:

    with tempfile.TemporaryDirectory() as temporary:

        root = Path(temporary)

        values = rng.normal(
            size=(samples, channels)
        )

        values[100:300, 0] = np.nan
        values[:, -1] = np.nan

        write_sequence(
            root,
            "neural",
            values,
            rate=160,
        )

        times = (
            np.arange(samples - 1) + 0.5
        ) / 160

        with open_recordings(
            root,
            ["neural"],
        ) as experiment:

            warmup = inspect_experiment(
                experiment,
                times,
            )

            del warmup

            durations = []

            for _ in range(3):

                start = time.perf_counter()

                result = inspect_experiment(
                    experiment,
                    times,
                )

                durations.append(
                    time.perf_counter() - start
                )

                assert result["summary"]["missing_channels"] == 1

                del result

            tracemalloc.start()

            result = inspect_experiment(
                experiment,
                times,
            )

            _, peak = tracemalloc.get_traced_memory()

            tracemalloc.stop()

            del result

        row = {
            "channels": channels,
            "query_points": len(times),
            "channel_samples": channels * len(times),
            "median_seconds": round(
                statistics.median(durations), 6
            ),
            "peak_traced_mib": round(
                peak / (1024 ** 2), 3
            ),
        }

        rows.append(row)

        print(row)

output = ROOT / "results" / "benchmark.csv"

with output.open("w", newline="") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=list(rows[0]),
    )

    writer.writeheader()
    writer.writerows(rows)

print("\nBenchmark saved:", output)
print("Memory metric: traced allocations, not total process RSS.")
print("Timing excludes file loading and HTML generation.")
