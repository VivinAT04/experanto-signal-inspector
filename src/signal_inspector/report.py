"""Standalone HTML and machine-readable diagnostic reports."""

import csv
import json
from importlib.resources import files
from pathlib import Path


def write_reports(result, output, title="Signal diagnostics"):
    """Export HTML, JSON metrics and CSV channel and interval tables."""

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    devices = []
    metrics = []

    for name, device in result["devices"].items():

        channels = []

        for channel in device["channels"]:

            i = channel["index"]

            values = device["values"][:, i]
            codes = device["status"][:, i]

            channels.append({
                **channel,
                "values": [
                    float(value) if code == 2 else None
                    for value, code in zip(values, codes)
                ],
                "status": codes.tolist(),
            })

            metrics.append({
                "device": name,
                "channel": i,
                "label": channel["label"],
                "finite": channel["finite"],
                "nonfinite": channel["nonfinite"],
                "unavailable": channel["unavailable"],
                "coverage": channel["coverage"],
                "gap_count": len(channel["gaps"]),
            })

        devices.append({
            "name": name,
            "channels": channels,
        })

    payload = {
        "title": title,
        "timestamps": result["timestamps"].tolist(),
        "summary": result["summary"],
        "devices": devices,
    }

    template = (
        files("signal_inspector")
        .joinpath("template.html")
        .read_text(encoding="utf-8")
    )

    encoded = json.dumps(
        payload,
        allow_nan=False,
    ).replace("<", "\\u003c")

    (output / "report.html").write_text(
        template.replace("__PAYLOAD__", encoded),
        encoding="utf-8",
    )

    summary = {
        "title": title,
        "summary": result["summary"],
        "devices": {
            name: {
                "sampling_rate": device["sampling_rate"],
                "valid_range": device["valid_range"],
                "channels": device["channels"],
            }
            for name, device in result["devices"].items()
        },
    }

    (output / "quality_metrics.json").write_text(
        json.dumps(
            summary,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    with (output / "channel_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=list(metrics[0]),
        )

        writer.writeheader()
        writer.writerows(metrics)

    with (output / "missing_intervals.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "device",
            "channel",
            "label",
            "type",
            "first_affected_time",
            "last_affected_time",
            "samples",
        ])

        for name, device in result["devices"].items():

            for channel in device["channels"]:

                for gap in channel["gaps"]:

                    writer.writerow([
                        name,
                        channel["index"],
                        channel["label"],
                        gap["type"],
                        gap["start"],
                        gap["end"],
                        gap["samples"],
                    ])

    return output / "report.html"
