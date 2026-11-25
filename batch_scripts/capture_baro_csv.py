#!/usr/bin/env python3
"""Stream baroclinic solver output to a log/CSV and append its RESULT record."""

import csv
import fcntl
import subprocess
import sys
from argparse import ArgumentParser, REMAINDER


RESULT_FIELDS = [
    "scheme", "dt_s", "tmax_s", "nx", "ny", "nlayers", "elapsed_s",
    "ncores_total", "M", "k", "qdelta_imp", "quad_type", "rtol",
    "ksp_its", "snes_its",
]
METADATA_FIELDS = [
    "job_id", "scheme_preset", "dumpfreq", "wallclock_limit", "dirname",
]


def parse_result(line):
    if not line.startswith("RESULT,"):
        raise ValueError("Expected a RESULT line")
    record = {}
    for token in next(csv.reader([line[len("RESULT,"):]])):
        key, separator, value = token.partition("=")
        if not separator or not value or key in record:
            raise ValueError(f"Invalid RESULT field: {token!r}")
        record[key] = value
    if set(record) != set(RESULT_FIELDS):
        raise ValueError(f"Unexpected RESULT fields: {sorted(record)}")
    return record


def append_result(path, record):
    fields = RESULT_FIELDS + METADATA_FIELDS
    with open(path, "a+", newline="") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        header = next(csv.reader(output), None)
        if header is not None and header != fields:
            raise ValueError(f"Incompatible CSV header in {path}")
        output.seek(0, 2)
        writer = csv.DictWriter(output, fieldnames=fields)
        if header is None:
            writer.writeheader()
        writer.writerow(record)
        output.flush()


def capture(source, console, log_path, output_csv):
    results = []
    with open(log_path, "w") as log, open(output_csv, "w", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["line_number", "text"])
        output.flush()
        for number, line in enumerate(source, 1):
            console.write(line)
            console.flush()
            log.write(line)
            log.flush()
            writer.writerow([number, line.rstrip("\n")])
            output.flush()
            if line.startswith("RESULT,"):
                results.append(line.rstrip("\n"))
    if len(results) != 1:
        raise ValueError(
            f"Expected one RESULT line, found {len(results)}; "
            f"full output retained in {output_csv}"
        )
    return parse_result(results[0])


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--log", required=True)
    parser.add_argument("--output-csv", required=True)
    parser.add_argument("--results-csv", required=True)
    parser.add_argument("--job-id", required=True)
    parser.add_argument("--scheme-preset", required=True)
    parser.add_argument("--dumpfreq", required=True, type=int)
    parser.add_argument("--wallclock-limit", required=True)
    parser.add_argument("--dirname", required=True)
    parser.add_argument("command", nargs=REMAINDER, help="Solver command after --")
    args = parser.parse_args()
    command = args.command
    if command and command[0] == "--":
        command = command[1:]
    if not command:
        parser.error("a solver command is required after --")
    metadata = {field: getattr(args, field) for field in METADATA_FIELDS}
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        universal_newlines=True,
    ) as process:
        record = capture(process.stdout, sys.stdout, args.log, args.output_csv)
        status = process.wait()
    if status != 0:
        raise subprocess.CalledProcessError(status, command)
    record.update(metadata)
    append_result(args.results_csv, record)


if __name__ == "__main__":
    main()
