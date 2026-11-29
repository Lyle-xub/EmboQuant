"""Export the archived Xubo timers without changing the raw rollout evidence."""

import argparse
import csv
import json
from pathlib import Path


ORIGINAL = "20261129-libero-d1d2-task-success-v1"
FLOOR = "20261129-libero-d1d2-vlm-floor4-v1"
FIELDS = (
    "comparison", "setting", "model", "arm", "task_id", "init_id", "query_index",
    "elapsed_ms", "after_first_success", "capture_ms", "new_graphs", "source_run",
    "source_file", "source_field",
)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def archived_queries(root, run, source, model):
    episode_path = root / run / source
    if model == "pi05":
        for row in read_json(episode_path)["query_results"]:
            yield (row["query_index"], row["wall_ms"], row["after_first_success"],
                   row["capture_ms"], None, source, "query_results[].wall_ms")
    elif model == "groot":
        for row in read_json(episode_path)["queries"]:
            yield (row["query"], row["time_ms"], False, None, None, source,
                   "queries[].time_ms")
    elif model == "cogact":
        query_path = episode_path.with_name("queries.json")
        query_source = query_path.relative_to(root / run).as_posix()
        for row in read_json(query_path):
            yield (row["query"], row["query_ms"], False, None, row["new_graphs"],
                   query_source, "[].query_ms")
    else:
        raise ValueError(f"Unknown model {model}")


def selections(root):
    for row in read_csv(root / ORIGINAL / "report" / "episodes.csv"):
        yield "task-success", row["protocol"], ORIGINAL, row["source"], row
    for row in read_csv(root / FLOOR / "report" / "comparison-episodes.csv"):
        yield "vlm-floor4", "reference", row["original_run"], row["original_source"], row
        yield "vlm-floor4", "floor4", FLOOR, row["w4_floor_source"], row


def export(root, output):
    with output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(FIELDS)
        for comparison, setting, run, source, episode in selections(root):
            model = episode["model"]
            key = (comparison, setting, model, episode["arm"], episode["task_id"],
                   episode["init_id"])
            for query in archived_queries(root, run, source, model):
                index, elapsed, after_success, capture, new_graphs, path, field = query
                writer.writerow((*key, index, elapsed, after_success, capture, new_graphs,
                                 run, path, field))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive_root", type=Path, help="parent of the two Xubo run folders")
    parser.add_argument("output_csv", type=Path, help="new CSV path")
    args = parser.parse_args()
    export(args.archive_root, args.output_csv)


if __name__ == "__main__":
    main()
