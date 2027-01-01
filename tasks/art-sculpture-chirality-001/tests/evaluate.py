"""Exact grading for the sculpture chirality task. Invalid submissions score zero."""
import json
import sys
from pathlib import Path


def unique_object(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def reject_number(_):
    raise ValueError("expected a label")


def grade(path, truth):
    try:
        if not path.is_file():
            raise ValueError("missing answer")
        data = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=unique_object,
            parse_constant=reject_number,
            parse_float=reject_number,
        )
        if type(data) is dict and data.keys() == {"coral_chiral_01"}:
            data = data["coral_chiral_01"]
        if type(data) is not dict or data.keys() != truth.keys():
            raise ValueError("wrong pair keys")
        if any(type(v) is not str or v.lower() not in ("same", "mirrored")
               for v in data.values()):
            raise ValueError("invalid label")
        pairs = {key: value.lower() for key, value in data.items()}
    except (OSError, ValueError, RecursionError, OverflowError):
        return {"reward": 0, "valid": False}

    correct = sum(pairs[key] == expected for key, expected in truth.items())
    return {"reward": int(correct == len(truth)), "valid": True,
            "pairs_correct": correct, "pairs_total": len(truth)}


if __name__ == "__main__":
    prediction, reward_file, report_file = map(Path, sys.argv[1:])
    truth = json.loads(Path(__file__).with_name("gt.json").read_text())
    report = grade(prediction, truth)
    report_file.write_text(json.dumps(report) + "\n")
    reward_file.write_text(str(report["reward"]) + "\n")
