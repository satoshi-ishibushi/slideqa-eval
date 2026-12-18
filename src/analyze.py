import csv
import io
import json
from collections import defaultdict
from pathlib import Path

from .common import dataset, prediction, read, score_path, settings, workers, write
from .evaluate import normalize


def failure(row):
    if row["correct"]:
        return "correct"
    if not row["prediction"].strip():
        return "empty"
    if row["hit_limit"]:
        return "token_limit_candidate"
    if row["metric"] == "judge":
        return "judge_rejected"
    if normalize(row["prediction"]) == normalize(row["answer"]):
        return "format_only_candidate"
    return "mismatch"


def dependencies(row, lookup):
    ids = row.get("dependent_qa_ids", [])
    if not ids:
        return "none"
    children = [lookup.get((row["slide_id"], row["image"], q)) for q in ids]
    if None in children:
        return "missing"
    return "all_pass" if all(children) else "any_fail"


def summarize(name, records):
    lookup = {(r["slide_id"], r["image"], r["qa_id"]): r["correct"] for r in records}
    groups = defaultdict(list)
    for r in records:
        r["failure"] = failure(r)
        r["dependencies"] = dependencies(r, lookup)
        cat = r["main_category"]
        axes = dict(overall="all", level=r["level"], category=cat["category_id"],
                    subcategory=cat["subcategory_id"], metric=r["metric"],
                    level_category=r["level"] + "/" + cat["category_id"],
                    dependencies=r["dependencies"], outcome=r["failure"],
                    generation_mode=r.get("generation_mode", "unknown"))
        for axis, value in axes.items():
            groups[axis, value].append(r["correct"])
    for (axis, value), scores in sorted(groups.items()):
        yield [name, axis, value, len(scores), sum(scores), len(scores)-sum(scores),
               round(sum(scores)/len(scores), 6)]


def lines(rows):
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def run(cfg, names):
    if workers()[0] != 0:
        return
    rows = dataset(cfg)
    root = Path(cfg["output"])
    table = io.StringIO()
    writer = csv.writer(table)
    writer.writerow(["model", "axis", "group", "n", "correct", "wrong", "accuracy"])
    for name in names:
        records = []
        for row in rows:
            pred = read(prediction(cfg, name, row))
            score = read(score_path(cfg, name, row, pred))
            records.append({**row, **pred, **score, "model": name})
        for group in summarize(name, records):
            writer.writerow(group)
            if group[1] in ("overall", "level"):
                print(*group)
        write(root/name/"details.jsonl", lines(records))
        write(root/name/"failures.jsonl", lines(r for r in records if not r["correct"]))
    write(root/"summary.csv", table.getvalue())
    write(root/"settings.json", json.dumps(dict(cfg, selected=names), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    run(*settings())
