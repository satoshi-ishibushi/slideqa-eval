import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf8") as f:
        f.write(data)
    os.replace(f.name, path)


def settings():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/eval.yaml")
    p.add_argument("--model", action="append")
    a = p.parse_args()
    cfg = yaml.safe_load(Path(a.config).read_text(encoding="utf8"))
    names = a.model or cfg["selected"]
    if not names or len(names) != len(set(names)):
        p.error("Select distinct models")
    for name in names:
        if name not in cfg["models"] or Path(name).name != name or name in (".", "..", ""):
            p.error(f"Invalid model: {name}")
    return cfg, names


def workers():
    rank = int(os.getenv("SLURM_PROCID", os.getenv("RANK", 0)))
    size = int(os.getenv("SLURM_NTASKS", os.getenv("WORLD_SIZE", 1)))
    if not 0 <= rank < size:
        raise ValueError((rank, size))
    return rank, size


def resolve_image(ds, file, raw):
    if not ds.get("image_root"):
        return (file.parent / raw).resolve()
    root = Path(ds["image_root"]).resolve()
    path = (root / raw.removeprefix(ds.get("strip_prefix", ""))).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Check image_root and strip_prefix: {raw}")
    return path


def dataset(cfg):
    ds = cfg["dataset"]
    levels = cfg["evaluation"]["levels"]
    rows, seen, hashes = [], set(), {}
    for file in sorted(map(Path, glob.glob(ds["jsonl"], recursive=True))):
        with file.open(encoding="utf-8-sig") as f:
            for n, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    for key in ("slide_id", "qa_id", "level", "question", "answer", "image_path"):
                        if not isinstance(row[key], str) or not row[key].strip():
                            raise ValueError(key)
                    cat = row["main_category"]
                    if not cat["category_id"] or not cat["subcategory_id"]:
                        raise ValueError("invalid category")
                    if levels[row["level"]] not in ("exact", "normalized", "judge"):
                        raise ValueError("unknown metric")
                    deps = row.get("dependent_qa_ids", [])
                    if not isinstance(deps, list) or not all(isinstance(x, str) for x in deps):
                        raise ValueError("invalid dependencies")
                    path = resolve_image(ds, file, row["image_path"])
                    if path not in hashes:
                        with path.open("rb") as img:
                            hashes[path] = hashlib.file_digest(img, "sha256").hexdigest()
                    uid = digest([row["slide_id"], str(path), row["qa_id"]])
                    if uid in seen:
                        raise ValueError(f"duplicate QA {row['qa_id']}")
                    seen.add(uid)
                    rows.append(dict(row, uid=uid, image=str(path), sha256=hashes[path]))
                except Exception as exc:
                    raise ValueError(f"{file}:{n}: {exc}") from exc
    if not rows:
        raise ValueError(f"No QA found: {ds['jsonl']}")
    return rows


def prediction(cfg, name, row):
    key = digest([row["uid"], row["sha256"], row["question"],
                  cfg["models"][name], cfg["inference"]])
    return Path(cfg["output"]) / name / "predictions" / key[:2] / (key + ".json")


def score_path(cfg, name, row, pred):
    key = digest([row, pred, cfg["evaluation"]])
    return Path(cfg["output"]) / name / "scores" / key[:2] / (key + ".json")


def read(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing output. Complete previous stage: {path}")
    return json.loads(path.read_text(encoding="utf8"))


def save(path, obj):
    write(path, json.dumps(obj, ensure_ascii=False) + "\n")
