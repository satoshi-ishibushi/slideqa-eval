import json
import re
import unicodedata
from functools import cache

from .common import dataset, prediction, read, save, score_path, settings, workers


def normalize(s):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", s)).casefold().rstrip("。.")


@cache
def client():
    from dotenv import load_dotenv
    from openai import OpenAI

    load_dotenv(".env")
    return OpenAI(timeout=90, max_retries=4)


def judge(options, row, answer):
    from pydantic import BaseModel, ConfigDict

    class Verdict(BaseModel):
        model_config = ConfigDict(extra="forbid", strict=True)
        correct: bool
        reason: str

    payload = dict(question=row["question"], reference=row["answer"], candidate=answer)
    response = client().responses.parse(
        model=options["judge_model"], instructions=options["rubric"],
        input=json.dumps(payload, ensure_ascii=False), text_format=Verdict, store=False,
    )
    result = response.output_parsed
    if response.status != "completed" or result is None:
        raise RuntimeError(f"Judge failed: {response.id} {response.status}")
    return dict(correct=result.correct, reason=result.reason,
                judge=response.model, response_id=response.id)


def grade(options, row, pred):
    metric = options["levels"][row["level"]]
    answer, gold = pred["prediction"], row["answer"]
    if not answer.strip():
        result = dict(correct=False, reason="empty")
    elif metric == "judge":
        result = judge(options, row, answer)
    else:
        match = answer == gold if metric == "exact" else normalize(answer) == normalize(gold)
        result = dict(correct=match, reason=metric)
    return dict(metric=metric, **result)


def run(cfg, names):
    rank, size = workers()
    rows = dataset(cfg)
    # Verify all shards before submitting any paid requests.
    for name in names:
        for row in rows:
            read(prediction(cfg, name, row))
    for name in names:
        for i, row in enumerate(rows[rank::size], 1):
            pred = read(prediction(cfg, name, row))
            path = score_path(cfg, name, row, pred)
            if not path.exists():
                save(path, grade(cfg["evaluation"], row, pred))
                print(f"{name} rank={rank} scored={i}", flush=True)


if __name__ == "__main__":
    run(*settings())
