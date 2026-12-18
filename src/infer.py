import os
from pathlib import Path

from PIL import Image

from .common import dataset, prediction, save, settings, workers


def resolve_device(torch, options):
    """Resolve the local device without invoking CUDA on CPU runs."""
    device = options.get("device", "cuda")
    if device == "cpu":
        return "cpu"
    if device != "cuda":
        raise ValueError(f"Unsupported inference.device: {device!r}; use cpu or cuda")

    count = torch.cuda.device_count()
    if count == 0:
        raise RuntimeError("No CUDA GPU visible. Set inference.device: cpu for CPU inference.")
    rank = int(os.getenv("LOCAL_RANK", os.getenv("SLURM_LOCALID", 0)))
    index = 0 if count == 1 else rank
    if not 0 <= index < count:
        raise ValueError(f"CUDA index {index} out of range for {count} visible GPUs")
    torch.cuda.set_device(index)
    return index


def resolve_dtype(options):
    default = "float32" if options.get("device") == "cpu" else "bfloat16"
    dtype = options.get("dtype", default)
    if dtype not in ("float32", "float16", "bfloat16"):
        raise ValueError(f"Unsupported inference.dtype: {dtype!r}")
    return dtype


def load(spec, options):
    import torch
    from transformers import AutoProcessor, Gemma4ForConditionalGeneration, Qwen3_5ForConditionalGeneration

    dtype = resolve_dtype(options)
    device = resolve_device(torch, options)
    path = Path(spec["path"])
    if not path.is_dir():
        raise FileNotFoundError(path)
    processor = AutoProcessor.from_pretrained(path, local_files_only=True)
    cls = {"qwen35": Qwen3_5ForConditionalGeneration, "gemma4": Gemma4ForConditionalGeneration}
    model = cls[spec["family"]].from_pretrained(
        path, local_files_only=True, dtype=dtype, device_map={"": device}
    ).eval()

    @torch.inference_mode()
    def generate(image, question):
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": options["prompt"] + "\n" + question},
        ]}]
        batch = processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False,
        ).to(device=model.device, dtype=model.dtype)
        if "pixel_values" not in batch:
            raise ValueError("Processor did not encode the image")
        limit = options["max_new_tokens"]
        ids = model.generate(**batch, do_sample=False, max_new_tokens=limit)
        tokens = ids[0, batch["input_ids"].shape[1]:]
        return processor.decode(tokens, skip_special_tokens=True).strip(), len(tokens) == limit

    return generate


def run(cfg, names):
    rank, size = workers()
    rows = dataset(cfg)[rank::size]
    for name in names:
        generate = None
        for i, row in enumerate(rows, 1):
            path = prediction(cfg, name, row)
            if path.exists():
                continue
            if generate is None:
                generate = load(cfg["models"][name], cfg["inference"])
            with Image.open(row["image"]) as image:
                answer, limit = generate(image.convert("RGB"), row["question"])
            save(path, dict(uid=row["uid"], prediction=answer, hit_limit=limit))
            print(f"{name} rank={rank} {i}/{len(rows)}", flush=True)
        del generate


if __name__ == "__main__":
    run(*settings())
