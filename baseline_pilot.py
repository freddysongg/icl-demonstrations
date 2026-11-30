"""Run a pilot or the full Channel MetaICL baseline on MRPC."""

import argparse
import hashlib
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np
import torch
import transformers


PAPER_SEEDS = (100, 13, 21, 42, 87)
DEMONSTRATIONS = 16
PILOT_SIZE = 32
VALIDATION_SIZE = 408
CHECKPOINT_SHA256 = "68d05bbaaea4411589363df4629129b62033e8e46bb6f8a174ff94318b3db928"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/MetaICL/channel-metaicl/hr_to_lr/model.pt"
METAICL_REVISION = "ec0f1c199965f54d4b4d35556e5ca9ba0a6719ab"
RETHINKING_REVISION = "d8267faf528be6d53e83beb298e98964405d02c2"


def prepare_examples(metaicl: Path, rethinking: Path, seeds: tuple[int, ...]) -> None:
    subprocess.run(
        [sys.executable, "-c", (
            "import glue_mrpc; from datasets import load_dataset; "
            "mrpc = glue_mrpc.Glue_MRPC(); "
            "source = load_dataset('nyu-mll/glue', 'mrpc', "
            f"revision='{DATASET_REVISION}'); "
            "mrpc.load_dataset = lambda: source; "
            f"[mrpc.generate_k_shot_data(k={DEMONSTRATIONS}, seed=seed, path='../data/') "
            f"for seed in {seeds!r}]"
        ), "--do_test", "--test_k", str(DEMONSTRATIONS)],
        cwd=metaicl / "preprocess",
        check=True,
    )
    subprocess.run(
        [sys.executable, str(rethinking / "create_data.py"), "--variant", "random",
         "--dataset", "glue-mrpc", "--k", str(DEMONSTRATIONS), "--seed", ",".join(map(str, seeds))],
        cwd=metaicl,
        check=True,
    )

def run_baseline(*, full: bool) -> None:
    """Use upstream scoring with a compatibility alias for its training-only import."""
    root = Path(__file__).resolve().parent
    metaicl = root / "MetaICL"
    rethinking = root / "rethinking-demonstrations"
    seeds = PAPER_SEEDS if full else PAPER_SEEDS[:1]
    evaluation_size = VALIDATION_SIZE if full else PILOT_SIZE
    run_name = "baseline" if full else "pilot"
    sys.path.insert(0, str(metaicl))
    if not hasattr(transformers, "AdamW"):
        transformers.AdamW = torch.optim.AdamW
    from metaicl.data import MetaICLData
    from metaicl.model import MetaICLModel

    prepare_examples(metaicl, rethinking, seeds)

    assert torch.cuda.is_available()
    weights_path = root / "channel-metaicl.pt"
    with weights_path.open("rb") as checkpoint:
        checkpoint_sha256 = hashlib.file_digest(checkpoint, "sha256").hexdigest()
    assert checkpoint_sha256 == CHECKPOINT_SHA256, "Checkpoint differs from the pilot"
    config = transformers.GPT2Config.from_pretrained(
        "openai-community/gpt2-large", revision="32b71b12589c2f8d625668d2335a01cac3249519"
    )
    config._attn_implementation = "eager"
    config.use_cache = False
    model = transformers.GPT2LMHeadModel(config)
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(weights, strict=False)
    assert not missing and all(
        re.fullmatch(r"transformer\.h\.\d+\.attn\.(?:bias|masked_bias)", key)
        for key in unexpected
    ), (missing, unexpected)
    del weights
    logger = logging.getLogger(f"mrpc-{run_name}")
    scorer = MetaICLModel(logger=logger)
    scorer.model = model.cuda().eval()
    assert next(model.parameters()).dtype == torch.float32
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        "openai-community/gpt2", revision="607a30d783dfa663caf39e06633721c8d4cfcd7e"
    )

    dataset_dir = metaicl / "data"
    reference_validation = None
    for seed in seeds:
        gold_prefix = dataset_dir / "glue-mrpc" / f"glue-mrpc_{DEMONSTRATIONS}_{seed}"
        random_prefix = dataset_dir / "glue-mrpc_random" / f"glue-mrpc_random_{DEMONSTRATIONS}_{seed}"
        gold_rows = list(map(json.loads, Path(f"{gold_prefix}_train.jsonl").read_text().splitlines()))
        random_rows = list(map(json.loads, Path(f"{random_prefix}_train.jsonl").read_text().splitlines()))
        validation_rows = list(map(json.loads, Path(f"{gold_prefix}_test.jsonl").read_text().splitlines()))
        if reference_validation is None:
            reference_validation = validation_rows
        assert validation_rows == reference_validation and len(validation_rows) == VALIDATION_SIZE
        evaluation_rows = validation_rows[:evaluation_size]
        assert len(gold_rows) == len(random_rows) == DEMONSTRATIONS
        assert [(row["input"], row["options"]) for row in gold_rows] == [
            (row["input"], row["options"]) for row in random_rows
        ]
        truths = [row["output"] for row in evaluation_rows]
        assert set(truths) == set(evaluation_rows[0]["options"])

        conditions = [("correct_labels", gold_rows), ("random_labels", random_rows)]
        if seed == seeds[0]:
            conditions.insert(0, ("no_examples", []))
        condition_results = {}
        torch.cuda.reset_peak_memory_stats()
        for condition, demonstration_rows in conditions:
            tensorizer = MetaICLData(
                logger=logger, tokenizer=tokenizer, method="channel",
                use_demonstrations=bool(demonstration_rows), k=DEMONSTRATIONS,
                max_length=1024 if demonstration_rows else 256, max_length_per_example=256,
            )
            tensorizer.tensorize(demonstration_rows, evaluation_rows, add_newlines=True)
            started_at = time.perf_counter()
            losses = scorer.do_inference(tensorizer, batch_size=2)
            seconds = time.perf_counter() - started_at
            assert len(losses) == 2 * len(evaluation_rows) and np.isfinite(losses).all()
            predictions = scorer.do_predict(tensorizer, losses=losses)
            macro_f1 = float(tensorizer.evaluate(predictions, truths, is_classification=True))
            condition_results[condition] = {
                "macro_f1": macro_f1, "inference_seconds": seconds,
                "predictions": predictions, "candidate_losses": losses,
            }
            print(f"seed {seed}, {condition}: macro-F1={macro_f1:.4f}, {seconds:.2f}s")

        changed_labels = sum(gold["output"] != randomized["output"] for gold, randomized in zip(gold_rows, random_rows))
        assert changed_labels > 0
        report = {
            "seed": seed, "validation_indices": list(range(len(evaluation_rows))),
            "validation_ground_truth": truths, "candidate_label_order": evaluation_rows[0]["options"],
            "gold_demonstrations": gold_rows, "random_demonstrations": random_rows,
            "changed_demonstration_labels": changed_labels, "conditions": condition_results,
            "dataset_revision": DATASET_REVISION, "checkpoint_url": CHECKPOINT_URL,
            "checkpoint_sha256": checkpoint_sha256, "metaicl_revision": METAICL_REVISION,
            "rethinking_revision": RETHINKING_REVISION, "ignored_legacy_attention_buffers": len(unexpected),
            "gpu": torch.cuda.get_device_name(0), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "torch": torch.__version__, "transformers": transformers.__version__,
        }
        output_path = root / f"mrpc-{run_name}-seed{seed}.json"
        temporary_path = output_path.with_suffix(".json.part")
        temporary_path.write_text(json.dumps(report, indent=2) + "\n")
        temporary_path.replace(output_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Run all 408 validation pairs across five seeds")
    run_baseline(full=parser.parse_args().full)
