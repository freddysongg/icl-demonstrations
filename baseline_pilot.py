"""Run the Channel MetaICL baseline or paired retrieval comparisons on MRPC."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from itertools import accumulate
import json
import logging
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Literal, TYPE_CHECKING
import unicodedata

import numpy as np
import torch
import transformers

if TYPE_CHECKING:
    from metaicl.data import MetaICLData
    from metaicl.model import MetaICLModel


PAPER_SEEDS = (100, 13, 21, 42, 87)
DEMONSTRATIONS = 16
PILOT_SIZE = 32
VALIDATION_SIZE = 408
CONTEXT_TOKENS = 1024
EXAMPLE_TOKENS = 256
CHECKPOINT_SHA256 = "68d05bbaaea4411589363df4629129b62033e8e46bb6f8a174ff94318b3db928"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/MetaICL/channel-metaicl/hr_to_lr/model.pt"
METAICL_REVISION = "ec0f1c199965f54d4b4d35556e5ca9ba0a6719ab"
RETHINKING_REVISION = "d8267faf528be6d53e83beb298e98964405d02c2"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
EMBEDDING_MAX_TOKENS = 256
EMBEDDING_BATCH_SIZE = 64
RunMode = Literal["pilot", "baseline", "similarity-pilot", "similarity-full", "embedding-pilot"]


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

def sentence_pair_similarities(train_pairs: list[dict], query_pairs: list[dict]) -> np.ndarray:
    """Pool and normalize MiniLM embeddings, then allow either sentence alignment."""
    embedding_tokenizer = transformers.AutoTokenizer.from_pretrained(EMBEDDING_MODEL, revision=EMBEDDING_REVISION)
    encoder = transformers.AutoModel.from_pretrained(
        EMBEDDING_MODEL, revision=EMBEDDING_REVISION, use_safetensors=True,
    ).cuda().eval()
    sentences = [row[key] for row in train_pairs + query_pairs for key in ("sentence1", "sentence2")]
    batches = []
    with torch.inference_mode():
        for offset in range(0, len(sentences), EMBEDDING_BATCH_SIZE):
            tokens = embedding_tokenizer(
                sentences[offset:offset + EMBEDDING_BATCH_SIZE], padding=True, truncation=True,
                max_length=EMBEDDING_MAX_TOKENS, return_tensors="pt",
            ).to("cuda")
            hidden_states = encoder(**tokens).last_hidden_state
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (hidden_states * mask).sum(dim=1) / mask.sum(dim=1)
            batches.append(torch.nn.functional.normalize(pooled, dim=1).cpu().numpy())
    pair_embeddings = np.concatenate(batches).reshape(len(train_pairs) + len(query_pairs), 2, -1)
    train_embeddings = pair_embeddings[:len(train_pairs)]
    query_embeddings = pair_embeddings[len(train_pairs):]
    direct = query_embeddings[:, 0] @ train_embeddings[:, 0].T + query_embeddings[:, 1] @ train_embeddings[:, 1].T
    swapped = query_embeddings[:, 0] @ train_embeddings[:, 1].T + query_embeddings[:, 1] @ train_embeddings[:, 0].T
    similarities = np.maximum(direct, swapped) / 2
    assert np.isfinite(similarities).all()
    return similarities


def run_similarity(
    root: Path,
    tensorizer: MetaICLData,
    scorer: MetaICLModel,
    *,
    seeds: tuple[int, ...],
    evaluation_size: int,
    use_embeddings: bool,
) -> None:
    """Vary retrieval while pairing the original label and exact token length by slot."""
    import datasets
    import sklearn
    from sklearn.metrics import f1_score

    pilot_seed = PAPER_SEEDS[0]
    full = evaluation_size == VALIDATION_SIZE
    baseline = json.loads((root / f"mrpc-pilot-seed{pilot_seed}.json").read_text())
    assert baseline["seed"] == pilot_seed and baseline["validation_indices"] == list(range(PILOT_SIZE))
    assert baseline["dataset_revision"] == DATASET_REVISION
    assert baseline["checkpoint_sha256"] == CHECKPOINT_SHA256
    options = baseline["candidate_label_order"]
    saved_pilot = (
        json.loads((root / f"mrpc-similarity-pilot-seed{pilot_seed}.json").read_text())
        if full or use_embeddings else None
    )

    def normalize(sentence: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", sentence).casefold().split())

    def format_pair(row: dict) -> dict:
        return {
            "task": "glue-mrpc",
            "input": f"sentence 1: {row['sentence1']} [SEP] sentence 2: {row['sentence2']}".strip().replace("\\n", " "),
            "output": ("not_equivalent", "equivalent")[row["label"]],
            "options": options,
        }

    mrpc = datasets.load_dataset("nyu-mll/glue", "mrpc", revision=DATASET_REVISION)
    train_source = list(mrpc["train"])
    validation_source = list(mrpc["validation"].select(range(evaluation_size)))
    train_rows = list(map(format_pair, train_source))
    queries = list(map(format_pair, validation_source))
    truths = [query["output"] for query in queries]
    baseline_dataset = root / "MetaICL" / "data" / "glue-mrpc"
    baseline_validation = baseline_dataset / f"glue-mrpc_{DEMONSTRATIONS}_{pilot_seed}_test.jsonl"
    assert queries == list(map(json.loads, baseline_validation.read_text().splitlines()[:evaluation_size]))
    assert truths[:PILOT_SIZE] == baseline["validation_ground_truth"]
    assert len(train_rows) == 3668

    if use_embeddings:
        assert saved_pilot is not None and saved_pilot["queries"] == queries
        similarities = sentence_pair_similarities(train_source, validation_source)
    else:
        from sklearn.feature_extraction.text import TfidfVectorizer

        vectorizer = TfidfVectorizer(ngram_range=(1, 2), norm="l2")
        train_vectors = vectorizer.fit_transform(f"{row['sentence1']} {row['sentence2']}" for row in train_source)
        query_vectors = vectorizer.transform(f"{row['sentence1']} {row['sentence2']}" for row in validation_source)
        similarities = (query_vectors @ train_vectors.T).toarray()

    train_sentences = [
        {normalize(row["sentence1"]), normalize(row["sentence2"])} for row in train_source
    ]
    train_lengths = [
        len(tokens) for tokens in tensorizer.tokenizer(["\n" + row["input"] for row in train_rows])["input_ids"]
    ]
    for seed in seeds:
        labels_path = root / "MetaICL" / "data" / "glue-mrpc_random" / f"glue-mrpc_random_{DEMONSTRATIONS}_{seed}_train.jsonl"
        displayed_labels = [json.loads(row)["output"] for row in labels_path.read_text().splitlines()]
        assert len(displayed_labels) == DEMONSTRATIONS and set(displayed_labels) == set(options)
        if seed == pilot_seed:
            assert displayed_labels == [demo["output"] for demo in baseline["random_demonstrations"]]
        label_prefixes = [label if slot == 0 else "\n\n\n" + label for slot, label in enumerate(displayed_labels)]
        prefix_lengths = [len(tokens) for tokens in tensorizer.tokenizer(label_prefixes)["input_ids"]]
        assert max(train_lengths) + max(prefix_lengths) + 2 <= EXAMPLE_TOKENS

        control_rng = np.random.default_rng(seed)
        order_rng = np.random.default_rng(seed + 1)
        matches = []
        for query_index, validation_row in enumerate(validation_source):
            query_sentences = {normalize(validation_row["sentence1"]), normalize(validation_row["sentence2"])}
            eligible = [index for index, sentences in enumerate(train_sentences) if query_sentences.isdisjoint(sentences)]
            buckets = defaultdict(list)
            for index in eligible:
                buckets[(train_rows[index]["output"], train_lengths[index])].append(index)
            random_indices = control_rng.choice(eligible, size=DEMONSTRATIONS, replace=False).tolist()
            slots_by_bucket = defaultdict(list)
            for slot, train_index in enumerate(random_indices):
                slots_by_bucket[(train_rows[train_index]["output"], train_lengths[train_index])].append(slot)

            similar_indices = random_indices.copy()
            query_similarity = similarities[query_index]
            for bucket, slots in slots_by_bucket.items():
                ranked = sorted(buckets[bucket], key=lambda index: (-query_similarity[index], index))
                selected = order_rng.permutation(ranked[:len(slots)]).tolist()
                for slot, train_index in zip(slots, selected):
                    similar_indices[slot] = train_index
            assert len(set(similar_indices)) == DEMONSTRATIONS
            assert all(query_sentences.isdisjoint(train_sentences[index]) for index in similar_indices)
            assert all(
                (train_rows[left]["output"], train_lengths[left]) == (train_rows[right]["output"], train_lengths[right])
                for left, right in zip(random_indices, similar_indices)
            )
            matches.append({"random": random_indices, "similar": similar_indices})

        mean_similarities = {
            name: float(np.mean([similarities[index, match[name]] for index, match in enumerate(matches)]))
            for name in ("random", "similar")
        }
        assert mean_similarities["similar"] > mean_similarities["random"]
        method = "sentence embeddings" if use_embeddings else "TF-IDF"
        print(f"seed {seed}, mean {method} cosine similarity: {mean_similarities}", flush=True)
        if use_embeddings:
            assert saved_pilot is not None and saved_pilot["displayed_labels"] == displayed_labels
            for match, original_match in zip(matches, saved_pilot["matches"], strict=True):
                assert match["random"] == [row["train_index"] for row in original_match["random"]]
            for query_index in (0, 12):
                nearest = max(matches[query_index]["similar"], key=lambda index: similarities[query_index, index])
                print(f"retrieval preview {query_index}: {queries[query_index]['input']}", flush=True)
                print(f"selected training pair {nearest}: {train_rows[nearest]['input']}", flush=True)

        condition_results = {}
        random_masks = []
        truncations = []
        for name in ("random", "similar"):
            predictions = []
            candidate_losses = []
            started_at = time.perf_counter()
            for query_index, (query, match) in enumerate(zip(queries, matches)):
                indices = match[name]
                demonstrations = [dict(train_rows[index], output=label) for index, label in zip(indices, displayed_labels)]
                tensorizer.tensorize(demonstrations, [query], add_newlines=True)
                masks = (tensorizer.tensorized_inputs["attention_mask"], tensorizer.tensorized_inputs["token_type_ids"])
                if name == "random":
                    random_masks.append(masks)
                    query_prefixes, query_inputs, _ = tensorizer._prepro_each_datapoint(query, is_first=False)
                    prefix_size = sum(train_lengths[index] for index in indices) + sum(prefix_lengths)
                    truncations.append([max(0, prefix_size + len(p) + len(x) - CONTEXT_TOKENS) for p, x in zip(query_prefixes, query_inputs)])
                else:
                    assert all(torch.equal(left, right) for left, right in zip(masks, random_masks[query_index]))
                losses = scorer.do_inference(tensorizer, batch_size=2)
                assert len(losses) == len(options) and np.isfinite(losses).all()
                candidate_losses.append(losses)
                predictions.extend(scorer.do_predict(tensorizer, losses=losses))

            score = float(f1_score(truths, predictions, labels=options, average="macro"))
            condition_results[name] = {"macro_f1": score, "predictions": predictions,
                                       "candidate_losses": candidate_losses, "seconds": time.perf_counter() - started_at}
            print(f"seed {seed}, {name} demonstrations: macro-F1={score:.4f}", flush=True)

        visible_slots = [
            [slot for slot, start in enumerate(accumulate(
                (train_lengths[index] + prefix for index, prefix in zip(match["random"], prefix_lengths)),
                initial=0,
            )) if slot < DEMONSTRATIONS and start >= max(cropped)]
            for match, cropped in zip(matches, truncations)
        ]
        visible_similarities = {
            name: float(np.mean([
                similarities[query_index, matches[query_index][name][slot]]
                for query_index, slots in enumerate(visible_slots) for slot in slots
            ]))
            for name in ("random", "similar")
        }
        assert visible_similarities["similar"] > visible_similarities["random"]
        report = {
            "seed": seed, "validation_indices": list(range(evaluation_size)), "validation_ground_truth": truths,
            "queries": queries, "candidate_label_order": options, "displayed_labels": displayed_labels,
            "checkpoint_sha256": CHECKPOINT_SHA256, "dataset_revision": DATASET_REVISION,
            "metaicl_revision": METAICL_REVISION, "torch": torch.__version__, "transformers": transformers.__version__,
            "sklearn": sklearn.__version__, "mean_cosine_similarity": mean_similarities,
            "paired_truncated_tokens": truncations, "conditions": condition_results,
            "fully_visible_slots": visible_slots, "mean_visible_cosine_similarity": visible_similarities,
            "matches": [
                {name: [{"train_index": index, "input": train_rows[index]["input"], "training_label": train_rows[index]["output"],
                         "input_tokens": train_lengths[index], "cosine_similarity": float(similarities[query_index, index])}
                        for index in indices] for name, indices in match.items()}
                for query_index, match in enumerate(matches)
            ],
        }
        if use_embeddings:
            assert saved_pilot is not None
            assert truncations == saved_pilot["paired_truncated_tokens"]
            assert condition_results["random"]["predictions"] == saved_pilot["conditions"]["random"]["predictions"]
            report["embedding_model"] = EMBEDDING_MODEL
            report["embedding_revision"] = EMBEDDING_REVISION
            report["tfidf_retrieved_mean_embedding_cosine"] = float(np.mean([
                similarities[query_index, demo["train_index"]]
                for query_index, pairing in enumerate(saved_pilot["matches"]) for demo in pairing["similar"]
            ]))
            print("Saved random prompts and predictions match the TF-IDF pilot.", flush=True)
        elif saved_pilot is not None and seed == pilot_seed:
            assert report["queries"][:PILOT_SIZE] == saved_pilot["queries"]
            assert report["matches"][:PILOT_SIZE] == saved_pilot["matches"]
            assert report["paired_truncated_tokens"][:PILOT_SIZE] == saved_pilot["paired_truncated_tokens"]
            for name, condition in condition_results.items():
                assert condition["predictions"][:PILOT_SIZE] == saved_pilot["conditions"][name]["predictions"], name
            print("Seed 100 reproduces the pilot matches, prompt truncation, and predictions.", flush=True)

        run_name = "embedding-pilot" if use_embeddings else ("similarity-full" if full else "similarity-pilot")
        result = root / f"mrpc-{run_name}-seed{seed}.json"
        temporary = result.with_suffix(".json.part")
        temporary.write_text(json.dumps(report, indent=2) + "\n")
        temporary.replace(result)



def run_baseline(mode: RunMode) -> None:
    """Use upstream scoring with a compatibility alias for its training-only import."""
    root = Path(__file__).resolve().parent
    metaicl = root / "MetaICL"
    rethinking = root / "rethinking-demonstrations"
    full = mode in ("baseline", "similarity-full")
    seeds = PAPER_SEEDS if full else PAPER_SEEDS[:1]
    evaluation_size = VALIDATION_SIZE if full else PILOT_SIZE
    run_name = mode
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
    if mode in ("similarity-pilot", "similarity-full", "embedding-pilot"):
        tensorizer = MetaICLData(
            logger=logger, tokenizer=tokenizer, method="channel", use_demonstrations=True,
            k=DEMONSTRATIONS, max_length=CONTEXT_TOKENS, max_length_per_example=EXAMPLE_TOKENS,
        )
        run_similarity(root, tensorizer, scorer, seeds=seeds, evaluation_size=evaluation_size,
                       use_embeddings=mode == "embedding-pilot")
        return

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
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--full", action="store_const", dest="mode", const="baseline",
                      help="Run the baseline on all 408 validation pairs across five seeds")
    mode.add_argument("--similarity-pilot", action="store_const", dest="mode", const="similarity-pilot",
                      help="Compare TF-IDF and matched random retrieval on 32 validation pairs")
    mode.add_argument("--similarity-full", action="store_const", dest="mode", const="similarity-full",
                      help="Compare TF-IDF and matched random retrieval on all 408 validation pairs across five seeds")
    mode.add_argument("--embedding-pilot", action="store_const", dest="mode", const="embedding-pilot",
                      help="Compare MiniLM and the saved matched random prompts on 32 validation pairs")
    parser.set_defaults(mode="pilot")
    run_baseline(parser.parse_args().mode)
