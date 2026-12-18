# SPDX-License-Identifier: Apache-2.0
"""Token-exact, persisted workloads shared by every allocator backend."""

import hashlib
import json
import random
from pathlib import Path

NO_CHAT = {"trec", "triviaqa", "samsum", "lsht", "lcc", "repobench-p"}


def encode(tokenizer, text, task, chat=True):
    if chat and task not in NO_CHAT:
        tokens = tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
        )
        return list(tokens["input_ids"] if hasattr(tokens, "keys") else tokens)
    return tokenizer.encode(text, add_special_tokens=False)


def make_niah(tokenizer, context_length, depths, count, seed, haystack, chat=True):
    """Insert the original needle into a real corpus at token-based depths.

    context_length includes the complete rendered input, excluding the answer.
    Scoring uses the official RULER retrieval metric, not the original LLM judge.
    """
    # The full corpus is sliced before any prompt is submitted to the model.
    corpus = tokenizer.encode(haystack, add_special_tokens=False, verbose=False)
    if not corpus:
        raise ValueError("empty haystack")
    rng = random.Random(seed)
    needle = (
        "The best thing to do in San Francisco is eat a sandwich and sit in "
        "Dolores Park on a sunny day."
    )
    question = "What is the best thing to do in San Francisco?"
    rows = []
    for depth in depths:
        if not 0 <= depth <= 100:
            raise ValueError("needle depths must be between 0 and 100")
        for index in range(count):
            offset = rng.randrange(len(corpus))
            rotated = corpus[offset:] + corpus[:offset]
            background = rotated * (context_length // len(corpus) + 2)

            def render(n, depth=depth, background=background):
                position = round(n * depth / 100)
                before = tokenizer.decode(background[:position])
                after = tokenizer.decode(background[position:n])
                text = (
                    "Read the following documents and answer the question.\n"
                    f"<documents>\n{before}\n{needle}\n{after}\n</documents>\n"
                    f"{question}\nAnswer using only the information in the documents."
                )
                return text, encode(tokenizer, text, "niah", chat)

            low, high = 0, context_length
            best = None
            while low <= high:
                mid = (low + high) // 2
                text, tokens = render(mid)
                if len(tokens) <= context_length:
                    best = (text, tokens, mid)
                    low = mid + 1
                else:
                    high = mid - 1
            if best is None:
                raise ValueError("context budget cannot contain needle and template")
            text, tokens, n = best
            rows.append(
                {
                    "id": f"niah-{context_length}-{depth}-{index}",
                    "task": "niah",
                    "prompt": text,
                    "prompt_token_ids": tokens,
                    "context_length": len(tokens),
                    "depth": depth,
                    "background_tokens": n,
                    "insertion_background_token": round(n * depth / 100),
                    "answers": [
                        "eat a sandwich and sit in Dolores Park on a sunny day"
                    ],
                    "max_tokens": 128,
                    "metric": "RULER string_match_all on adapted original NIAH task",
                }
            )
    return rows


def locality(rows, tokenizer, *, count, probability, policy, seed):
    """Make a custom performance trace with unchanged reusable token prefixes."""
    if not 0 <= probability <= 1 or count <= 0:
        raise ValueError("invalid prefix count or reuse probability")
    rng = random.Random(seed)
    prefixes = [r["prompt_token_ids"] for r in rows[:count]]
    if not prefixes:
        return rows
    result = []
    for i, row in enumerate(rows):
        item = dict(row)
        if rng.random() < probability:
            if policy == "sequential":
                choice = i % len(prefixes)
            elif policy == "uniform":
                choice = rng.randrange(len(prefixes))
            elif policy == "zipf":
                choice = rng.choices(
                    range(len(prefixes)),
                    weights=[1 / (j + 1) for j in range(len(prefixes))],
                )[0]
            else:
                half = max(1, len(prefixes) // 2)
                start = 0 if i < len(rows) // 2 else len(prefixes) - half
                choice = start + rng.randrange(half)
            suffix = tokenizer.encode(
                f"\nRequest {i}: respond briefly.", add_special_tokens=False
            )
            item["prompt_token_ids"] = prefixes[choice] + suffix
            item["prefix_id"] = choice
        else:
            unique = tokenizer.encode(
                f"Independent request {i}:\n", add_special_tokens=False
            )
            item["prompt_token_ids"] = unique + item["prompt_token_ids"]
            item["prefix_id"] = None
        item["prompt"] = tokenizer.decode(item["prompt_token_ids"])
        item["context_length"] = len(item["prompt_token_ids"])
        item["custom_prefix_trace"] = True
        result.append(item)
    return result


def save_manifest(path: Path, config, rows):
    payload = {"config": config, "requests": rows}
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    payload["sha256"] = digest
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


def read_manifest(path: Path):
    payload = json.loads(path.read_text())
    digest = payload.pop("sha256")
    actual = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
    if actual != digest:
        raise ValueError(f"workload hash mismatch: {path}")
    payload["sha256"] = digest
    return payload
