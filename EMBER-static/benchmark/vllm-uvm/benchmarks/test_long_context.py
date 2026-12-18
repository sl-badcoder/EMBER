# SPDX-License-Identifier: Apache-2.0
"""CPU checks for workload identity, context budgets, scores and failed runs.

Run directly with .venv/bin/python benchmarks/test_long_context.py.
GPU inference is checked separately by smoke_long_context.sh.
"""

import io
import json
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr
from pathlib import Path
from types import SimpleNamespace

from benchmark_long_context import (
    build_workload,
    cleanup_worker,
    finite_json,
    parser,
    score_requests,
    worker,
)
from long_context_workloads import locality, make_niah, read_manifest, save_manifest


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False, verbose=True):
        return list(text.encode())

    def decode(self, tokens):
        return bytes(tokens).decode()

    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True):
        return self.encode("<user>" + messages[0]["content"] + "<assistant>")


class WorkloadTests(unittest.TestCase):
    def test_needle_survives_at_both_edges_with_complete_template_budget(self):
        tokenizer = CharacterTokenizer()
        rows = make_niah(tokenizer, 1024, [0, 50, 100], 2, 42, "A real sentence. ")
        self.assertEqual(len(rows), 6)
        for row in rows:
            self.assertEqual(len(row["prompt_token_ids"]), 1024)
            self.assertIn("Dolores Park", row["prompt"])
            self.assertIn("What is the best thing", row["prompt"])
            self.assertEqual(row["context_length"], len(row["prompt_token_ids"]))
        self.assertEqual(
            rows, make_niah(tokenizer, 1024, [0, 50, 100], 2, 42, "A real sentence. ")
        )
        with self.assertRaises(ValueError):
            make_niah(tokenizer, 32, [50], 1, 42, "A sentence. ")

    def test_chat_template_accepts_transformers_mapping_output(self):
        from long_context_workloads import encode

        class MappingTokenizer(CharacterTokenizer):
            def apply_chat_template(self, *args, **kwargs):
                return {"input_ids": [1, 2, 3], "attention_mask": [1, 1, 1]}

        self.assertEqual(encode(MappingTokenizer(), "text", "niah"), [1, 2, 3])

    def test_jsonl_preserves_unicode_line_separators_inside_documents(self):
        from long_context_sources import load_longbench

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "qasper.jsonl"
            row = {"context": "first\u2028second"}
            path.write_text(json.dumps(row, ensure_ascii=False) + "\n")
            self.assertEqual(load_longbench("qasper", data_dir=Path(directory)), [row])

    def test_manifest_replay_preserves_tokens_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "workload.json"
            rows = [{"prompt_token_ids": [1, 2, 3], "answers": ["answer"]}]
            saved = save_manifest(path, {"seed": 42}, rows)
            self.assertEqual(read_manifest(path), saved)
            payload = json.loads(path.read_text())
            payload["requests"][0]["prompt_token_ids"][0] = 99
            path.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                read_manifest(path)

    def test_reuse_policy_preserves_identical_prefix_tokens(self):
        tokenizer = CharacterTokenizer()
        rows = make_niah(tokenizer, 512, [50], 5, 42, "A sentence. ")
        for policy in ("sequential", "uniform", "zipf", "hotset"):
            trace = locality(
                rows, tokenizer, count=2, probability=1, policy=policy, seed=42
            )
            for row in trace:
                expected = rows[row["prefix_id"]]["prompt_token_ids"]
                self.assertEqual(row["prompt_token_ids"][: len(expected)], expected)
            self.assertEqual(
                trace,
                locality(
                    rows, tokenizer, count=2, probability=1, policy=policy, seed=42
                ),
            )

    def test_decode_sweep_keeps_input_workload_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            corpus = Path(directory) / "essay.txt"
            corpus.write_text("A real sentence. " * 100)
            args = parser().parse_args(
                [
                    "--output-lengths",
                    "32,128",
                    "--haystack",
                    str(corpus),
                    "--num-prompts",
                    "1",
                    "--needle-depths",
                    "50",
                ]
            )
            first = build_workload(args, CharacterTokenizer(), 1024, 32)
            second = build_workload(args, CharacterTokenizer(), 1024, 128)
            self.assertEqual(first, second)
            self.assertLessEqual(first[0]["context_length"] + 128, 1024)

    def test_ruler_rejects_different_seed_and_missing_requested_samples(self):
        with tempfile.TemporaryDirectory() as directory:
            data = Path(directory) / "1024/niah_single_1/validation.jsonl"
            data.parent.mkdir(parents=True)
            data.write_text(
                json.dumps({"input": "Retrieve key", "outputs": ["value"]}) + "\n"
            )
            args = parser().parse_args(
                [
                    "--benchmark",
                    "ruler",
                    "--ruler-data",
                    directory,
                    "--num-prompts",
                    "2",
                ]
            )
            settings = {
                "model": args.model,
                "model_revision": args.revision,
                "seed": 7,
                "context": 1024,
            }
            metadata = data.with_suffix(".config.json")
            metadata.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "seed differs"):
                build_workload(args, CharacterTokenizer(), 1024, 32)
            settings["seed"] = args.seed
            metadata.write_text(json.dumps(settings))
            with self.assertRaisesRegex(ValueError, "fewer than 2"):
                build_workload(args, CharacterTokenizer(), 1024, 32)

    def test_speedups_keep_library_variants_and_reject_different_workloads(self):
        from unittest.mock import patch

        from plot_long_context import speedup_plots

        common = {"mode": "performance", "batch_size": 1, "repeat": 0}
        base = {
            "config": {**common, "backend": "vllm", "allocator": "native"},
            "workload_sha256": "same",
            "aggregate": {"output_tokens_per_second": 10.0},
        }
        a = {
            "config": {
                **common,
                "backend": "uvm",
                "allocator": "managed",
                "library_sha256": "a",
            },
            "workload_sha256": "same",
            "aggregate": {"output_tokens_per_second": 20.0},
        }
        b = {**a, "config": {**a["config"], "library_sha256": "b"}}
        different = {**a, "workload_sha256": "different"}
        with patch("plot_long_context.metric_plots") as plot:
            speedup_plots(None, [base, a, b, different], Path("unused"), "vllm")
        ratios = plot.call_args.args[1]
        self.assertEqual(len(ratios), 2)
        self.assertEqual({r["config"]["library_sha256"] for r in ratios}, {"a", "b"})
        self.assertTrue(all(r["aggregate"]["speedup"] == 2.0 for r in ratios))

    def test_empty_and_duplicate_sweeps_are_rejected_before_preparation(self):
        from benchmark_long_context import run

        for flag, value in (
            ("--backends", ""),
            ("--batch-sizes", ""),
            ("--context-lengths", ""),
            ("--output-lengths", ""),
            ("--batch-sizes", "1,1"),
        ):
            with self.assertRaisesRegex(ValueError, "nonempty"):
                run(parser().parse_args([flag, value]))

    def test_cleanup_preserves_original_cuda_error_and_closes_allocator_last(self):
        order = []

        def shutdown():
            order.append("engine")
            raise RuntimeError("sticky CUDA error during shutdown")

        def close_allocator():
            order.append("allocator")
            raise RuntimeError("allocator cleanup also failed")

        llm = SimpleNamespace(
            llm_engine=SimpleNamespace(engine_core=SimpleNamespace(shutdown=shutdown))
        )
        stack = ExitStack()
        stack.callback(close_allocator)
        result = {
            "status": "failed",
            "error": "original startup error",
            "traceback": "original trace",
            "failure_stage": "engine_initialization",
        }
        with redirect_stderr(io.StringIO()):
            cleanup_worker(llm, stack, result)
        self.assertEqual(order, ["engine", "allocator"])
        self.assertEqual(result["error"], "original startup error")
        self.assertEqual(result["traceback"], "original trace")
        self.assertEqual(len(result["cleanup_errors"]), 2)

    def test_cleanup_failure_invalidates_an_otherwise_successful_run(self):
        def fail():
            raise RuntimeError("shutdown failed")

        stack = ExitStack()
        stack.callback(fail)
        result = {"status": "success"}
        with redirect_stderr(io.StringIO()):
            cleanup_worker(None, stack, result)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["failure_stage"], "allocator_cleanup")
        self.assertIn("shutdown failed", result["error"])

    def test_empty_official_buckets_become_json_null(self):
        self.assertEqual(
            finite_json({"0-4k": 100.0, "8k+": float("nan")}),
            {"0-4k": 100.0, "8k+": None},
        )

    def test_external_ember_requires_explicit_setup_acknowledgment(self):
        import os
        from unittest.mock import patch

        with tempfile.TemporaryDirectory() as directory:
            cfg = vars(parser().parse_args([]))
            cfg.update(backend="ember", result_dir=directory)
            path = Path(directory) / "worker.json"
            path.write_text(json.dumps(cfg, default=str))
            with patch.dict(os.environ), redirect_stderr(io.StringIO()):
                os.environ.pop("EMBER_EXTERNAL", None)
                self.assertEqual(worker(path), 1)
            result = json.loads((Path(directory) / "result.json").read_text())
            self.assertEqual(result["status"], "unsupported")

    def test_official_metrics_use_reference_answers(self):
        repo = Path(__file__).parent / "vendor/LongBench"
        if not repo.exists():
            self.skipTest("run prepare_datasets.sh --sources-only for official metrics")
        args = parser().parse_args(["--benchmark", "longbench", "--mode", "accuracy"])
        rows = [
            {
                "task": "passage_retrieval_en",
                "prediction": "Paragraph 7",
                "answers": ["Paragraph 7"],
                "all_classes": [],
                "length": 1000,
            }
        ]
        self.assertEqual(score_requests(args, rows), {"passage_retrieval_en": 100.0})
        rows[0]["prediction"] = "Paragraph 9"
        self.assertEqual(score_requests(args, rows), {"passage_retrieval_en": 0.0})
        args.benchmark = "ruler"
        rows = [
            {
                "task": "niah_multivalue",
                "prediction": "1234",
                "answers": ["1234", "5678"],
            }
        ]
        self.assertEqual(score_requests(args, rows), {"niah_multivalue": 50.0})


if __name__ == "__main__":
    unittest.main()
