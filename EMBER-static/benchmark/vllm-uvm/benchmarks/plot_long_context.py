# SPDX-License-Identifier: Apache-2.0
"""Plot successful, matched long-context experiments as PNG and PDF figures."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

COLORS = {"vllm": "#4c78a8", "offload": "#f58518", "uvm": "#54a24b", "ember": "#e45756"}
DIMENSIONS = (
    "benchmark",
    "mode",
    "model",
    "revision",
    "output_tokens",
    "batch_size",
    "context_length",
    "cache_state",
    "block_size",
    "attention_backend",
    "disable_flashinfer_autotune",
    "cuda_launch_blocking",
    "flashinfer_sampler",
    "kv_cache_gib",
    "gpu_memory_utilization",
    "cpu_offload_gib",
    "seed",
    "chat",
    "ignore_eos",
    "tasks",
    "extended",
    "prefix_count",
    "prefix_reuse_probability",
    "locality",
    "num_prompts",
    "workload_suite_sha256",
    "benchmark_code_sha256",
    "repository_commit",
    "vllm_version",
)


def records(root):
    for path in sorted(root.rglob("result.json")):
        data = json.loads(path.read_text())
        if data.get("status") == "success":
            yield data


def signature(record, exclude=()):
    cfg = record["config"]
    return tuple((key, cfg.get(key)) for key in DIMENSIONS if key not in exclude)


def implementation(record):
    cfg = record["config"]
    return (
        cfg["backend"],
        str(cfg.get("allocator", "")),
        str(cfg.get("library_sha256", "")),
        str(cfg.get("library", "")),
    )


def label(variant):
    return "/".join(x for x in variant[:3] if x and x != "None")[:60]


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def save(fig, path, plt):
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def suffix(key):
    return hashlib.sha256(repr(key).encode()).hexdigest()[:10]


def metric_plots(plt, data, output, metric, axis, xlabel, ylabel, filename):
    # Each file fixes every dimension other than its plotted axis. Aggregate
    # repetitions only when their persisted workloads also match exactly.
    facets = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for record in data:
        cfg, agg = record["config"], record.get("aggregate", {})
        x = cfg.get(axis, agg.get(axis))
        y = agg.get(metric)
        if not number(x) or not number(y):
            continue
        exclude = (axis,) if axis in DIMENSIONS else ("context_length", "batch_size")
        key = signature(record, exclude)
        facets[key][implementation(record)][(x, record.get("workload_sha256"))].append(
            y
        )
    for key, backends in facets.items():
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for backend, groups in sorted(backends.items()):
            points = sorted(
                (x, mean(v), stdev(v) if len(v) > 1 else 0)
                for (x, _), v in groups.items()
            )
            # Points are intentionally unconnected: failed/missing grid cells
            # never acquire an interpolated throughput or latency.
            ax.errorbar(
                [p[0] for p in points],
                [p[1] for p in points],
                yerr=[p[2] for p in points],
                fmt="o",
                capsize=3,
                color=COLORS.get(backend[0]),
                label=label(backend),
            )
        context_label = xlabel
        if axis == "context_length":
            context_label = (
                "RULER preparation sequence budget (tokens)"
                if dict(key).get("benchmark") == "ruler"
                else xlabel
            )
        ax.set(xlabel=context_label, ylabel=ylabel)
        ax.grid(alpha=0.25)
        ax.legend()
        fig.tight_layout()
        save(fig, output / f"{filename}-{suffix(key)}", plt)


def speedup_plots(plt, data, output, baseline):
    matched = defaultdict(lambda: defaultdict(list))
    for record in data:
        value = record.get("aggregate", {}).get("output_tokens_per_second")
        if not number(value) or value <= 0:
            continue
        cfg = record["config"]
        key = (signature(record), record.get("workload_sha256"), cfg.get("repeat"))
        matched[key][cfg["backend"]].append(record)
    ratios = []
    for backends in matched.values():
        if baseline not in backends or len(backends[baseline]) != 1:
            continue
        base = backends[baseline][0]["aggregate"]["output_tokens_per_second"]
        for backend, candidates in backends.items():
            if backend == baseline:
                continue
            for record in candidates:
                ratios.append(
                    {
                        **record,
                        "aggregate": {
                            "speedup": record["aggregate"]["output_tokens_per_second"]
                            / base
                        },
                    }
                )
    metric_plots(
        plt,
        ratios,
        output,
        "speedup",
        "batch_size",
        "Offline batch size",
        f"Speedup relative to {baseline}",
        f"speedup-vs-{baseline}",
    )


def accuracy_plots(plt, data, output):
    facets = defaultdict(list)
    for record in data:
        if record["config"].get("mode") == "accuracy":
            facets[signature(record, ("context_length",))].append(record)
    for key, group in facets.items():
        tasks = defaultdict(lambda: defaultdict(list))
        depths = defaultdict(lambda: defaultdict(list))
        for record in group:
            backend = implementation(record)
            for task, score in record.get("accuracy", {}).items():
                if isinstance(score, dict):
                    for bucket, value in score.items():
                        if number(value):
                            tasks[f"{task}/{bucket}"][backend].append(value)
                elif number(score):
                    tasks[task][backend].append(score)
            for row in record.get("requests", []):
                if number(row.get("score")) and row.get("depth") is not None:
                    cell = (record["config"]["context_length"], row["depth"])
                    depths[backend][cell].append(row["score"])
        if tasks:
            names = sorted(tasks)
            backends = sorted({b for task in tasks.values() for b in task})
            fig, ax = plt.subplots(figsize=(max(6.4, len(names) * 0.8), 4))
            width = 0.8 / len(backends)
            for i, backend in enumerate(backends):
                values = [
                    mean(tasks[t][backend]) if tasks[t][backend] else float("nan")
                    for t in names
                ]
                ax.bar(
                    [
                        j + (i - (len(backends) - 1) / 2) * width
                        for j in range(len(names))
                    ],
                    values,
                    width,
                    yerr=[
                        stdev(tasks[t][backend]) if len(tasks[t][backend]) > 1 else 0
                        for t in names
                    ],
                    capsize=3,
                    label=label(backend),
                    color=COLORS.get(backend[0]),
                )
            ax.set(xticks=range(len(names)), xticklabels=names, ylabel="Score (%)")
            ax.tick_params(axis="x", labelrotation=35)
            ax.legend()
            save(fig, output / f"accuracy-by-task-{suffix(key)}", plt)
        for backend, cells in depths.items():
            contexts = sorted({c for c, _ in cells})
            positions = sorted({d for _, d in cells})
            matrix = [
                [
                    mean(cells[(c, d)]) if cells[(c, d)] else float("nan")
                    for d in positions
                ]
                for c in contexts
            ]
            fig, ax = plt.subplots(figsize=(6.4, 4))
            cmap = plt.get_cmap("viridis").copy()
            cmap.set_bad("lightgrey")
            plot = ax.imshow(matrix, aspect="auto", vmin=0, vmax=100, cmap=cmap)
            ax.set(
                xticks=range(len(positions)),
                xticklabels=positions,
                yticks=range(len(contexts)),
                yticklabels=contexts,
                xlabel="Needle depth (%)",
                ylabel="Total context budget (tokens)",
                title=label(backend),
            )
            fig.colorbar(plot, ax=ax, label="Retrieval accuracy (%)")
            save(
                fig, output / f"niah-heatmap-{backend[0]}-{suffix((key, backend))}", plt
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 10, "pdf.fonttype": 42})
    data = list(records(args.input))
    args.output.mkdir(parents=True, exist_ok=True)
    specs = [
        (
            "output_tokens_per_second",
            "batch_size",
            "Offline batch size",
            "Output tokens/s",
            "throughput-vs-batch",
        ),
        (
            "output_tokens_per_second",
            "context_length",
            "Context budget / filter ceiling (tokens)",
            "Output tokens/s",
            "throughput-vs-context",
        ),
        (
            "ttft_mean",
            "batch_size",
            "Offline batch size",
            "Mean TTFT (s)",
            "ttft-vs-batch",
        ),
        (
            "tpot_mean",
            "context_length",
            "Context budget / filter ceiling (tokens)",
            "Mean TPOT (s)",
            "tpot-vs-context",
        ),
        (
            "output_tokens_per_second",
            "offered_oversubscription_ratio",
            "Offered KV / free VRAM before KV",
            "Output tokens/s",
            "throughput-vs-pressure",
        ),
        (
            "pcie_transfer_bytes",
            "offered_oversubscription_ratio",
            "Offered KV / free VRAM before KV",
            "PCIe transfer bytes",
            "pcie-vs-pressure",
        ),
        (
            "uvm_page_faults",
            "offered_oversubscription_ratio",
            "Offered KV / free VRAM before KV",
            "UVM page faults",
            "faults-vs-pressure",
        ),
    ]
    for metric, axis, xlabel, ylabel, name in specs:
        metric_plots(plt, data, args.output, metric, axis, xlabel, ylabel, name)
    for baseline in ("vllm", "uvm"):
        speedup_plots(plt, data, args.output, baseline)
    accuracy_plots(plt, data, args.output)
    print(f"Read {len(data)} successful configurations; figures: {args.output}")


if __name__ == "__main__":
    main()
