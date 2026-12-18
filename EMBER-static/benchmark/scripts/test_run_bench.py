"""CPU-only integration tests for the orchestration, using fake GPU tools."""
import csv
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest


class CrystalTimingSourceTests(unittest.TestCase):
    def test_all_queries_use_consistent_timing_csv(self):
        ssb = Path(__file__).parents[1] / "crystal/src/ssb"
        queries = ("q11", "q12", "q13", "q21", "q22", "q23", "q31",
                   "q32", "q33", "q34", "q41", "q42", "q43")

        for query in queries:
            with self.subTest(query=query):
                source = (ssb / f"{query}.cu").read_text()
                self.assertEqual(source.count(f'printQueryTimingCsv("{query}", total);'), 1)
                self.assertNotIn("cudaEventElapsedTime(&milliseconds", source)
                self.assertIn("chrono::steady_clock::time_point", source)

        helper = (ssb / "gpu_utils.h").read_text()
        self.assertIn(
            'query_type,query_runtime_including_demand_migration_ms,',
            helper,
        )
        self.assertIn('explicit_prefetch_advise_runtime_ms,optimization_plus_query_runtime_ms',
                      helper)
        self.assertIn("query_time_ms + prefetch_advise_time_ms", helper)
        self.assertIn("std::chrono::duration<double, std::milli>", helper)
        self.assertIn("cudaMemPrefetchAsync", helper)
        self.assertIn("cudaDeviceSynchronize", helper)

    def test_all_queries_support_opt_in_step_profiling(self):
        ssb = Path(__file__).parents[1] / "crystal/src/ssb"
        queries = ("q11", "q12", "q13", "q21", "q22", "q23", "q31",
                   "q32", "q33", "q34", "q41", "q42", "q43")

        for query in queries:
            with self.subTest(query=query):
                source = (ssb / f"{query}.cu").read_text()
                self.assertIn('CheckCmdLineFlag("profile")', source)
                self.assertEqual(source.count("beginQueryProfileTrial(t);"), 1)
                self.assertIn("profiler.setQueryRows(", source)
                self.assertEqual(len(re.findall(r'beginCudaStep\(\s*"kernel"', source)),
                                 source.count("<<<"))

        profile = (ssb / "query_profile.h").read_text()
        self.assertIn("if (!enabled_) return kDisabledStep;", profile)
        self.assertIn("minimum_logical_reads", profile)
        self.assertIn("queries_per_s", profile)
        self.assertIn('std::getenv("CRYSTAL_PROFILE")', profile)

        helper = (ssb / "gpu_utils.h").read_text()
        self.assertIn('profile_column + ":prefetch"', helper)
        self.assertIn("prefetch_bytes", helper)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="bench tests ")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bench = self.root / "benchmark"
        self.runner = self.bench / "scripts/run_bench.sh"
        self.runner.parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).with_name("prepare_crystal.py"), self.runner.with_name("prepare_crystal.py"))
        shutil.copyfile(Path(__file__).with_name("run_bench.sh"), self.runner)
        self.out = self.root / "results with spaces"
        self.bin = self.root / "bin"
        self.bin.mkdir()
        self.env = {**os.environ, "PATH": f"{self.bin}:{os.environ['PATH']}"}
        for key in ("BENCHMARKS", "GB_SIZES", "VARIANTS", "FEATURE_CONFIGS", "BENCH_BIN",
                    "LLAMA_VARIANTS", "LLAMA_MODELS", "NVCC", "KEEP_GOING"):
            self.env.pop(key, None)
        self.write("UVM_benchmark_Extended/scripts/run_uvm_benchmarks.sh", '''
while (($#)); do
  case "$1" in
    --out-dir) out=$2 ;; --benchmarks) bench=$2 ;; --feature-configs) variant=$2 ;;
  esac
  shift 2
done
mkdir -p "$out"
printf 'benchmark\\tconfig\\tsize\\trepeat\\tstatus\\tmax_runtime_s\\texit_code\\tlog\\n' > "$out/summary.tsv"
printf '%s\\t%s\\t1\\t1\\t%s\\t0\\t0\\tlog\\n' "$bench" "$variant" "${UVM_STATUS:-ok}" >> "$out/summary.tsv"
exit 0
''')
        self.write("EMOGI/run_bfs.sh", 'echo "BFS $*"; exit "${BFS_EXIT:-0}"\n')
        sort = self.bench / "final-project-bitonic-sorting"
        (sort / "include").mkdir(parents=True)
        self.write("final-project-bitonic-sorting/src/gpu/hybrid_gpu.cu", "#define PREF\n#define ADVISE\n// body\n")
        self.write("final-project-bitonic-sorting/Makefile", "# fake\n")
        for variant in ("TBN", "memAdvise", "Prefetch", "memAdvisePrefetch"):
            self.write(f"final-project-bitonic-sorting/src/tests/access_paterns/scattered_access/{variant}/thrust_baseline.cu",
                       "int main() { unsigned long sz = 8; sz = (size_t)sz/(size_t)8; return sz * sizeof(uint32_t); }\n")
        self.write("llama.cpp/build/bin/llama-bench", '''
printf '{"managed":"%s","pref":"%s","advise":"%s"}\\n' "${GGML_CUDA_ENABLE_UNIFIED_MEMORY:-}" "${GGML_CUDA_MANAGED_PREFETCH:-}" "${GGML_CUDA_MANAGED_ADVISE:-}"
echo "llama stderr" >&2
exit "${LLAMA_EXIT:-0}"
''')
        self.tool("cmake", 'echo unexpected llama build >&2; exit 99\n')
        self.tool("make", '''
if [[ ${BUILD_EXIT:-0} != 0 ]]; then exit "$BUILD_EXIT"; fi
if grep -E '^#define (PREF|ADVISE)' src/gpu/hybrid_gpu.cu; then exit 9; fi
echo "FLAGS=$NVCC_APPEND_FLAGS"
printf '#!/usr/bin/env bash\\necho "sort $*"\\n' > sort
chmod +x sort
''')
        self.tool("nvcc", '''
if [[ ${BUILD_EXIT:-0} != 0 ]]; then exit "$BUILD_EXIT"; fi
while (($#)); do
  if [[ $1 = *.cu ]]; then source=$1; fi
  if [[ $1 = -o ]]; then binary=$2; fi
  shift
done
if ! grep -q '(size_t)8' "$source"; then exit 8; fi
if ! grep -q 'sizeof(uint32_t) \\* 2' "$source"; then exit 8; fi
printf '#!/usr/bin/env bash\\necho "thrust $*"\\n' > "$binary"
chmod +x "$binary"
''')

    def write(self, name, body):
        path = self.bench / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)

    def tool(self, name, body):
        path = self.bin / name
        path.write_text("#!/usr/bin/env bash\n" + body)
        path.chmod(0o755)

    def run_bench(self, *args):
        return subprocess.run(
            ["bash", str(self.runner), "--out-dir", str(self.out), "--repeats", "1",
             "--max-runtime", "0", *args], cwd=self.root, env=self.env,
            text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        )

    def rows(self):
        with (self.out / "summary.tsv").open() as f:
            return list(csv.DictReader(f, delimiter="\t"))

    def test_all_backends_and_variant_mappings(self):
        result = self.run_bench("--benchmarks", "cnn,kmeans,pathfinder,gramschm,bitonic_sort,thrust_sort,emogi,llama-bench", "--sizes", "1GiB,2GB", "--variants", "all",
                                "--llama-models", "test/model:Q4")
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = self.rows()
        self.assertEqual(len(rows), 7 * 2 * 4 + 4)
        self.assertEqual({r["status"] for r in rows}, {"ok"})
        self.assertIn("--variants pref_advise", result.stdout)
        self.assertIn("thrust_sort_both_run1/thrust_baseline.cu", result.stdout)
        self.assertIn("-DADVISE", result.stdout)
        self.assertIn("LDFLAGS=", result.stdout)
        self.assertNotIn("cmake", result.stdout)
        self.assertIn("00049_emogi_none_run1", result.stdout)
        original = self.bench / "final-project-bitonic-sorting/src/gpu/hybrid_gpu.cu"
        self.assertIn("#define PREF", original.read_text())
        thrust_copy = self.out / "00048_thrust_sort_both_run1/thrust_baseline.cu"
        thrust_text = thrust_copy.read_text()
        self.assertIn("(size_t)8", thrust_text)
        self.assertIn("sizeof(uint32_t) * 2", thrust_text)

    def test_child_success_with_failed_summary_is_failure(self):
        self.env["UVM_STATUS"] = "compile_failed"
        result = self.run_bench("--benchmarks", "cnn,emogi", "--variants", "none", "--keep-going")
        self.assertEqual(result.returncode, 1)
        self.assertEqual([r["status"] for r in self.rows()], ["compile_failed", "ok"])

    def test_fail_fast(self):
        self.env["BFS_EXIT"] = "7"
        result = self.run_bench("--benchmarks", "emogi,cnn", "--variants", "none")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(len(self.rows()), 1)
        self.assertEqual(self.rows()[0]["exit_code"], "7")

    def test_build_failure_does_not_execute_binary(self):
        self.env["BUILD_EXIT"] = "3"
        result = self.run_bench("--benchmarks", "thrust_sort,bitonic_sort,llama-bench",
                                "--variants", "none", "--keep-going")
        self.assertEqual(result.returncode, 1)
        self.assertEqual([r["status"] for r in self.rows()], ["compile_failed"] * 2 + ["ok"] * 20)

    def test_llama_environment_isolation_and_json_output(self):
        self.env.update(GGML_CUDA_ENABLE_UNIFIED_MEMORY="1",
                        GGML_CUDA_MANAGED_PREFETCH="1", GGML_CUDA_MANAGED_ADVISE="1")
        result = self.run_bench("--benchmarks", "llama-bench", "--llama-variants", "default,advise",
                                "--llama-models", "test/model:Q4", "--repeats", "2",
                                "--llama-bin", str(self.bench / "llama.cpp/build/bin/llama-bench"))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(self.rows()), 4)
        for row in self.rows():
            data = Path(row["log"]).with_name("result.jsonl").read_text()
            self.assertNotIn("llama stderr", data)
            self.assertIn('"pref":""', data)
            if row["variant"] == "default":
                self.assertIn('"managed":""', data)
            else:
                self.assertIn('"advise":"1"', data)

    def test_emogi_real_generator_and_space_check(self):
        source = Path(__file__).resolve().parents[1] / "EMOGI"
        for name in ("run_bfs.sh", "generator.cpp"):
            shutil.copyfile(source / name, self.bench / "EMOGI" / name)
        command = ["bash", str(self.bench / "EMOGI/run_bfs.sh"),
                   "--sizes", "0.00001", "--variants", "none",
                   "--work-dir", str(self.root)]
        result = subprocess.run(command, cwd=self.root, env=self.env,
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("Graph Generation Complete!", result.stdout)
        self.assertIn("Run complete", result.stdout)
        self.tool("df", "printf 'Filesystem 1024-blocks Used Available Capacity Mounted\\nmock 1 1 0 100%% /\\n'\n")
        result = subprocess.run(command, cwd=self.root, env=self.env,
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Choose --work-dir on a larger filesystem", result.stdout)
        self.assertNotIn("Step 1", result.stdout)

    def test_timeout_propagates_failure(self):
        # Fake timeout tests wrapper/status plumbing without sleeping or CUDA.
        self.tool("timeout", 'exit 124\n')
        result = self.run_bench("--benchmarks", "emogi", "--variants", "none", "--max-runtime", "1")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.rows()[0]["status"], "timeout_or_killed")

    def test_dry_run_has_no_side_effects(self):
        result = self.run_bench("--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(self.out.exists())
        self.assertEqual(result.stdout.count("status=planned"), 52)

    def test_uvm_module_config_matrix_dry_run(self):
        result = self.run_bench("--benchmarks", "cnn,emogi", "--variants", "none", "--sizes", "1",
                                "--uvm-prefetch-chunk-mb", "32,64,128",
                                "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("status=planned"), 6)
        self.assertIn("[cnn][none_chunk32mb]", result.stdout)
        self.assertIn("[cnn][none_chunk64mb]", result.stdout)
        self.assertIn("[cnn][none_chunk128mb]", result.stdout)
        self.assertIn("[emogi][none_chunk32mb]", result.stdout)
        self.assertIn("[emogi][none_chunk64mb]", result.stdout)
        self.assertIn("[emogi][none_chunk128mb]", result.stdout)
        self.assertIn("load_optimized_eviction_module.sh uvm_cpu_preferred_prefetch_chunk_mb=32", result.stdout)
        self.assertIn("uvm_cpu_preferred_prefetch_chunk_mb=128", result.stdout)

    def test_all_benchmarks_use_uvm_module_config_names(self):
        result = self.run_bench("--benchmarks", "bitonic_sort,thrust_sort,emogi,crystal",
                                "--variants", "none",
                                "--sizes", "1",
                                "--crystal-queries", "q11",
                                "--uvm-module-configs", "fast:threshold=8;slow:threshold=64",
                                "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("status=planned"), 8)
        for bench in ("bitonic_sort", "thrust_sort", "emogi", "crystal"):
            self.assertIn(f"[{bench}][none_fast]", result.stdout)
            self.assertIn(f"[{bench}][none_slow]", result.stdout)
        self.assertIn("bitonic_sort_none_fast_run1", result.stdout)
        self.assertIn("thrust_sort_none_slow_run1", result.stdout)
        self.assertIn("emogi_none_fast_run1", result.stdout)
        self.assertIn("crystal_none_slow_run1", result.stdout)

    def test_llama_uses_uvm_module_config_names(self):
        result = self.run_bench("--benchmarks", "llama-bench",
                                "--llama-variants", "managed",
                                "--llama-models", "test/model:Q4",
                                "--uvm-threshold", "16,32",
                                "--uvm-prefetch-chunk-mb", "64",
                                "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("status=planned"), 2)
        self.assertIn("[llama-bench][managed_threshold16_chunk64mb]", result.stdout)
        self.assertIn("[llama-bench][managed_threshold32_chunk64mb]", result.stdout)
        self.assertIn("llama-bench_managed_threshold16_chunk64mb_run1/result.jsonl", result.stdout)
        self.assertIn("llama-bench_managed_threshold32_chunk64mb_run1/result.jsonl", result.stdout)
        self.assertIn("load_optimized_eviction_module.sh uvm_perf_access_counter_threshold=16", result.stdout)
        self.assertIn("uvm_cpu_preferred_prefetch_chunk_mb=64", result.stdout)

    def test_llama_uses_explicit_uvm_module_config_names(self):
        result = self.run_bench("--benchmarks", "llama-bench",
                                "--llama-variants", "all",
                                "--llama-models", "test/model:Q4",
                                "--uvm-module-configs", "fast:threshold=8,prefetch_chunk_mb=32;slow:threshold=64,prefetch_chunk_mb=128",
                                "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("[llama-bench][all_fast]", result.stdout)
        self.assertIn("[llama-bench][all_slow]", result.stdout)
        self.assertIn("llama-bench_all_fast_run1/result.jsonl", result.stdout)
        self.assertIn("llama-bench_all_slow_run1/result.jsonl", result.stdout)

    def test_invalid_inputs_fail_before_output(self):
        for args in [("--sizes", "0"), ("--sizes", "1,,2"), ("--variants", "oops"),
                     ("--repeats", "0"), ("--benchmarks", "oops"), ("--sizes",),
                     ("--variants", "all,none"), ("--llama-variants", "oops")]:
            with self.subTest(args=args):
                result = self.run_bench(*args)
                self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
                self.assertFalse(self.out.exists())

    def test_crystal_dry_run(self):
        result = self.run_bench("--benchmarks", "crystal", "--sizes", "2,4",
                                "--variants", "none,both", "--crystal-queries", "q11,q43", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("status=planned"), 4)
        self.assertIn("prepare_crystal.py", result.stdout)
        self.assertIn("bin/ssb/q43", result.stdout)
        self.assertFalse(self.out.exists())

    def test_crystal_profile_is_forwarded(self):
        result = self.run_bench("--benchmarks", "crystal", "--sizes", "2",
                                "--variants", "pref", "--crystal-queries", "q11",
                                "--crystal-profile", "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("./bin/ssb/q11 --t=1 --profile", result.stdout)

    def test_crystal_exact_scale_factor_dry_run(self):
        result = self.run_bench("--benchmarks", "crystal,emogi", "--sizes", "2",
                                "--crystal-scale-factors", "150,200",
                                "--variants", "none", "--crystal-queries", "q11",
                                "--dry-run")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.count("status=planned"), 3)
        self.assertIn("[crystal][none] size/model=sf150", result.stdout)
        self.assertIn("[crystal][none] size/model=sf200", result.stdout)
        self.assertIn("--cache", result.stdout)
        self.assertIn("crystal_data/sf150", result.stdout)
        self.assertIn("--scale-factor 150", result.stdout)
        self.assertIn("[emogi][none] size/model=2", result.stdout)

    def test_crystal_generation_failure(self):
        result = self.run_bench("--benchmarks", "crystal", "--variants", "none", "--keep-going")
        self.assertEqual(result.returncode, 1)
        self.assertEqual(self.rows()[0]["status"], "data_failed")

    def test_existing_results_are_preserved(self):
        self.out.mkdir()
        sentinel = self.out / "summary.tsv"
        sentinel.write_text("previous results")
        result = self.run_bench("--benchmarks", "emogi", "--variants", "none")
        self.assertEqual(result.returncode, 2)
        self.assertEqual(sentinel.read_text(), "previous results")


if __name__ == "__main__":
    unittest.main()
