"""One-shot post-sampling finalize: given the raw high-k base part CSV, build
every gate artifact in results/real/.

  1. copy the part CSV -> samples_fu1.csv (schema already final; eval_order kept)
  2. write samples_fu1.csv.md sidecar (REPRO_CONTRACT)
  3. run the analysis -> analysis_summary.txt + derived CSVs + sidecars
  4. run the figures -> 5 PNGs + CSV/md sidecars
  5. touch RUN_COMPLETE

Usage: python3 finalize_fu1.py <part_csv> <data_dir>
"""
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PROJECT_ROOT = HERE.parents[2]


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(PROJECT_ROOT)).decode().strip()
    except Exception:
        return "unknown"


def main(part_csv, data_dir):
    part_csv, data_dir = Path(part_csv), Path(data_dir)
    samples = data_dir / "samples_fu1.csv"
    shutil.copyfile(part_csv, samples)
    n_rows = sum(1 for _ in open(samples)) - 1

    sidecar = data_dir / "samples_fu1.csv.md"
    sidecar.write_text(
        "# samples_fu1.csv — sidecar (REPRO_CONTRACT)\n\n"
        "Generated-By: eval/sample_base_highk.py\n"
        "Command: python3 eval/sample_base_highk.py --k 1024 "
        "--micro-batch <mb> --out results/fu1/samples_fu1_base.part.csv\n"
        f"Git-Commit: {git_commit()}\n"
        "Seeds: base_seed 1000; per-MICRO-BATCH generation seed = "
        "crc32(base_seed|fu1|base|problem_id|micro_batch_idx) recorded on every "
        "row of the micro-batch; torch.manual_seed(seed) before each batched "
        "generate (same mechanism as the parent eval_runner; only the batch "
        "shape differs, batching i.i.d. samples of one problem to saturate the "
        "GPU)\n"
        "Source-Data: model Qwen/Qwen2.5-1.5B-Instruct (base, no adapter); "
        "problems from results/fu1/eval_slice_fu1.csv (6 RL-only targets + 20 "
        "positive + 13 negative controls, all from the parent's held-out "
        "MATH-500 slice); decoding T=0.6 top_p=0.95 max_new_tokens=1024 for all "
        "samples (Yue et al. 2504.13837 convention); task math_boxed "
        "(eval/task_math_boxed.py, same extractor/verifier as the parent); "
        "backend transformers+bf16 on one consumer GPU; k=1024 base samples per "
        "problem\n"
        "Analysis-Command: cd <this dir> && python3 recompute.py | diff - "
        "analysis_summary.txt   (empty diff = reproduced)\n"
        "Columns:\n"
        "- problem_id: matches eval_slice_fu1.csv problem_id (string)\n"
        "- arm: always base\n"
        "- sample_idx: 0-based sample index within (problem, arm), 0..1023\n"
        "- seed: per-micro-batch generation seed for this row\n"
        "- eval_order: 0-based global generation-order index, unique in this file\n"
        "- correct: 1 if the boxed answer is Hendrycks-equivalent to gold, else 0\n"
        "- n_tokens_out: completion tokens generated for this sample\n"
        "- answer: normalized predicted boxed answer (empty when unparseable)\n",
        encoding="utf-8")

    from fu1_analysis import build_summary, compute_all, write_outputs
    res = compute_all(data_dir)
    write_outputs(data_dir, res)
    (data_dir / "analysis_summary.txt").write_text(build_summary(res),
                                                   encoding="utf-8")

    import figures_fu1
    figures_fu1.main(data_dir)

    (data_dir / "RUN_COMPLETE").write_text("", encoding="utf-8")
    print(f"finalized: {n_rows} sample rows -> analysis_summary.txt, "
          f"derived CSVs, 5 figures, RUN_COMPLETE in {data_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
