"""Write a Markdown report from the two CWT-LEAD experiments' metrics files."""

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev


DATASETS = ("MSU-SZ", "RepOD-SZ", "Racz-SZ", "ADFTD-RS",
            "ADFTD-PS", "MDD-Mumtaz", "APAVA")
MODELS = ("cwt_linear_lead", "cwt_reference_lead")
METRICS = ("auroc", "balanced_accuracy", "macro_f1")
RUNS = tuple((seed, fold) for seed in range(41, 46) for fold in range(5))


@dataclass(frozen=True)
class RunResult:
    scores: tuple
    best_epoch: int | None
    test_subjects: int | None


def read_results(root):
    results = {}
    errors = []
    for dataset in DATASETS:
        for model in MODELS:
            runs = results[dataset, model] = {}
            for seed, fold in RUNS:
                path = root / dataset / model / f"seed{seed}_fold{fold}" / "metrics.json"
                try:
                    record = json.loads(path.read_text(encoding="utf-8-sig"))
                    expected = {"dataset": dataset, "model": model, "seed": seed, "fold": fold}
                    if any(record[key] != value for key, value in expected.items()):
                        raise ValueError("指标文件与目录中的实验信息不一致")
                    scores = tuple(float(record["test"][key]) for key in METRICS)
                    if any(not math.isfinite(score) or not 0 <= score <= 1 for score in scores):
                        raise ValueError("测试指标超出 0–1 或不是有限值")
                    subjects = record.get("subjects", {}).get("test")
                    result = RunResult(scores, record.get("best_epoch"),
                                       len(subjects) if isinstance(subjects, list) else None)
                except FileNotFoundError:
                    continue
                except (OSError, ValueError, KeyError, TypeError) as error:
                    errors.append((path.relative_to(root), str(error)))
                    continue
                runs[seed, fold] = result
    return results, errors


def metric_summary(values, paired=False):
    if not values:
        return "—"
    average = 100 * mean(values)
    average_text = f"{average:+.2f}" if paired else f"{average:.2f}%"
    if len(values) == 1:
        return average_text
    spread = 100 * stdev(values)
    return f"{average_text} ± {spread:.2f}" if paired else f"{average_text} ± {spread:.2f}%"


def make_report(results, errors, details=False):
    finished = sum(map(len, results.values()))
    expected = len(DATASETS) * len(MODELS) * len(RUNS)
    report = [
        "# CWT-LEADv2 健康参考记忆实验结果",
        "",
        f"已读取 **{finished}/{expected}** 次有效测试结果。",
        "",
        "线性版为 `cwt_linear_lead`，记忆版为 `cwt_reference_lead`。",
        "同一模型的汇总使用该模型已完成的折。配对对比只使用两组都已完成的相同 seed 和 fold。",
        "表中 ± 后为跨运行的样本标准差。单次结果只显示该次测量。",
        "",
        "## 各模型测试结果",
        "",
        "| 数据集 | 模型 | 完成数 | AUROC | 平衡准确率 | Macro-F1 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        for model, label in zip(MODELS, ("线性版", "记忆版")):
            runs = results[dataset, model]
            summaries = [metric_summary([run.scores[i] for run in runs.values()]) for i in range(len(METRICS))]
            report.append(f"| {dataset} | {label} | {len(runs)}/{len(RUNS)} | " + " | ".join(summaries) + " |")

    report.extend([
        "",
        "## 配对差值（记忆版减线性版，单位为百分点）",
        "",
        "| 数据集 | 配对数 | Δ AUROC | Δ 平衡准确率 | Δ Macro-F1 |",
        "|---|---:|---:|---:|---:|",
    ])
    for dataset in DATASETS:
        linear, memory = (results[dataset, model] for model in MODELS)
        shared = sorted(linear.keys() & memory.keys())
        deltas = [metric_summary([memory[key].scores[i] - linear[key].scores[i] for key in shared], paired=True)
                  for i in range(len(METRICS))]
        report.append(f"| {dataset} | {len(shared)}/{len(RUNS)} | " + " | ".join(deltas) + " |")

    if details:
        report.extend(["", "## 逐折测试明细", "",
                       "每组数值按 AUROC / 平衡准确率 / Macro-F1 的顺序排列。差值以百分点表示。"])
        for dataset in DATASETS:
            linear, memory = (results[dataset, model] for model in MODELS)
            report.extend(["", f"### {dataset}", "",
                           "| Seed | Fold | 测试人数（线性 / 记忆） | 最佳轮次（线性 / 记忆） | 线性版三项指标 | 记忆版三项指标 | 记忆版减线性版 |",
                           "|---:|---:|---|---|---|---|---|"])
            for seed, fold in sorted(linear.keys() | memory.keys()):
                first, second = linear.get((seed, fold)), memory.get((seed, fold))
                pair = (first, second)
                counts = " / ".join(str(run.test_subjects) if run and run.test_subjects is not None else "—"
                                    for run in pair)
                epochs = " / ".join(str(run.best_epoch) if run and run.best_epoch is not None else "—"
                                    for run in pair)
                scores = [" / ".join(f"{100 * value:.4f}%" for value in run.scores) if run else "—"
                          for run in pair]
                delta = (" / ".join(f"{100 * (b - a):+.4f}" for a, b in zip(first.scores, second.scores))
                         if first and second else "—")
                report.append(f"| {seed} | {fold} | {counts} | {epochs} | {scores[0]} | {scores[1]} | {delta} |")
            if not (linear or memory):
                report.append("| — | — | — | — | — | — | — |")

    if errors:
        report.extend(["", "## 未纳入统计的指标文件", ""])
        for path, reason in errors:
            report.append(f"- `{path.as_posix()}`：{' '.join(reason.split())}")
    return "\n".join(report) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=Path("output_Test/cwt_memory_comparison_bs128"))
    parser.add_argument("--output", type=Path, default=Path("output_Test/cwt_memory_report.md"))
    parser.add_argument("--details", action="store_true", help="附上每个 seed 和 fold 的测试明细。")
    args = parser.parse_args()
    if not args.results_root.is_dir():
        parser.error(f"找不到实验结果目录：{args.results_root}")
    results, errors = read_results(args.results_root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(make_report(results, errors, args.details), encoding="utf-8")
    print(f"已生成 {args.output}，包含 {sum(map(len, results.values()))} 次有效运行。")
    if errors:
        print(f"有 {len(errors)} 个文件暂未纳入统计，详见文档末尾。")


if __name__ == "__main__":
    main()
