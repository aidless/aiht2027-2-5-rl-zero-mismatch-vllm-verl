"""跑 CPU 小算子数值对齐用例集，结果写 results/demo.json。

跑法（仓库根目录）：
    python3 scripts/run_demo.py

输出 demo.json 含逐用例差值、按 max_abs_diff 排序、初判类别与
「容差未预注册」标注（verdict.status=NOT_JUDGED、passed=null）。

torch 缺失时的扩展路径（见 src/op_alignment.py 模块docstring 与
run_case_torch）：同一 OpCase 接口下，把 impl_a/impl_b 换成 torch
CPU 双实现（manual_seed + use_deterministic_algorithms(True) 的
eager 参考路径 vs 分块/编译变形路径），输入经 from_numpy 转换、
输出经 detach().numpy() 转回后复用同一套指标/初判/判定函数；
本脚本不安装 torch，未装时只在报告里记 torch_available=false。
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from op_alignment import (  # noqa: E402
    NOT_JUDGED,
    default_cases,
    rank_results,
    run_cases,
    torch_available,
)


def build_report() -> dict:
    cases = default_cases()
    results = run_cases(cases)  # 不传容差 = 未预注册口径
    ranked = rank_results(results)
    return {
        "topic": "2.5 CPU 小算子数值对齐用例集（numpy 双实现演示）",
        "torch_available": torch_available(),
        "torch_extension": (
            "同一 OpCase 接口接 torch 双实现：路径A=torch CPU eager 参考"
            "（manual_seed(seed)+use_deterministic_algorithms(True)），"
            "路径B=torch 变形实现（分块累加/torch.compile/目标推理核）；"
            "输入 generate_inputs() 产出的 numpy 数组经 torch.from_numpy(x.copy()) "
            "转换、输出经 .detach().numpy() 转回，再走同一 compute_metrics/"
            "classify_source/judge。详见 src/op_alignment.py run_case_torch。"
        ),
        "tolerance": {
            "preregistered": False,
            "status": NOT_JUDGED,
            "passed": None,
            "note": (
                "容差未预注册：仅报告差量级，不下通过/不通过结论；"
                "多少差算「零」须 Mentor 预注册容差后才判通过/不通过。"
            ),
        },
        "n_cases": len(ranked),
        "ranked_by_max_abs_diff": [r.to_dict() for r in ranked],
        "categories_summary": {
            cat: sum(1 for r in ranked if r.category == cat)
            for cat in ("一致", "累加顺序敏感", "精度敏感")
        },
    }


def main() -> int:
    out = REPO_ROOT / "results" / "demo.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = build_report()
    out.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {out}")
    print(f"torch_available={report['torch_available']} "
          f"n_cases={report['n_cases']} tolerance={report['tolerance']['status']} "
          f"categories={report['categories_summary']}")
    for row in report["ranked_by_max_abs_diff"]:
        print(
            f"{row['name']:32s} max={row['max_abs_diff']:.3e} "
            f"mean={row['mean_abs_diff']:.3e} rel={row['max_rel_diff']:.3e} "
            f"cat={row['category']} idx={row['index_match_rate']} "
            f"verdict={row['verdict']['status']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
