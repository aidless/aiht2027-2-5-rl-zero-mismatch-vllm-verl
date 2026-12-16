"""CPU 小算子数值对齐框架的单元测试（numpy + 标准库 unittest）。

跑法（仓库根目录）：python3 -m unittest discover -s tests -v
覆盖：同种子确定性、初判规则（累加顺序/精度敏感与一致对照）、
softmax 大输入数值稳定性、容差未配置不误报通过、torch 缺失如实抛错。
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from op_alignment import (  # noqa: E402
    CATEGORY_ACCUM_ORDER,
    CATEGORY_CONSISTENT,
    CATEGORY_PRECISION,
    evaluate_case,
    generate_inputs,
    judge,
    default_cases,
    run_cases,
    run_case_torch,
    softmax_seq,
    softmax_stable,
    ToleranceConfig,
    torch_available,
)


def case_by_name(name: str):
    return next(c for c in default_cases() if c.name == name)


class TestDeterminism(unittest.TestCase):
    def test_same_seed_twice_same_result(self) -> None:
        for name in ("layernorm_accum_order", "matmul_blocked_order",
                     "topk_precision_flip", "rowsum_pairwise_vs_seq"):
            case = case_by_name(name)
            r1 = evaluate_case(case)
            r2 = evaluate_case(case)
            self.assertEqual(r1.max_abs_diff, r2.max_abs_diff, f"{name} max diff 不确定")
            self.assertEqual(r1.mean_abs_diff, r2.mean_abs_diff, f"{name} mean diff 不确定")
            self.assertEqual(r1.index_match_rate, r2.index_match_rate, f"{name} idx 不确定")

    def test_generate_inputs_same_seed_identical(self) -> None:
        case = case_by_name("matmul_blocked_order")
        a1, b1 = generate_inputs(case)
        a2, b2 = generate_inputs(case)
        self.assertTrue(np.array_equal(a1, a2), "同种子输入 A 应逐位一致")
        self.assertTrue(np.array_equal(b1, b2), "同种子输入 B 应逐位一致")


class TestClassifyRules(unittest.TestCase):
    def test_accumulation_order_flagged(self) -> None:
        r = evaluate_case(case_by_name("layernorm_accum_order"))
        self.assertGreater(r.max_abs_diff, 0.0, "顺序累加应产生非零差")
        self.assertEqual(r.category, CATEGORY_ACCUM_ORDER,
                         f"顺序差异应判累加顺序敏感，实际 {r.category}")
        r2 = evaluate_case(case_by_name("matmul_blocked_order"))
        self.assertGreater(r2.max_abs_diff, 0.0, "分块累加应产生非零差")
        self.assertEqual(r2.category, CATEGORY_ACCUM_ORDER,
                         f"分块差异应判累加顺序敏感，实际 {r2.category}")

    def test_precision_flagged(self) -> None:
        r = evaluate_case(case_by_name("layernorm_precision"))
        self.assertGreater(r.max_abs_diff, 0.0, "f32 vs f64 累加应产生非零差")
        self.assertEqual(r.category, CATEGORY_PRECISION,
                         f"精度差异应判精度敏感，实际 {r.category}")

    def test_identical_control_consistent(self) -> None:
        r = evaluate_case(case_by_name("layernorm_identical_control"))
        self.assertEqual(r.max_abs_diff, 0.0)
        self.assertEqual(r.category, CATEGORY_CONSISTENT)

    def test_topk_consistent_and_flip(self) -> None:
        ok = evaluate_case(case_by_name("topk_consistent"))
        self.assertEqual(ok.category, CATEGORY_CONSISTENT)
        self.assertEqual(ok.index_match_rate, 1.0)
        flip = evaluate_case(case_by_name("topk_precision_flip"))
        self.assertEqual(flip.category, CATEGORY_PRECISION,
                         f"近并列翻转应判精度敏感，实际 {flip.category}")
        self.assertEqual(flip.index_match_rate, 0.0,
                         "f32 并列后 tie-break 应使 top1 全部翻转")


class TestSoftmaxStability(unittest.TestCase):
    def test_large_inputs_no_overflow(self) -> None:
        x = np.array([[1000.0, 1001.0, 1002.0], [-1000.0, -999.0, -998.0]],
                     dtype=np.float32)
        for fn in (softmax_stable, softmax_seq):
            out = fn(x)
            self.assertTrue(np.all(np.isfinite(out)), f"{fn.__name__} 大输入应有限")
            self.assertTrue(np.allclose(np.sum(out, axis=1), 1.0, atol=1e-6),
                            f"{fn.__name__} 每行应归一到 1")


class TestToleranceJudge(unittest.TestCase):
    def test_unconfigured_never_passes(self) -> None:
        # 即便差为零，未配置容差也不报通过
        r = evaluate_case(case_by_name("layernorm_identical_control"))
        for tol in (None, ToleranceConfig()):
            v = judge(r, tol)
            self.assertIsNone(v["passed"], f"未配置容差不应报通过: {v}")
            self.assertEqual(v["status"], "NOT_JUDGED")

    def test_default_run_all_not_judged(self) -> None:
        for r in run_cases(default_cases()):
            self.assertIsNone(r.verdict["passed"], f"{r.name} 未预注册不应通过")
            self.assertEqual(r.verdict["status"], "NOT_JUDGED")

    def test_preregistered_tolerance_judges(self) -> None:
        r = evaluate_case(case_by_name("layernorm_identical_control"),
                          ToleranceConfig(max_abs_tol=0.0))
        self.assertTrue(r.verdict["passed"], "零差 + 已注册容差 0 应判通过")
        r2 = evaluate_case(case_by_name("layernorm_accum_order"),
                           ToleranceConfig(max_abs_tol=0.0))
        self.assertFalse(r2.verdict["passed"], "非零差 + 容差 0 应判不通过")


class TestTorchMissing(unittest.TestCase):
    def test_torch_missing_honest(self) -> None:
        if torch_available():
            self.skipTest("本机已装 torch，缺失口径不适用")
        with self.assertRaises(RuntimeError):
            run_case_torch(case_by_name("layernorm_accum_order"))


if __name__ == "__main__":
    unittest.main()
