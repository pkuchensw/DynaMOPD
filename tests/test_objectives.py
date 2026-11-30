"""CPU checks for sampled objectives and their optional rollout correction."""
import importlib.util
import math
from pathlib import Path
import sys
import unittest


if "DynaMOPD" not in sys.modules:
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location(
        "DynaMOPD", root / "__init__.py", submodule_search_locations=[str(root)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["DynaMOPD"] = package
    spec.loader.exec_module(package)

from DynaMOPD.algorithms import TokenBatch
from DynaMOPD.algorithms.logp_error import LOGP_ERROR_BINS, count_logp_errors, sum_logp_error_histograms
from DynaMOPD.algorithms.sampled import OnPolicyK1, SampledReverseKL

try:
    import torch
except ModuleNotFoundError:
    torch = None


class ObjectiveOptionTests(unittest.TestCase):
    def test_rollout_importance_cap_requires_a_positive_finite_number(self):
        for objective in (OnPolicyK1, SampledReverseKL):
            for cap in (False, 0, -1, "1", float("inf"), float("nan"), 1e300):
                with self.subTest(objective=objective.__name__, cap=cap):
                    with self.assertRaisesRegex(ValueError, "rollout_is_cap"):
                        objective({"rollout_is_cap": cap})

    def test_merge_logp_error_counts_across_workers(self):
        empty = sum_logp_error_histograms(())
        self.assertEqual(empty, [0] * (len(LOGP_ERROR_BINS) + 1))
        left = [1, 1, 0, 3, 0, 0, 0, 2]
        right = [0, 2, 0, 0, 0, 4, 1, 0]
        self.assertEqual(sum_logp_error_histograms([empty, left, right]), [1, 3, 0, 3, 0, 4, 1, 2])


@unittest.skipIf(torch is None, "PyTorch is required for CPU autograd tests")
class SampledObjectiveTests(unittest.TestCase):
    def test_k1_matches_clipped_loss_and_gradient_at_the_round_policy(self):
        from DynaMOPD.algorithms.token_losses import clipped_k1

        logits = torch.tensor([[1.0, 0.0], [0.0, 1.0]], requires_grad=True)
        old = logits.detach().log_softmax(-1)[:, 0]
        teacher = torch.tensor([-0.8, -0.6])
        rollout = old - 0.5

        legacy = clipped_k1(logits.log_softmax(-1)[:, 0], old, teacher)
        objective = OnPolicyK1({})
        self.assertFalse(objective.recompute_old)
        actual = objective.token_loss(TokenBatch(logits.log_softmax(-1)[:, 0], rollout, teacher, {}))

        torch.testing.assert_close(actual, legacy, rtol=0, atol=0)
        legacy_gradient, = torch.autograd.grad(legacy.sum(), logits)
        actual_gradient, = torch.autograd.grad(actual.sum(), logits)
        torch.testing.assert_close(actual_gradient, legacy_gradient, rtol=0, atol=0)

    def test_default_reverse_kl_retains_the_rollout_advantage(self):
        student = torch.tensor([-3.0], requires_grad=True)
        rollout = torch.tensor([-4.0])
        teacher = torch.tensor([-2.0])
        loss = SampledReverseKL({}).loss_sum(TokenBatch(student, rollout, teacher, {}))
        gradient, = torch.autograd.grad(loss, student)
        torch.testing.assert_close(loss, torch.tensor(6.0))
        torch.testing.assert_close(gradient, torch.tensor([-2.0]))

    def test_rollout_importance_sampling_caps_weights_and_detaches_them(self):
        student = torch.tensor([-3.0, -3.0, -3.0], requires_grad=True)
        rollout = torch.tensor([-5.0, -3.0, -2.0], requires_grad=True)
        teacher = torch.tensor([-1.0, -4.0, -1.0], requires_grad=True)
        batch = TokenBatch(student, rollout, teacher, {})
        expected = (student.detach() - teacher.detach()) * torch.tensor([1.5, 1, math.exp(-1)])

        for algorithm in (OnPolicyK1, SampledReverseKL):
            with self.subTest(algorithm=algorithm.__name__):
                terms = algorithm({"rollout_is_cap": 1.5}).token_loss(batch)
                grad_student, grad_rollout, grad_teacher = torch.autograd.grad(
                    terms.sum(), (student, rollout, teacher), allow_unused=True
                )
                torch.testing.assert_close(grad_student, expected)
                expected_terms = expected if algorithm is OnPolicyK1 else student.detach() * expected
                torch.testing.assert_close(terms, expected_terms)
                self.assertIsNone(grad_rollout)
                self.assertIsNone(grad_teacher)

    def test_logp_histogram_counts_bounds_and_overflow_once(self):
        errors = torch.tensor([0.0, *LOGP_ERROR_BINS, 1.001, 2.0])
        counts = count_logp_errors(errors)
        self.assertEqual(counts, [2, 1, 1, 1, 1, 1, 1, 2])
        self.assertEqual(sum(counts), errors.numel())
