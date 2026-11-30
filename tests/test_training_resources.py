"""CPU checks for resource estimates shared by the scheduler and executors."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
if "DynaMOPD" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "DynaMOPD", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    package = importlib.util.module_from_spec(spec)
    sys.modules["DynaMOPD"] = package
    spec.loader.exec_module(package)

from DynaMOPD.scheduler.batching import training_waves
from DynaMOPD.scheduler.policy import AdaptivePolicy
from DynaMOPD.scheduler.protocol import Costs, Group, Row
from DynaMOPD.backends.sim_profile import engine_classes
from DynaMOPD.backends.simulation import Simulator
from DynaMOPD.trainer.config import build_job
from DynaMOPD.workers.model import rollout_kv_bytes


class RolloutKVTests(unittest.TestCase):
    def test_job_uses_local_model_metadata_and_falls_back_offline(self):
        recipe = json.loads((ROOT / "configs/minimal-4gpu.json").read_text(encoding="utf-8"))
        recipe.update(student="student", teachers={"math": "teacher"}, kv_bytes_per_token=12288)
        with tempfile.TemporaryDirectory() as directory, patch.dict("os.environ", DYNAMOPD_MODEL_ROOT=directory):
            resolved, *_ = build_job(recipe, simulate=True, replay=None, resume_version=0)
            self.assertEqual(resolved["kv_bytes_per_token"], 12288)
            self.assertNotIn("kv_bytes_per_token_per_rank", resolved)
            checkpoint = Path(directory) / recipe["student"]
            checkpoint.mkdir()
            (checkpoint / "config.json").write_text(json.dumps(dict(
                model_type="qwen2", hidden_size=896, num_attention_heads=14,
                num_hidden_layers=24, num_key_value_heads=2,
            )), encoding="utf-8")
            cfg = dict(recipe, kv_bytes_per_token=57344, inference_tp_size=2)
            resolved, *_ = build_job(cfg, simulate=True, replay=None, resume_version=0)
            self.assertEqual(resolved["kv_bytes_per_token"], 12288)
            self.assertEqual(resolved["kv_bytes_per_token_per_rank"], 6144)
            self.assertEqual(cfg["kv_bytes_per_token"], 57344)

    def test_explicit_head_dim_and_kv_head_replication(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory) / "config.json").write_text(json.dumps(dict(
                model_type="qwen3", hidden_size=2048, num_attention_heads=32,
                num_hidden_layers=28, num_key_value_heads=2, head_dim=128,
            )), encoding="utf-8")
            self.assertEqual(rollout_kv_bytes(directory, 1), (28672, 28672))
            self.assertEqual(rollout_kv_bytes(directory, 2), (28672, 14336))
            self.assertEqual(rollout_kv_bytes(directory, 4), (28672, 14336))

    def test_merge_memory_check_uses_the_busiest_replica_lane(self):
        cfg = dict(group_size=2, inference_tp_size=1, decode_batch=3, quantum=1,
                   kv_bytes_per_token=12288, kv_bytes_per_token_per_rank=12288, memory_margin=0,
                   costs=dict(score_base=0.1, score_token=1, switch=1,
                              decode_step=1, move_base=0.1, prefill_token=0.001))
        rows = [Row(str(i), [1], "teacher", i, 0, i % 2, 20, tokens=[1]) for i in range(3)]
        state = SimpleNamespace(
            version=0, cfg=cfg, cost=Costs(cfg), rows={r.rid: r for r in rows},
            groups=(Group(0, role="rollout"), Group(1, role="rollout", free_bytes=80000)),
            holds={}, rejected_moves={}, required_trainer=None,
            remaining=lambda row: 10, transfer_penalty=lambda src, dst: 0,
        )
        action, = AdaptivePolicy().plan(state)
        self.assertEqual((action.kind, action.devices), ("hold", (0, 1)))
        del cfg["kv_bytes_per_token_per_rank"]
        self.assertEqual([a.kind for a in AdaptivePolicy().plan(state)], ["decode", "decode"])


class SimulationEngineClassTests(unittest.TestCase):
    def test_unspecified_checkpoints_are_distinct_for_each_role(self):
        recipe = json.loads((ROOT / "configs/minimal-4gpu.json").read_text(encoding="utf-8"))
        recipe.update(student=None, teachers={"math": None, "general": None})
        for layout in ("single", "replicas"):
            with self.subTest(layout=layout):
                cfg = dict(recipe, inference_layout=layout)
                self.assertEqual(len(set(engine_classes(cfg).values())), 3)
                self.assertEqual(Simulator(cfg).dedicated, {"math", "general"})

    def test_matching_checkpoints_and_explicit_profile_keep_existing_classes(self):
        cfg = dict(student="student", teachers={"same": "student", "other": None},
                   inference_layout="single", max_prompt=16, max_new_tokens=16)
        classes = engine_classes(cfg)
        self.assertEqual(classes["rollout"], classes["same"])
        self.assertNotEqual(classes["rollout"], classes["other"])
        profile_classes = dict(rollout=1, same=1, other=1)
        self.assertEqual(engine_classes(dict(cfg, sim_engine_classes=profile_classes)), profile_classes)


class TrainingWaveTests(unittest.TestCase):
    def test_later_oversized_sample_preserves_eligible_prefix(self):
        cfg = dict(group_size=2, microbatch=4, train_budget=20)
        waves = training_waves([9, 10, 12, 5], cfg, int)
        self.assertEqual(next(waves), ([9, 10], [[1], [0]], [9, 8]))
        with self.assertRaisesRegex(ValueError, "11 input tokens"):
            next(waves)
        estimated = list(training_waves([9, 10, 12, 5], cfg, int, forecast=True))
        self.assertEqual([rows for rows, _, _ in estimated], [[9, 10], [12], [5]])
