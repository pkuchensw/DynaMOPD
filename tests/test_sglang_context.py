"""Verify model-neutral GPU templates and the pinned engine's request budget."""
import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
if "DynaMOPD" not in sys.modules:
    spec = importlib.util.spec_from_file_location(
        "DynaMOPD", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)

from DynaMOPD import run
from DynaMOPD.trainer.config import build_job
from DynaMOPD.trainer.data import vocabulary
from DynaMOPD.workers.model import require_sglang_context, sglang_context_length


class ContextTest(unittest.TestCase):
    def setUp(self):
        self.recipe = ROOT / "configs" / "sglang-tp1-fsdp2-8xh20.json"
        self.cfg = json.loads(self.recipe.read_text())

    def test_last_decode_chunk_and_full_teacher_prefix_fit_engine_limits(self):
        cfg = self.cfg
        max_prefix = cfg["max_prompt"] + cfg["max_new_tokens"]
        engine_context = sglang_context_length(cfg)
        max_request = engine_context - 1
        self.assertLess(max_prefix, max_request - 5)
        self.assertGreaterEqual(max_request - (max_prefix - 1) - 1, 1)
        require_sglang_context(cfg, engine_context, "test model")
        with self.assertRaisesRegex(ValueError, "need 10247"):
            require_sglang_context(cfg, 4096, "teacher 'math'")

    def test_vocabulary_rejects_short_teacher_before_loading_its_tokenizer(self):
        self.cfg.update(student="student", teachers={"math": "short-teacher"})
        tokenizer = Mock()
        tokenizer.get_vocab.return_value = {"test": 1}
        config_models = {"student": 32768, "short-teacher": 4096}

        def load_config(path, **kwargs):
            text = SimpleNamespace(max_position_embeddings=config_models[path])
            return SimpleNamespace(get_text_config=lambda: text, vocab_size=2)

        transformers = SimpleNamespace(AutoConfig=SimpleNamespace(from_pretrained=load_config),
                                       AutoTokenizer=Mock(), GenerationConfig=Mock())
        transformers.AutoTokenizer.from_pretrained.return_value = tokenizer
        sglang_utils = SimpleNamespace(get_context_length=lambda model: model.max_position_embeddings)
        with patch.dict(sys.modules, {"transformers": transformers,
                                     "sglang.srt.utils.hf_transformers_utils": sglang_utils}):
            with self.assertRaisesRegex(ValueError, "teacher 'math'.*4096"):
                vocabulary(self.cfg)
        transformers.AutoTokenizer.from_pretrained.assert_called_once_with("student", local_files_only=True)

    def test_template_requires_explicit_checkpoints_for_gpu_jobs(self):
        with self.assertRaisesRegex(ValueError, "set the student checkpoint"):
            build_job(self.cfg, simulate=False, replay=None, resume_version=0)
        self.cfg["student"] = "student"
        with self.assertRaisesRegex(ValueError, "general, math, instruction"):
            build_job(self.cfg, simulate=False, replay=None, resume_version=0)

    def test_cli_sets_checkpoints_and_keeps_other_routes(self):
        args = ["dynamopd", "--config", str(self.recipe), "--out", "fresh-out",
                "--student", "student", "--teacher", "math=math-teacher", "--teacher", "general=general-teacher"]
        with patch.object(sys, "argv", args), patch.object(run, "fit") as fit:
            run.main()
        config = fit.call_args.args[0]
        self.assertEqual(config["student"], "student")
        self.assertEqual(config["teachers"], {"general": "general-teacher", "math": "math-teacher",
                                               "instruction": None})
