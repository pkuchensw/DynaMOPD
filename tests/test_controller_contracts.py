"""Check the controller round contract and, with PyTorch, CPU replica exchange."""
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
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

from DynaMOPD.scheduler.controller import Controller
from DynaMOPD.scheduler.protocol import Action, Row
from DynaMOPD.tools.audit import audit
from DynaMOPD.trainer.driver import fit


def config(**overrides):
    cfg = json.loads((ROOT / "configs/minimal-4gpu.json").read_text(encoding="utf-8"))
    cfg.update(overrides)
    return cfg


def receipt(**value):
    return dict(start=0.0, end=1.0, free_bytes=100, value=value)


class ControllerContractTests(unittest.TestCase):
    def setUp(self):
        self.submitted = []
        self.backend = SimpleNamespace(submit=self.submitted.append, now=lambda: 1.0)
        self.controller = Controller(config(groups=3), self.backend, None,
                                     SimpleNamespace(emit=lambda *args, **kwargs: None))
        self.row = Row("v7/r0", [1, 2], "math", 17, 7, 0, 8,
                       tokens=[3, 4], behavior=[-1.0, -1.1])
        self.controller.version = self.row.version
        self.controller.rows = {self.row.rid: self.row}
        self.controller.live_count = 1
        self.controller.holds = {}
        for group, role in zip(self.controller.groups, ("rollout", "rollout", "math"), strict=True):
            group.role, group.version = role, self.row.version

    def assign(self, kind, gpu, peer=None, **payload):
        self.controller.assign(Action(kind, gpu, self.row.version, payload, peer))

    def test_scoring_snapshot_survives_decode_and_migration(self):
        row, ctl = self.row, self.controller
        items = [{"rid": row.rid}]
        self.assign("score", 2, teacher="math", items=[dict(items[0], end=2)])
        score = self.submitted[-1]
        self.assign("decode", 0, items=items, steps=1)
        decode = self.submitted[-1]
        self.assign("hold", 0, 1)
        with self.assertRaisesRegex(RuntimeError, "busy group"):
            self.assign("move", 0, 1, items=items)

        ctl.settle(decode, receipt(updates={row.rid: dict(start=2, tokens=[5], logp=[-1.2], finish=None)}))
        self.assign("move", 0, 1, items=items)
        move = self.submitted[-1]
        self.assertEqual(move.payload["items"][0], row.item())
        ctl.settle(move, receipt(accepted=True))
        self.assertEqual(row.owner, 1)
        self.assertEqual(score.payload["items"][0]["tokens"], [3, 4])

        ctl.settle(score, receipt(scores={row.rid: dict(start=0, end=2, labels=[-2.0, -2.1],
                                                        reused=0, retained=True)}))
        self.assertEqual((row.teacher, row.version, row.owner), ("math", 7, 1))
        self.assertEqual(row.tokens, [3, 4, 5])
        self.assertEqual(row.labels, [-2.0, -2.1])
        self.assertEqual(row.kv, {2: 2})

        self.assign("decode", 1, items=items, steps=1)
        ctl.settle(self.submitted[-1], receipt(updates={row.rid: dict(start=3, tokens=[6],
                                                                     logp=[-1.3], finish="eos")}))
        self.assertFalse(row.ready)
        with self.assertRaisesRegex(ValueError, "lacks completed supervision"):
            self.assign("train", 0, items=items)

        self.assign("score", 2, teacher="math", items=[dict(items[0], end=4)])
        ctl.settle(self.submitted[-1], receipt(scores={row.rid: dict(start=2, end=4, labels=[-2.2, -2.3],
                                                                    reused=2, retained=False)}))
        self.assertEqual(row.labels, [-2.0, -2.1, -2.2, -2.3])
        self.assertTrue(row.ready)

    def test_unmatched_score_receipts_preserve_the_lease_and_labels(self):
        row, ctl = self.row, self.controller
        self.assign("score", 2, teacher="math", items=[{"rid": row.rid, "end": 2}])
        score = self.submitted[-1]
        value = receipt(scores={row.rid: dict(start=0, end=2, labels=[-2.0, -2.1],
                                             reused=0, retained=False)})
        with self.assertRaisesRegex(RuntimeError, "stale worker receipt"):
            ctl.settle(Action(score.kind, score.gpu, 6, score.payload), value)
        with self.assertRaisesRegex(RuntimeError, "interval differs"):
            ctl.settle(score, receipt(scores={row.rid: dict(start=1, end=2)}))
        self.assertIs(ctl.groups[2].busy, score)
        self.assertTrue(row.scoring)
        self.assertEqual(row.labels, [])

        ctl.settle(score, value)
        self.assertIsNone(ctl.groups[2].busy)
        self.assertEqual(row.labels, [-2.0, -2.1])

    def test_replica_rounds_reduce_then_commit_then_publish_once(self):
        cfg = config(groups=4, batch_size=12, max_train_groups=3, policy="natural",
                     checkpoint_interval=1, timeline=False)
        with tempfile.TemporaryDirectory(prefix="dynamopd-controller-") as output:
            output = Path(output)
            results = fit(cfg, output=output, simulate=True)
            events = [json.loads(line) for line in
                      (output / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            checked = audit(output)
        self.assertEqual([entry["published"] for entry in results], [1, 2])
        for version, round_result in enumerate(results):
            with self.subTest(version=version):
                current = [e for e in events if e.get("version") == version]
                completed = [e for e in current if e["event"] == "complete"]
                reductions = [e for e in completed if e["op"] == "reduce_grads"]
                self.assertCountEqual([e["gpu"] for e in reductions], range(cfg["groups"]))
                counts = [e["group_tokens"] for e in reductions]
                self.assertIn(0, counts)
                self.assertGreater(sum(n > 0 for n in counts), 1)
                total = checked["rounds"][version]["training_tokens"]
                self.assertEqual(sum(counts), total)
                self.assertEqual({e["global_tokens"] for e in reductions}, {total})

                commit, = [e for e in completed if e["op"] == "commit"]
                self.assertEqual(commit["tokens"], round_result["tokens"])
                self.assertEqual(commit["tokens"], total)
                self.assertEqual({e["owner"] for e in reductions}, {commit["gpu"]})
                self.assertLess(max(e["seq"] for e in reductions), commit["seq"])

                publications = [e for e in completed if e["op"] == "switch" and "master_version" in e]
                self.assertCountEqual([e["gpu"] for e in publications], range(cfg["groups"]))
                self.assertEqual({e["master_version"] for e in publications}, {version + 1})
                self.assertLess(commit["seq"], min(e["seq"] for e in publications))
                barrier, = [e for e in current if e["event"] == "rollout_barrier"]
                self.assertLess(max(e["seq"] for e in publications), barrier["seq"])
                if version + 1 < len(results):
                    next_round, = [e for e in events if e["event"] == "round_start"
                                   and e["version"] == version + 1]
                    self.assertLess(barrier["seq"], next_round["seq"])
                    self.assertEqual(next_round["optimizer_owner"], commit["gpu"])

    def test_logp_diagnostics_merge_training_receipts(self):
        ctl = self.controller
        ctl.group_tokens = [0, 0, 0]
        rows = [self.row, Row("v7/r1", [1, 2], "math", 18, 7, 1, 8,
                              tokens=[3, 4], behavior=[-1.0, -1.1])]
        for row, gpu, counts, maximum in zip(rows, (0, 1), ([0, 2, 0, 0, 0, 0, 0, 0],
                                                             [0, 0, 0, 1, 1, 0, 0, 0]),
                                             (0.003, 0.04), strict=True):
            ctl.rows[row.rid] = row
            row.training = True
            action = Action("train", gpu, row.version, {"items": [row.item()]})
            ctl.submit(action)
            with self.assertRaisesRegex(RuntimeError, "histogram disagrees"):
                ctl.settle(action, receipt(tokens=2, loss_sum=1., logp_error_histogram=[0] * 8))
            self.assertIs(ctl.groups[gpu].busy, action)
            ctl.settle(action, receipt(tokens=2, loss_sum=1., logp_error_histogram=counts,
                                       max_logp_error=maximum))
        self.assertEqual(ctl.round_max_logp_error, 0.04)
        self.assertEqual(ctl.round_logp_error_histogram, [0, 2, 0, 1, 1, 0, 0, 0])


class ReplicaSyncTests(unittest.TestCase):
    def setUp(self):
        if importlib.util.find_spec("torch") is None:
            self.skipTest("CPU replica exchange requires optional PyTorch")
        import torch

        if not torch.distributed.is_available():
            self.skipTest("CPU replica exchange requires PyTorch distributed options")
        from DynaMOPD.backends import replica_sync

        class LocalTensor(torch.Tensor):
            def to_local(self):
                return self.as_subclass(torch.Tensor)

        self.torch, self.replica_sync, self.LocalTensor = torch, replica_sync, LocalTensor
        # Each test replica has one rank. Mock only the collective transports.
        local = patch.object(replica_sync.dist, "all_reduce")
        local.start()
        self.addCleanup(local.stop)

    def shard(self, group, tokens, version):
        torch = self.torch
        weight = torch.nn.Parameter(torch.tensor([group + 1.0, group + 2.0]).as_subclass(self.LocalTensor))
        if tokens:
            weight.grad = weight.detach().clone()
        model = torch.nn.ParameterList([weight])
        optimizer = torch.optim.SGD(model.parameters(), lr=0.2)
        lane = Mock()
        shard = SimpleNamespace(cfg={}, publisher=SimpleNamespace(group=group, lane=lane), model=model,
                                opt=optimizer, device=torch.device("cpu"), tokens=tokens, awake=True,
                                version=version)
        return shard, weight, lane

    def test_stale_contribution_is_rejected_before_parameter_exchange(self):
        shard, weight, lane = self.shard(group=1, tokens=2, version=6)
        with self.assertRaisesRegex(RuntimeError, "replicas disagree on version"):
            self.replica_sync.reduce_gradients(shard, owner=0, counts=[0, 2, 3], version=7)
        lane.reduce.assert_not_called()
        self.assertEqual(lane.allreduce.call_args.args[0][0].tolist(), [2, 1])
        self.assertEqual(shard.tokens, 2)
        self.assertEqual(weight.grad.to_local().tolist(), [2.0, 3.0])

    def test_empty_optimizer_owner_receives_sum_and_refreshes_followers(self):
        torch = self.torch
        counts, version, owner = [0, 2, 3], 7, 0
        shards = [self.shard(group, count, version) for group, count in enumerate(counts)]
        gradients = {}

        def allreduce(tensors):
            status, = tensors
            if status.ndim == 1:
                self.assertEqual(status[1].item(), 0)
                status[0] = sum(counts)
            else:
                self.assertEqual(status.item(), 0)
            return Mock()

        # Collect both contributors' real flat buffers before exercising the root.
        for group in (1, 2, 0):
            shard, weight, lane = shards[group]

            def reduce(tensors, options):
                buf, = tensors
                self.assertEqual(options.rootRank, owner)
                self.assertEqual(options.reduceOp, torch.distributed.ReduceOp.SUM)
                gradients[group] = buf.clone()
                if group == owner:
                    buf.copy_(sum(gradients.values()))
                return Mock()

            lane.allreduce.side_effect = allreduce
            lane.reduce.side_effect = reduce
            result = self.replica_sync.reduce_gradients(shard, owner, counts, version)
            self.assertEqual(result, dict(owner=owner, group_tokens=counts[group], global_tokens=5,
                                          gradient_shard_bytes=8))
            if group != owner:
                self.assertIsNone(weight.grad)
                self.assertEqual(shard.tokens, 0)

        shard, weight, lane = shards[owner]
        self.assertEqual(shard.tokens, 5)
        self.assertEqual(gradients[owner].tolist(), [0.0, 0.0])
        self.assertEqual(weight.grad.to_local().tolist(), [5.0, 7.0])
        shard.opt.step()
        shard.opt.zero_grad(set_to_none=True)
        shard.tokens = 0
        shard.version += 1
        updated = weight.detach().to_local().clone()
        torch.testing.assert_close(updated, torch.tensor([0.0, 0.6]))

        for group, (shard, weight, lane) in enumerate(shards):
            def broadcast(tensors, options):
                buf, = tensors
                self.assertEqual(options.rootRank, owner)
                if group == owner:
                    torch.testing.assert_close(buf, updated)
                else:
                    buf.copy_(updated)
                return Mock()

            lane.broadcast.side_effect = broadcast
            result = self.replica_sync.refresh_parameters(shard, owner, version + 1)
            self.assertEqual(result, dict(master_version=version + 1, master_shard_bytes=8))
            self.assertEqual(shard.version, version + 1)
            torch.testing.assert_close(weight.to_local(), updated)
