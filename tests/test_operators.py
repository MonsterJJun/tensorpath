import gc
import weakref
import pytest
import torch
from torch import nn

from tensorpath import Recorder, capture_forward
from tensorpath.store import TraceStore, TraceError, validate


def op(d, name):
    return next(r for r in d["operators"] if r["name"] == name)


def load(tmp_path, name):
    return TraceStore(tmp_path).load(name)


def test_runtime_branch_nested_and_multioutput(tmp_path):
    class Branch(nn.Module):
        def forward(self, x):
            if x.sum().item() > 0:
                return torch.max(x + x, dim=0)
            return torch.min(x, dim=0)

    m = nn.Sequential(Branch())
    x = torch.tensor([[1., 2.], [3., 1.]])
    expected = m(x)
    with Recorder(m, tmp_path, "branch", operator_trace=True):
        actual = m(x)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected))
    d = load(tmp_path, "branch")
    assert d["schema_version"] == 2
    assert d["metadata"]["operator_trace"]["status"] == "complete"
    add, maximum = op(d, "aten.add.Tensor"), op(d, "aten.max.dim")
    assert add["module_event_id"] == maximum["module_event_id"] == 2
    assert add["module"] == "0"
    assert len(add["inputs"]) == 2
    assert add["inputs"][0]["tensor_id"] == add["inputs"][1]["tensor_id"]
    assert add["inputs"][0]["producer_id"] is None
    assert maximum["inputs"][0]["producer_id"] == add["id"]
    assert maximum["inputs"][0]["tensor_id"] == add["outputs"][0]["tensor_id"]
    assert len({r["tensor_id"] for r in maximum["outputs"]}) == 2
    assert all(r["producer_id"] == maximum["id"] for r in maximum["outputs"])
    assert not any("aten.min" in r["name"] for r in d["operators"])


def test_alias_inplace_out_and_distinct_storage(tmp_path):
    class Model(nn.Module):
        def forward(self, x):
            y = x.clone()
            v = y.view(2, 2)
            v.add_(3)
            z = y * 2
            torch.add(z, z, out=y)
            return y - 1, v

    x = torch.ones(4)
    m = Model()
    with Recorder(m, tmp_path, "alias", operator_trace=True):
        got = m(x)
    assert torch.equal(got[0], torch.full((4,), 15.))
    assert torch.equal(x, torch.ones(4))
    d = load(tmp_path, "alias")
    clone, view, inplace, mul, out, sub = (op(d, name) for name in (
        "aten.clone.default", "aten.view.default", "aten.add_.Tensor", "aten.mul.Tensor",
        "aten.add.out", "aten.sub.Tensor"))
    base, alias = clone["outputs"][0], view["outputs"][0]
    assert base["storage_id"] == alias["storage_id"] != clone["inputs"][0]["storage_id"]
    assert base["tensor_id"] != alias["tensor_id"]
    assert inplace["writes"] == [alias["tensor_id"]]
    assert inplace["inputs"][0]["producer_id"] == view["id"]
    assert inplace["outputs"][0]["tensor_id"] == alias["tensor_id"]
    assert inplace["outputs"][0]["mutation_id"] == inplace["id"]
    assert mul["inputs"][0]["producer_id"] == clone["id"]
    assert mul["inputs"][0]["mutation_id"] == inplace["id"]
    assert out["writes"] == [base["tensor_id"]]
    assert sub["inputs"][0]["producer_id"] == out["id"]


def test_scope_and_reset_provenance(tmp_path):
    m = nn.Identity()
    class Model(nn.Module):
        def forward(self, x):
            return m(x) + 1
    x = torch.ones(1, requires_grad=True)
    net = Model()
    with Recorder(net, tmp_path, "scope", operator_trace=True):
        y = net(x)
        z = y * 5  # not in a registered module call
        z.sum().backward()
        net(y)
    d = load(tmp_path, "scope")
    assert [r["name"] for r in d["operators"]] == ["aten.add.Tensor", "aten.add.Tensor"]
    first, second = d["operators"]
    assert first["scope_id"] != second["scope_id"]
    assert first["outputs"][0]["tensor_id"] == second["inputs"][0]["tensor_id"]
    assert second["inputs"][0]["producer_id"] is None


def test_failed_operator_preserves_failure_and_cleanup(tmp_path):
    class Model(nn.Module):
        def forward(self, x):
            return x.view(99)
    m = Model()
    with pytest.raises(RuntimeError):
        with Recorder(m, tmp_path, "failed", operator_trace=True):
            m(torch.ones(2))
    d = load(tmp_path, "failed")
    assert d["status"] == "failed"
    assert d["operators"][-1]["status"] == "failed"
    assert d["operators"][-1]["outputs"] == []
    assert d["metadata"]["operator_trace"]["status"] == "partial"
    assert not m._forward_hooks and not m._forward_pre_hooks
    assert torch.ones(2).sum().item() == 2


def test_caught_module_exception_does_not_leak_scope(tmp_path):
    class Bad(nn.Module):
        def forward(self, x):
            raise ValueError("not retained")
    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.bad = Bad()
        def forward(self, x):
            try:
                self.bad(x)
            except ValueError:
                pass
            return x + 1
    m = Model()
    with Recorder(m, tmp_path, "caught", operator_trace=True):
        x = m(torch.ones(1))
        x * 2
    d = load(tmp_path, "caught")
    assert [r["name"] for r in d["operators"]] == ["aten.add.Tensor"]
    assert d["operators"][0]["module_event_id"] == 1
    assert d["events"][1]["status"] == "unfinished"


@pytest.mark.parametrize("limits,reason", [
    ({"max_operators": 1}, "operator_limit_reached"),
    ({"max_tensor_ids": 1}, "operator_identity_limit_reached"),
    ({"max_tensors": 1}, "operator_reference_limit_reached"),
])
def test_limits_stop_observation_without_changing_result(tmp_path, limits, reason):
    class Model(nn.Module):
        def forward(self, x):
            return (x + x) * 2
    x = torch.ones(1)
    m = Model()
    with Recorder(m, tmp_path, "limited_run", operator_trace=True, **limits):
        y = m(x)
    assert y.item() == 4
    d = load(tmp_path, "limited_run")
    assert d["metadata"]["operator_trace"]["status"] == "partial"
    assert d["metadata"]["operator_trace"]["stop_reason"] == reason
    assert reason in {r["code"] for r in d["warnings"]}


def test_weak_tensor_identity_and_no_retention(tmp_path):
    refs = []
    class Model(nn.Module):
        def forward(self, x):
            y = x + 1
            refs.append(weakref.ref(y))
            return y * 2
    m = Model()
    with Recorder(m, tmp_path, "weak", operator_trace=True):
        x = m(torch.ones(1))
        gc.collect()
        assert refs[0]() is None
        m(x)
    d = load(tmp_path, "weak")
    adds = [r for r in d["operators"] if r["name"] == "aten.add.Tensor"]
    assert adds[0]["outputs"][0]["tensor_id"] != adds[1]["outputs"][0]["tensor_id"]


def test_default_remains_v1_and_capture_helper_v2(tmp_path):
    m = nn.ReLU()
    with Recorder(m, tmp_path, "old"):
        m(torch.ones(2))
    assert load(tmp_path, "old")["schema_version"] == 1
    capture_forward(m, tmp_path, "new", args=(torch.ones(2),), operator_trace=True)
    assert load(tmp_path, "new")["operators"]


def test_malformed_v2_is_rejected(tmp_path):
    capture_forward(nn.ReLU(), tmp_path, "new", args=(torch.ones(2),), operator_trace=True)
    d = load(tmp_path, "new")
    d["operators"][0]["inputs"][0]["tensor_id"] = 999999
    with pytest.raises(TraceError):
        validate(d)


def test_read_only_queries_cli_and_legacy(tmp_path, capsys):
    import json
    from tensorpath.analyzer import Analyzer
    from tensorpath.cli import main

    class Model(nn.Module):
        def forward(self, x):
            y = x.clone()
            v = y.view(2, 2)
            v.add_(2)
            return y * 3

    m = Model()
    capture_forward(m, tmp_path, "v2", args=(torch.ones(4),), operator_trace=True)
    capture_forward(m, tmp_path, "v1", args=(torch.ones(4),))
    a = Analyzer(TraceStore(tmp_path))
    legacy = a.trace_operators("v1")
    assert legacy["coverage"]["status"] == "not_captured" and legacy["total"] == 0
    assert a.tensor_dataflow("v1")["coverage"]["status"] == "not_captured"
    d = load(tmp_path, "v2")
    clone, inplace, mul = (op(d, n) for n in ("aten.clone.default", "aten.add_.Tensor", "aten.mul.Tensor"))
    root = a.trace_operators("v2", module="<root>", event_id=1, limit=1)
    assert root["total"] == 4 and root["next_offset"] == 1
    assert a.trace_operators("v2", operator_id=mul["id"])["items"] == [mul]
    assert a.trace_operators("v2", module="missing")["total"] == 0
    tid = clone["outputs"][0]["tensor_id"]
    edges = a.tensor_dataflow("v2", tensor_id=tid)["items"]
    assert any((e["from_operator_id"], e["to_operator_id"], e["kind"]) ==
               (clone["id"], mul["id"], "producer") for e in edges)
    assert any((e["from_operator_id"], e["to_operator_id"], e["kind"]) ==
               (inplace["id"], mul["id"], "possible_alias_mutation") for e in edges)
    assert a.tensor_dataflow("v2", section="tensors", tensor_id=tid)["total"] == 1
    uses = a.tensor_dataflow("v2", section="uses", tensor_id=tid)["items"]
    assert any(r["operator_id"] == mul["id"] and r["direction"] == "input" for r in uses)
    with pytest.raises(TraceError):
        a.tensor_dataflow("v2", section="other")
    with pytest.raises(TraceError):
        a.trace_operators("v2", operator_id=0)
    assert main(["--root", str(tmp_path), "operators", "v2", "--operator-id", str(mul["id"])]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == [mul]
    assert main(["--root", str(tmp_path), "dataflow", "v2", "--tensor-id", str(tid)]) == 0
    assert json.loads(capsys.readouterr().out)["items"] == edges


def test_factory_list_refs_recursive_and_event_limit(tmp_path):
    class Model(nn.Module):
        def forward(self, x, depth=0):
            if depth:
                x = self(x, depth - 1)
            v = torch.zeros_like(x)
            return torch.cat([x, v, x])
    m = Model()
    capture_forward(m, tmp_path, "recursive", args=(torch.ones(1), 1),
                    operator_trace=True, max_events=1)
    d = load(tmp_path, "recursive")
    cats = [r for r in d["operators"] if r["name"] == "aten.cat.default"]
    assert len(cats) == 2 and cats[0]["module_event_id"] is None and cats[1]["module_event_id"] == 1
    assert cats[0]["scope_id"] == cats[1]["scope_id"]
    assert cats[0]["inputs"][0]["tensor_id"] == cats[0]["inputs"][2]["tensor_id"]
    assert cats[0]["inputs"][0]["path"] != cats[0]["inputs"][2]["path"]
    assert cats[1]["inputs"][0]["producer_id"] == cats[0]["id"]


def test_no_tensor_input_factory_and_empty_storage_ids(tmp_path):
    class Model(nn.Module):
        def forward(self, x):
            first = torch.empty(0)
            second = torch.empty(0)
            return first.view(0), second
    capture_forward(Model(), tmp_path, "empty", args=(torch.ones(1),), operator_trace=True)
    d = load(tmp_path, "empty")
    first, second = [r for r in d["operators"] if r["name"] == "aten.empty.memory_format"]
    assert first["inputs"] == second["inputs"] == []
    assert first["outputs"][0]["storage_id"] != second["outputs"][0]["storage_id"]
    alias = op(d, "aten.view.default")["outputs"][0]
    assert alias["storage_id"] == first["outputs"][0]["storage_id"]


def test_mutation_target_validation_and_list_write(tmp_path):
    class Model(nn.Module):
        def forward(self, x):
            a, b = x.clone(), x.clone()
            torch._foreach_add_([a, b], 3)
            return a + b
    capture_forward(Model(), tmp_path, "foreach", args=(torch.ones(2),), operator_trace=True)
    d = load(tmp_path, "foreach")
    write = next(o for o in d["operators"] if "_foreach_add_" in o["name"])
    assert len(write["writes"]) == 2
    assert len(write["write_storage_ids"]) == 2
    end = d["operators"][-1]
    assert all(r["mutation_id"] == write["id"] for r in end["inputs"])
    end["inputs"][0]["mutation_id"] = None
    with pytest.raises(TraceError, match="mutation reference"):
        validate(d)


def test_no_operator_capture_is_distinct_from_v1(tmp_path):
    from tensorpath.analyzer import Analyzer
    capture_forward(nn.Identity(), tmp_path, "identity", args=(torch.ones(2),), operator_trace=True)
    result = Analyzer(TraceStore(tmp_path)).trace_operators("identity")
    assert result["total"] == 0 and result["coverage"]["status"] == "complete"


def test_worker_hooks_do_not_attribute_unrelated_recording_thread_ops(tmp_path):
    import threading
    started, release = threading.Event(), threading.Event()

    class Model(nn.Module):
        def forward(self, x):
            started.set()
            assert release.wait(5)
            return x + 1

    m = Model()
    x = torch.ones(1)
    with Recorder(m, tmp_path, "thread", operator_trace=True):
        worker = threading.Thread(target=m, args=(x,))
        worker.start()
        try:
            assert started.wait(5)
            unrelated = x * 5  # outside the recording thread's hooked call
            assert unrelated.item() == 5
        finally:
            release.set()
            worker.join(5)
        assert not worker.is_alive()
        assert m(x).item() == 2

    d = load(tmp_path, "thread")
    assert [r["name"] for r in d["operators"]] == ["aten.add.Tensor"]
    assert len(d["events"]) == 1
    assert "operator_other_thread_call" in {r["code"] for r in d["warnings"]}


def test_query_context_fields_are_authoritative_and_coverage_is_explicit(tmp_path):
    from tensorpath.analyzer import Analyzer
    from tensorpath.store import save_trace
    capture_forward(nn.ReLU(), tmp_path, "source", args=(torch.ones(2),), operator_trace=True)
    d = load(tmp_path, "source")
    d["trace_id"] = "extra_fields"
    d["operators"][0]["inputs"][0].update(operator_id=99, direction="other", written_tensor=True)
    save_trace(tmp_path, d)
    rows = Analyzer(TraceStore(tmp_path)).tensor_dataflow("extra_fields", section="uses")["items"]
    assert rows[0]["operator_id"] == 1 and rows[0]["direction"] == "input"
    assert rows[0]["written_tensor"] is False
    del d["metadata"]["operator_trace"]["stop_reason"]
    with pytest.raises(TraceError, match="coverage status"):
        validate(d)


def test_storage_reassignment_preserves_both_possible_mutation_groups(tmp_path):
    class Model(nn.Module):
        def forward(self, x):
            old = x.clone()
            alias = old.view(-1)
            new = x.clone()
            old.set_(new)
            return alias + new

    capture_forward(Model(), tmp_path, "reassign", args=(torch.ones(2),), operator_trace=True)
    d = load(tmp_path, "reassign")
    write = next(r for r in d["operators"] if r["name"].startswith("aten.set_"))
    assert len(write["write_storage_ids"]) == 2
    assert write["inputs"][0]["storage_id"] != write["outputs"][0]["storage_id"]
    end = op(d, "aten.add.Tensor")
    assert all(r["mutation_id"] == write["id"] for r in end["inputs"])
    write["write_storage_ids"].append(999)
    with pytest.raises(TraceError, match="write storage targets"):
        validate(d)
