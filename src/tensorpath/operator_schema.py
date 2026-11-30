"""Validation of the additive operator trace contract; no PyTorch dependency."""
from .store import MAX_ROWS, TraceError


def _require(condition, message):
    if not condition:
        raise TraceError("Invalid operator trace: " + message)


def _positive(value, upper=MAX_ROWS):
    return type(value) is int and 1 <= value <= upper


def validate_operators(data):
    coverage = data["metadata"].get("operator_trace")
    _require(isinstance(coverage, dict), "missing coverage")
    _require(coverage.get("backend") == "torch_dispatch_mode" and
             coverage.get("scope") == "hooked_module_calls", "unknown observation")
    status, reason = coverage.get("status"), coverage.get("stop_reason")
    _require("stop_reason" in coverage and ((status == "complete" and reason is None) or
             (status == "partial" and isinstance(reason, str) and bool(reason))), "coverage status")
    for key, upper in (("operator_limit", 5000), ("identity_limit", MAX_ROWS), ("reference_limit", 64)):
        _require(_positive(coverage.get(key), upper), key)
    operators, tensors = data.get("operators"), data.get("tensors")
    for rows, bound in ((operators, coverage["operator_limit"]), (tensors, coverage["identity_limit"])):
        _require(isinstance(rows, list) and len(rows) <= bound and
                 all(isinstance(r, dict) for r in rows), "invalid section")
    for i, t in enumerate(tensors, 1):
        _require(type(t.get("id")) is int and t["id"] == i and
                 _positive(t.get("first_operator_id"), len(operators)) and
                 t.get("first_direction") in ("input", "output"), "tensor identity")
    events = {r["id"]: r for r in data["events"]}
    _require(len(events) == len(data["events"]), "duplicate module event ID")
    first_seen, producers, tensor_writes, storage_writes = {}, {}, {}, {}
    scope = 0
    for i, op in enumerate(operators, 1):
        _require(type(op.get("id")) is int and op["id"] == i and
                 isinstance(op.get("name"), str) and bool(op["name"]) and
                 isinstance(op.get("module"), str) and
                 _positive(op.get("scope_id"), 2**53 - 1) and op["scope_id"] >= scope,
                 "operator identity or scope")
        if op["scope_id"] != scope:
            scope = op["scope_id"]
            producers, tensor_writes, storage_writes = {}, {}, {}
        event_id = op.get("module_event_id")
        _require("module_event_id" in op and (event_id is None or
                 (type(event_id) is int and event_id in events and events[event_id]["module"] == op["module"])),
                 "unknown module event")
        op_status = op.get("status")
        _require(op_status in ("returned", "failed", "truncated"), "operator status")
        if op_status != "returned":
            _require(i == len(operators) and status == "partial" and
                     op.get("outputs") == [] and op.get("writes") == [] and
                     op.get("write_storage_ids") == [], "incomplete operator")
        if op_status == "failed":
            _require(isinstance(op.get("exception_type"), str), "missing exception type")
        writes, write_storages = op.get("writes"), op.get("write_storage_ids")
        _require(isinstance(writes, list) and all(_positive(w, len(tensors)) for w in writes) and
                 len(set(writes)) == len(writes), "write targets")
        _require(isinstance(write_storages, list) and
                 all(_positive(w, coverage["identity_limit"]) for w in write_storages) and
                 len(set(write_storages)) == len(write_storages) and
                 len(write_storages) <= 2 * len(writes), "write storage targets")
        for field in ("inputs", "outputs"):
            if field == "outputs":
                tensor_writes.update((w, i) for w in writes)
                storage_writes.update((w, i) for w in write_storages)
            refs = op.get(field)
            _require(isinstance(refs, list) and len(refs) <= coverage["reference_limit"], "ref limit")
            paths = set()
            for ref in refs:
                _require(isinstance(ref, dict) and isinstance(ref.get("path"), str) and
                         ref["path"] not in paths and
                         _positive(ref.get("tensor_id"), len(tensors)), "invalid tensor ref")
                paths.add(ref["path"])
                tid = ref["tensor_id"]
                direction = "input" if field == "inputs" else "output"
                first_seen.setdefault(tid, (i, direction))
                _require(all(k in ref for k in ("storage_id", "producer_id", "mutation_id")), "missing provenance")
                storage = ref["storage_id"]
                _require(storage is None or _positive(storage, coverage["identity_limit"]), "storage ID")
                producer, mutation = ref["producer_id"], ref["mutation_id"]
                want = producers.get(tid) if field == "inputs" else i
                _require(producer == want and (producer is None or type(producer) is int), "producer reference")
                want_mutation = max(tensor_writes.get(tid, 0), storage_writes.get(storage, 0)) or None
                _require(mutation == want_mutation and (mutation is None or type(mutation) is int),
                         "mutation reference")
                if tid in writes and storage is not None:
                    _require(storage in write_storages, "missing declared storage write")
            if field == "outputs":
                for ref in refs:
                    producers[ref["tensor_id"]] = i
        inputs = {ref["tensor_id"] for ref in op["inputs"]}
        _require(all(w in inputs for w in writes), "write target must be input")
    for t in tensors:
        _require(first_seen.get(t["id"]) == (t["first_operator_id"], t["first_direction"]),
                 "tensor first observation")
