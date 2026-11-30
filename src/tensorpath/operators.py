"""Bounded eager dispatch observation. No tensor values or strong identity references."""
import weakref

import torch
from torch.utils._python_dispatch import TorchDispatchMode


class _Limit(Exception):
    pass


class _Identities:
    """Object identity, not Tensor equality; verify weak references against ID reuse."""
    def __init__(self, limit):
        self.limit = limit
        self.entries = {}
        self.count = 0

    def get(self, obj):
        key = id(obj)
        state = self.entries.get(key)
        if state is not None and state["ref"]() is obj:
            return state, False
        if self.count >= self.limit:
            raise _Limit("operator_identity_limit_reached")
        self.count += 1
        state = {"ref": weakref.ref(obj), "id": self.count, "scope": 0,
                 "producer": None, "mutation": None}
        self.entries[key] = state
        return state, True


def _flatten(value, path, limit):
    rows = []
    visits = 0

    def walk(v, p, depth):
        nonlocal visits
        visits += 1
        if depth > 12 or visits > 2048:
            raise _Limit("operator_reference_limit_reached")
        if isinstance(v, torch.Tensor):
            if len(rows) >= limit:
                raise _Limit("operator_reference_limit_reached")
            rows.append((p, v))
        elif isinstance(v, (tuple, list, dict)):
            children = v.values() if isinstance(v, dict) else v
            for i, child in enumerate(children):
                walk(child, f"{p}.{i}", depth + 1)

    walk(value, path, 0)
    return rows


class OperatorTrace(TorchDispatchMode):
    def __init__(self, data, stack, warn, metadata, max_operators, max_refs, max_ids):
        super().__init__()
        self.data, self.stack, self.warn, self.metadata = data, stack, warn, metadata
        self.max_operators, self.max_refs = max_operators, max_refs
        self.tensors, self.storages = _Identities(max_ids), _Identities(max_ids)
        self.scope = 0
        self.coverage = {"backend": "torch_dispatch_mode", "scope": "hooked_module_calls",
                         "status": "complete", "stop_reason": None,
                         "operator_limit": max_operators, "identity_limit": max_ids,
                         "reference_limit": max_refs}
        data["metadata"]["operator_trace"] = self.coverage
        data["operators"], data["tensors"] = [], []

    def begin_scope(self):
        self.scope += 1

    def stop(self, reason):
        if self.coverage["status"] == "complete":
            self.coverage.update(status="partial", stop_reason=reason)
            self.warn(reason)

    def _state(self, state):
        if state["scope"] != self.scope:
            state.update(scope=self.scope, producer=None, mutation=None)
        return state

    def _storage(self, t):
        # Storage wrappers are weakly tracked; no pointer or allocator address is recorded.
        # Tensor subclasses may implement storage/metadata access with side effects.
        if type(t) not in (torch.Tensor, torch.nn.Parameter):
            return None
        try:
            if t.layout != torch.strided or t.device.type == "meta" or t.is_quantized:
                return None
            storage = t.untyped_storage()
            return self._state(self.storages.get(storage)[0])
        except (RuntimeError, TypeError, ValueError, NotImplementedError, AttributeError):
            return None

    def _reference(self, t, path, op_id, direction):
        state, new = self.tensors.get(t)
        self._state(state)
        if new:
            self.data["tensors"].append({"id": state["id"], "first_operator_id": op_id,
                                         "first_direction": direction})
        storage = self._storage(t)
        if type(t) in (torch.Tensor, torch.nn.Parameter):
            meta = self.metadata(t, path)
        else:
            meta = {"path": path, "status": "metadata_unavailable"}
        mutation = max((x for x in (state["mutation"], storage and storage["mutation"])
                        if x is not None), default=None)
        ref = {**meta, "tensor_id": state["id"], "storage_id": storage and storage["id"],
               "producer_id": state["producer"], "mutation_id": mutation}
        return ref, state, storage

    @staticmethod
    def _write_paths(func, args, kwargs):
        # Dispatch normalizes positional and keyword-only arguments against the schema.
        paths = []
        kw_indices = {name: i for i, name in enumerate(kwargs)}
        for i, arg in enumerate(func._schema.arguments):
            if arg.alias_info is not None and arg.alias_info.is_write:
                if i < len(args):
                    paths.append(f"$.0.{i}")
                elif arg.name in kw_indices:
                    paths.append(f"$.1.{kw_indices[arg.name]}")
        return paths

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs
        if not self.stack or self.coverage["status"] != "complete":
            return func(*args, **kwargs)
        operators = self.data["operators"]
        if len(operators) >= self.max_operators:
            self.stop("operator_limit_reached")
            return func(*args, **kwargs)

        op_id = len(operators) + 1
        module, event = self.stack[-1]
        row = {"id": op_id, "name": str(func), "scope_id": self.scope,
               "module": module, "module_event_id": event["id"] if event else None,
               "inputs": [], "outputs": [], "writes": [], "write_storage_ids": [], "status": "returned"}
        first = len(self.data["tensors"])
        try:
            values = _flatten((args, kwargs), "$", self.max_refs)
            inputs = [self._reference(t, path, op_id, "input") for path, t in values]
            paths = self._write_paths(func, args, kwargs)
            written = [(t, ref, state, storage)
                       for (_, t), (ref, state, storage) in zip(values, inputs)
                       if any(ref["path"] == p or ref["path"].startswith(p + ".") for p in paths)]
            row["inputs"] = [ref for ref, _, _ in inputs]
        except _Limit as exc:
            del self.data["tensors"][first:]
            self.stop(str(exc))
            return func(*args, **kwargs)
        except Exception:
            del self.data["tensors"][first:]
            self.stop("operator_metadata_unavailable")
            return func(*args, **kwargs)

        try:
            result = func(*args, **kwargs)
        except BaseException as exc:
            row.update(status="failed", exception_type=type(exc).__name__)
            operators.append(row)
            self.stop("operator_failed")
            raise

        first_output = len(self.data["tensors"])
        try:
            out_values = _flatten(result, "$", self.max_refs)
            # A declared write can change the storage itself (e.g. set_/resize_).
            # Mark both prior and current storage conservatively.
            write_storages = []
            for t, ref, state, storage in written:
                state["mutation"] = op_id
                for alias in (storage, self._storage(t)):
                    if alias is not None:
                        alias["mutation"] = op_id
                        write_storages.append(alias["id"])
            outputs = [self._reference(t, path, op_id, "output") for path, t in out_values]
            for ref, state, _ in outputs:
                state["producer"] = op_id
                ref["producer_id"] = op_id
            row["outputs"] = [ref for ref, _, _ in outputs]
            row["writes"] = list(dict.fromkeys(ref["tensor_id"] for _, ref, _, _ in written))
            row["write_storage_ids"] = list(dict.fromkeys(write_storages))
        except _Limit as exc:
            del self.data["tensors"][first_output:]
            row["status"] = "truncated"
            self.stop(str(exc))
        except Exception:
            del self.data["tensors"][first_output:]
            row["status"] = "truncated"
            self.stop("operator_metadata_unavailable")
        operators.append(row)
        return result
