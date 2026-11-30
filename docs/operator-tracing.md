# Runtime operator tracing (v0.3.0)

TensorPath records the **observed eager Python-dispatch stream** for the actual input and branch, not a static graph of all possible executions. It remains an opt-in debug facility; the usual module-only Recorder API and v0.2.1 traces continue to work.

## Why TorchDispatchMode?

| PyTorch interface | What it captures | Fit for TensorPath |
|---|---|---|
| [TorchDispatchMode / dispatch extension](https://docs.pytorch.org/docs/stable/notes/extending.html#extending-all-torch-api-with-modes) | Runtime operations reaching the Python dispatch key in a context; can observe tensor arguments and returned objects | **Selected.** No need to rewrite a model or substitute proxy tensors. Follows executed branches and can see schema-declared mutation. The underscore module and dispatch/schema behavior are version-sensitive. |
| [torch.fx.symbolic_trace](https://docs.pytorch.org/docs/stable/fx.html) | Symbolic Python execution with proxies, FX IR for transformations | Useful for static module/function graph work; value-dependent Python control flow is limited. Does not establish actual runtime tensor identity. |
| [torch.fx.experimental.proxy_tensor.make_fx](https://docs.pytorch.org/docs/stable/generated/torch.fx.experimental.proxy_tensor.make_fx.html) | FX graph of traced operations with real/fake/symbolic modes | Closer to dispatch observation, but tracing/decomposition and graph semantics differ from the original runtime evidence log. |
| [torch.export](https://docs.pytorch.org/docs/stable/export.html), [programming model](https://docs.pytorch.org/docs/stable/user_guide/torch_compiler/export/programming_model.html) | Ahead-of-time graph plus constraints/guards, for transformation or deployment; untraceable portions can cause failure | Potential future static/export feature; not ideal for capturing arbitrary executed branches and original object/alias identities without graph transformation. |

Official documentation consulted 2026-11-30. The dispatch mechanism can be bypassed by layers that do not redispatch; fused/backend kernels can appear as one operation or be hidden. No interface above promises all runtime execution details.

## Capture and inspect

```python
from tensorpath import capture_forward, Recorder

# Forward only; no_grad; caller controls train/eval mode.
path = capture_forward(model, "traces", "run_v2", args=(x,),
                       operator_trace=True, max_operators=1000, max_tensor_ids=10000)

# Or combine with explicit existing gradient/snapshot workflows.
with Recorder(model, "traces", "run_with_grad", operator_trace=True) as r:
    output = model(x)
    loss = criterion(output, labels)
    loss.backward()
    r.snapshot_parameters()
```

The second example does **not** record loss/backward ops outside the hooked call. Gradients remain the independent v1-style snapshot/probe evidence. Analytic tools and HTML need neither PyTorch nor model code.

```sh
python examples/operator_trace.py --root operator_traces
tensorpath --root operator_traces operators operator_forward --module branch --limit 10
tensorpath --root operator_traces operators operator_forward --event-id 2
tensorpath --root operator_traces dataflow operator_forward --section edges
tensorpath --root operator_traces dataflow operator_forward --section uses --tensor-id 2
tensorpath --root operator_traces visualize operator_forward --output operators.html
```

The bundled `examples/sample_traces/operator_forward.json` is an actual capture of the synthetic example; no torch installation is needed to inspect it. Individual ATen overload names and decompositions may differ by PyTorch version, device or dispatch configuration.

## What IDs and links mean

- `tensor_id`: monotonically allocated per trace using weak Python object identity, never memory addresses. Repeated arguments have the same ID but different paths. Dead objects are not retained; reused Python IDs get new trace IDs. A different Python tensor wrapper is a different identity even if its storage is shared.
- `storage_id`: best-effort weak identity for live standard dense strided storage wrappers (including parameters); distinct IDs do not establish non-overlap for arbitrary external memory, subclasses or unsupported representations. Null means unknown. No addresses, offsets or storage contents are emitted. View/reshape may share storage or allocate new storage. Sharing storage does not prove slices overlap.
- `producer_id`: last observed successful operator output of that exact object in this scope, or null for a first/external/unobserved input. Outputs record the current operator. A repeated or multi-output reference retains its own path.
- `mutation_id`: latest observed schema-declared write to the object or its storage group in this scope. Writes use ATen argument schema alias metadata, not the trailing underscore naming convention; `out=` and tensor-list writes are supported when the schema declares them. Storage-changing writes conservatively mark previous and current storage. A write through a different object in the group is a **possible alias mutation**, not proof of element overlap or data change. Metadata-only mutation can be counted as possible influence too.
- A producer edge denotes object provenance; a mutation edge denotes declared write evidence. Neither establishes mathematical/elementwise dependence. A scalar or Python-control-flow dependency may be completely absent. Unknown, first-seen or out-of-scope inputs need not have any incoming edge.
- Shape/dtype/device/grad flag are snapshots at the dispatch boundary. In particular, an output's `requires_grad` may be set by higher autograd dispatch layers after the callback returns; the module output metadata/probes are the appropriate evidence for final autograd state.

## Observation boundaries

Opt-in mode observes operators reaching the callback on the **recording thread** between a registered module's pre-hook and post-hook. Descendant operations are attributed to the innermost tracked call; each outermost hooked call has its own scope ID. Registered-module hooks on other threads are ignored and add an `operator_other_thread_call` warning, preventing unrelated recording-thread operations from inheriting their call frames. When the context is between calls, operations are not recorded and provenance resets for the next scope (even for a still-live tensor ID). Direct `.forward()` bypasses normal module hooks; only separately invoked registered descendants may be captured. Operators from user hooks running inside the hook interval, or a backward manually invoked inside forward, may also be observed; this is a dispatch stream, not a guaranteed forward-only semantic classification. Existing or dynamically registered hooks can change attribution/ordering, particularly on exceptions. Concurrent/reentrant recorders, worker threads, tensor subclasses, `torch.compile`, distributed/sharded execution, opaque libraries, custom dispatch, unsupported layouts, and GPU kernel-level timing are not guaranteed.

Coverage `complete` means no capture stop was recorded, **not** that every possible operation or dependency was observable. `partial` records the first stop reason; capture stops on a dispatch error, metadata failure, or bound, preserving a prefix. An operator whose dispatch throws is marked failed (exception type only); a successful op whose outputs exceed a bound is marked truncated (no successful output/write evidence). Some operations may have partially mutated state even if they threw. The original model result or exception is preserved. A module-only event limit can yield operator records with a null module event ID; its canonical name and scope remain. See [schema](trace-format.md) for fields and limits.

Do not use this for untrusted model code or every training batch; there is Python overhead per operation and metadata may reveal architecture. No tensor values or arbitrary scalar argument values are serialized. No precise timing, memory profiling or full backward graph is attempted.
