"""Agent-facing capabilities: scoped static inventory and new HTML artifacts."""
from pathlib import Path
from uuid import uuid4
from .store import TraceError, TraceStore, trace_id
from .visualizer import export_html
from .discovery import discover_project


class AgentTools:
    def __init__(self, root, project=None, reports=None):
        self.root = Path(root).resolve(strict=True)
        self.project = Path(project).resolve(strict=True) if project is not None else None
        self.reports = Path(reports).resolve(strict=True) if reports is not None else None
        if any(not p.is_dir() for p in (self.project, self.reports) if p is not None):
            raise TraceError('Configured project and report roots must be directories')

    def discover(self, limit=20):
        return discover_project(self.project, limit)

    def visualize(self, trace, include=None):
        if self.reports is None:
            raise TraceError('No report directory configured; use setup --reports or server --reports')
        trace_id(trace)
        if include is not None and not isinstance(include, list):
            raise TraceError('include must be a list of trace IDs')
        selected = [trace, *(include or [])]
        if len(selected) > 12:
            raise TraceError("Select at most 12 distinct traces")
        for item in selected:
            trace_id(item)
        if len(set(selected)) != len(selected):
            raise TraceError("Select at most 12 distinct traces")
        store = TraceStore(self.root)
        operator_coverage = {}
        for item in selected:
            data = store.load(item)
            if data["schema_version"] == 2:
                observed = data["metadata"]["operator_trace"]
                operator_coverage[item] = {key: observed[key] for key in
                                           ("status", "scope", "backend", "stop_reason")}
                reason = operator_coverage[item]["stop_reason"]
                if reason is not None:
                    # Keep mixed-trace MCP responses bounded even for external JSON.
                    operator_coverage[item]["stop_reason"] = reason[:256]
            else:
                operator_coverage[item] = {"status": "not_captured", "scope": None, "backend": None}
        name = f'{trace}-{uuid4().hex[:12]}.html'
        path = export_html(self.root, trace, include=include or [], output=self.reports / name)
        coverage = ("module_calls_and_observed_operator_dataflow"
                    if any(c["status"] != "not_captured" for c in operator_coverage.values())
                    else "module_calls_and_recorded_metadata_not_operator_dataflow")
        return {"path": str(path), "trace_ids": selected, "format": "offline_html",
                "coverage": coverage, "operator_coverage": operator_coverage, "browser_opened": False}
