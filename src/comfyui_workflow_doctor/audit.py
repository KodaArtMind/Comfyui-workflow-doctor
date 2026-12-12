"""Core audit logic for ComfyUI workflow files.

Supports the two formats ComfyUI exports:

* UI format   -- ``{"nodes": [...], "links": [...]}`` (saved workflows)
* API format  -- ``{"<id>": {"class_type": ..., "inputs": {...}}}``

Checks (UI format):
  * bypassed / muted nodes sitting in the middle of an active path
    (ComfyUI validation rejects links routed through bypassed nodes)
  * broken links (link ids referenced by nodes but missing, or links
    pointing at nodes that do not exist)
  * duplicate node ids
  * model / LoRA files the workflow expects (so you can check your
    ``models/`` folders before queueing a run)
  * LoRA strengths outside the usual 0..1 range
  * orphan nodes (no links at all) that are still active

Checks (API format):
  * inputs referencing node ids that do not exist
  * model / LoRA files and LoRA strengths, as above
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

# ComfyUI node modes (LiteGraph): 0 = always, 2 = never (muted), 4 = bypass
MODE_ALWAYS = 0
MODE_NEVER = 2
MODE_BYPASS = 4

MODEL_EXTENSIONS = (".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx")
MODEL_KEY_HINTS = ("ckpt", "model", "lora", "vae", "clip", "unet", "checkpoint")


@dataclass
class Finding:
    severity: str  # "error" | "warning" | "info"
    code: str
    message: str
    node_id: int | str | None = None
    node_type: str | None = None

    def render(self) -> str:
        where = ""
        if self.node_id is not None:
            where = f" [node {self.node_id}"
            if self.node_type:
                where += f" {self.node_type}"
            where += "]"
        return f"{self.severity.upper():7s} {self.code}{where}: {self.message}"


@dataclass
class Report:
    findings: list[Finding] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    node_count: int = 0
    link_count: int = 0
    fmt: str = "unknown"

    @property
    def errors(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "error"]

    @property
    def warnings(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == "warning"]


def load_workflow(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("workflow file does not contain a JSON object")
    return data


def _looks_like_model(value: object) -> bool:
    return isinstance(value, str) and value.lower().endswith(MODEL_EXTENSIONS)


def _collect_models_from_values(values, report: Report, node_id, node_type):
    for value in values or []:
        if _looks_like_model(value) and value not in report.models:
            report.models.append(value)
        if isinstance(value, (list, tuple)):
            _collect_models_from_values(value, report, node_id, node_type)


def _check_lora_strengths(values, report: Report, node_id, node_type):
    """Flag numeric widget values right after a LoRA filename when > 1."""
    if not values:
        return
    for i, value in enumerate(values):
        if _looks_like_model(value) and "lora" in str(value).lower():
            for nxt in values[i + 1 : i + 3]:
                if isinstance(nxt, (int, float)) and not isinstance(nxt, bool):
                    if nxt > 1.0 or nxt < 0:
                        report.findings.append(
                            Finding(
                                "warning",
                                "lora-strength",
                                f"LoRA {value} has strength {nxt}, outside the "
                                "usual 0..1 range; identity often drifts above 1.0",
                                node_id,
                                node_type,
                            )
                        )
                    break


def _audit_ui(data: dict, report: Report) -> None:
    nodes = data.get("nodes") or []
    links = data.get("links") or []
    report.node_count = len(nodes)
    report.link_count = len(links)

    by_id: dict[int, dict] = {}
    for node in nodes:
        nid = node.get("id")
        if nid in by_id:
            report.findings.append(
                Finding("error", "duplicate-node-id",
                        f"node id {nid} appears more than once", nid, node.get("type"))
            )
        by_id[nid] = node

    link_ids = set()
    # link format: [link_id, origin_node, origin_slot, target_node, target_slot, type]
    incoming: dict[int, list] = {}
    outgoing: dict[int, list] = {}
    for link in links:
        if not isinstance(link, (list, tuple)) or len(link) < 5:
            report.findings.append(
                Finding("error", "malformed-link", f"link entry is malformed: {link!r}")
            )
            continue
        link_id, origin, _oslot, target, _tslot = link[:5]
        link_ids.add(link_id)
        outgoing.setdefault(origin, []).append(link)
        incoming.setdefault(target, []).append(link)
        for endpoint, role in ((origin, "origin"), (target, "target")):
            if endpoint not in by_id:
                report.findings.append(
                    Finding("error", "broken-link",
                            f"link {link_id} {role} node {endpoint} does not exist")
                )

    for node in nodes:
        nid, ntype = node.get("id"), node.get("type")
        mode = node.get("mode", MODE_ALWAYS)
        has_in = bool(incoming.get(nid))
        has_out = bool(outgoing.get(nid))

        if mode == MODE_BYPASS and has_in and has_out:
            report.findings.append(
                Finding("error", "bypass-in-active-path",
                        "bypassed node sits in the middle of an active path; "
                        "ComfyUI validation rejects links routed through "
                        "bypassed nodes. Rewire around it or enable it.",
                        nid, ntype)
            )
        elif mode == MODE_BYPASS and (has_in or has_out):
            report.findings.append(
                Finding("warning", "bypass-connected",
                        "bypassed node is still wired into the graph", nid, ntype)
            )
        if mode == MODE_NEVER and has_out:
            report.findings.append(
                Finding("warning", "muted-feeds-graph",
                        "muted (never) node still feeds other nodes; "
                        "downstream inputs will be missing at queue time",
                        nid, ntype)
            )
        if mode == MODE_ALWAYS and not has_in and not has_out and len(nodes) > 1:
            report.findings.append(
                Finding("info", "orphan-node",
                        "active node has no links; it still runs on every queue",
                        nid, ntype)
            )

        # inputs referencing link ids that do not exist
        for inp in node.get("inputs") or []:
            link_ref = inp.get("link") if isinstance(inp, dict) else None
            if link_ref is not None and link_ref not in link_ids:
                report.findings.append(
                    Finding("error", "missing-link-ref",
                            f"input '{inp.get('name')}' references link "
                            f"{link_ref}, which is not in the links table",
                            nid, ntype)
                )

        values = node.get("widgets_values") or []
        _collect_models_from_values(values, report, nid, ntype)
        _check_lora_strengths(values, report, nid, ntype)


def _audit_api(data: dict, report: Report) -> None:
    report.node_count = len(data)
    for nid, node in data.items():
        if not isinstance(node, dict):
            continue
        ntype = node.get("class_type")
        inputs = node.get("inputs") or {}
        for name, value in inputs.items():
            if isinstance(value, (list, tuple)) and len(value) == 2:
                ref = str(value[0])
                if ref not in data:
                    report.findings.append(
                        Finding("error", "broken-link",
                                f"input '{name}' references missing node {ref}",
                                nid, ntype)
                    )
                report.link_count += 1
            elif _looks_like_model(value):
                if value not in report.models:
                    report.models.append(value)
                if "strength" in name.lower() or "weight" in name.lower():
                    pass
        # LoRA strength by input name
        for name, value in inputs.items():
            if re.search(r"(strength|weight)", name, re.I) and isinstance(
                value, (int, float)
            ):
                if value > 1.0 or value < 0:
                    report.findings.append(
                        Finding("warning", "lora-strength",
                                f"input '{name}' is {value}, outside the usual "
                                "0..1 range", nid, ntype)
                    )


def audit_workflow(data: dict) -> Report:
    report = Report()
    if "nodes" in data:
        report.fmt = "ui"
        _audit_ui(data, report)
    elif data and all(isinstance(v, dict) and "class_type" in v for v in data.values()):
        report.fmt = "api"
        _audit_api(data, report)
    else:
        report.findings.append(
            Finding("error", "unknown-format",
                    "file is neither a ComfyUI UI workflow nor an API prompt")
        )
    report.models.sort()
    return report
