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

With ``object_info`` (from a running ComfyUI ``/object_info`` endpoint or a
saved copy of it), additionally:
  * node types the running ComfyUI does not know (missing custom nodes)
  * widget values that no longer fit the node's inputs -- the silent
    "shifted widget" failure where e.g. a sampler name lands in the
    scheduler field after a custom-node update

Checks (API format):
  * inputs referencing node ids that do not exist
  * model / LoRA files and LoRA strengths, as above
"""

from __future__ import annotations

import json
import re
import urllib.request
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



# Frontend-only node types that never appear in /object_info.
FRONTEND_ONLY_TYPES = {"Note", "MarkdownNote", "Reroute", "PrimitiveNode"}
WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN"}
# Extra UI-only value ComfyUI stores after a seed widget.
CONTROL_AFTER_GENERATE = {"fixed", "increment", "decrement", "randomize"}


def load_object_info(source: str) -> dict:
    """Load /object_info JSON from a local file or an http(s) URL."""
    if source.startswith(("http://", "https://")):
        with urllib.request.urlopen(source, timeout=15) as resp:
            data = json.load(resp)
    else:
        with open(source, encoding="utf-8") as fh:
            data = json.load(fh)
    if not isinstance(data, dict) or not data:
        raise ValueError("object_info does not contain a JSON object of node types")
    return data


def _widget_specs(node_info: dict) -> list[tuple[str, object]]:
    """Ordered (name, type) pairs for inputs ComfyUI renders as widgets.

    A combo input's type is the list of allowed values; link inputs have
    types like MODEL/CLIP/IMAGE and are skipped.
    """
    specs = []
    inputs = (node_info or {}).get("input") or {}
    for section in ("required", "optional"):
        for name, spec in (inputs.get(section) or {}).items():
            if not isinstance(spec, (list, tuple)) or not spec:
                continue
            type_ = spec[0]
            if isinstance(type_, list) or type_ in WIDGET_TYPES:
                specs.append((name, type_))
    return specs


def _value_fits(value, type_) -> bool:
    if isinstance(type_, list):  # combo: value must be one of the options
        return value in type_
    if type_ == "BOOLEAN":
        return isinstance(value, bool)
    if type_ == "INT":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_ == "FLOAT":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if type_ == "STRING":
        return isinstance(value, str)
    return True


def _check_widget_value(report, value, name, type_, specs, node_id, node_type):
    if _value_fits(value, type_):
        return
    hint = ""
    if isinstance(value, str):
        for other_name, other_type in specs:
            if other_name != name and isinstance(other_type, list) and value in other_type:
                hint = (f"; {value!r} is a valid value for '{other_name}', so the "
                        "widget values look shifted by one position")
                break
    expected = "one of " + "/".join(map(str, type_[:6])) if isinstance(type_, list) else type_
    report.findings.append(Finding(
        "error", "widget-type-mismatch",
        f"widget '{name}' holds {value!r}, expected {expected}{hint}",
        node_id, node_type))


def _audit_object_info(data: dict, report: Report, object_info: dict) -> None:
    if report.fmt == "ui":
        nodes = [(n.get("id"), n.get("type"), n) for n in data.get("nodes") or []]
    elif report.fmt == "api":
        nodes = [(nid, n.get("class_type"), n) for nid, n in data.items()
                 if isinstance(n, dict)]
    else:
        return

    missing: dict[str, list] = {}
    for nid, ntype, node in nodes:
        if not ntype or ntype in FRONTEND_ONLY_TYPES:
            continue
        if ntype not in object_info:
            missing.setdefault(ntype, []).append(nid)
            continue
        specs = _widget_specs(object_info[ntype])
        if not specs:
            continue
        if report.fmt == "api":
            inputs = node.get("inputs") or {}
            for name, type_ in specs:
                if name in inputs and not isinstance(inputs[name], (list, tuple)):
                    _check_widget_value(report, inputs[name], name, type_,
                                        specs, nid, ntype)
            continue
        values = node.get("widgets_values")
        if isinstance(values, dict):  # newer UI format: values by name
            for name, type_ in specs:
                if name in values:
                    _check_widget_value(report, values[name], name, type_,
                                        specs, nid, ntype)
            continue
        values = list(values or [])
        # Drop the UI-only control_after_generate value stored after a seed.
        aligned, spec_iter = [], iter(specs)
        for value in values:
            if aligned and isinstance(value, str) and value in CONTROL_AFTER_GENERATE \
                    and "seed" in aligned[-1][0]:
                continue
            spec = next(spec_iter, None)
            if spec is None:
                break
            aligned.append((spec[0], spec[1], value))
        if len(values) > len(specs) + 1 or (values and len(aligned) < len(specs)
                                            and len(values) < len(specs)):
            report.findings.append(Finding(
                "warning", "widget-count-mismatch",
                f"workflow stores {len(values)} widget value(s) but this "
                f"ComfyUI expects {len(specs)} widget(s); values may be shifted",
                nid, ntype))
        for name, type_, value in aligned:
            _check_widget_value(report, value, name, type_, specs, nid, ntype)

    for ntype, ids in sorted(missing.items()):
        report.findings.append(Finding(
            "error", "missing-custom-node",
            f"node type not present in this ComfyUI (missing custom node?); "
            f"used by node(s) {', '.join(map(str, ids))}",
            ids[0], ntype))

def audit_workflow(data: dict, object_info: dict | None = None) -> Report:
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
    if object_info:
        _audit_object_info(data, report, object_info)
    report.models.sort()
    return report
