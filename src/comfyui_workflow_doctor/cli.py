"""Command line interface: comfyui-workflow-doctor <workflow.json> [...]"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .audit import audit_workflow, load_object_info, load_workflow


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="comfyui-workflow-doctor",
        description="Audit ComfyUI workflow JSON files for problems that "
        "break runs: bypassed nodes in active paths, broken links, "
        "missing model references, out-of-range LoRA strengths.",
    )
    parser.add_argument("workflows", nargs="+", help="workflow .json files")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument(
        "--models-dir",
        metavar="DIR",
        help="ComfyUI models/ folder; report which expected model files "
        "are not found under it",
    )
    parser.add_argument(
        "--object-info",
        metavar="FILE_OR_URL",
        help="saved /object_info JSON file, or URL of a running ComfyUI "
        "(e.g. http://127.0.0.1:8190/object_info); also report missing "
        "custom nodes and shifted/incompatible widget values",
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)

    object_info = None
    if args.object_info:
        try:
            object_info = load_object_info(args.object_info)
        except Exception as exc:  # file, network or JSON problem
            print(f"--object-info: cannot load {args.object_info}: {exc}",
                  file=sys.stderr)
            return 2

    exit_code = 0
    payload = []
    for path in args.workflows:
        try:
            data = load_workflow(path)
        except (OSError, ValueError) as exc:
            print(f"{path}: cannot read workflow: {exc}", file=sys.stderr)
            exit_code = 2
            continue
        report = audit_workflow(data, object_info=object_info)

        missing = []
        if args.models_dir:
            root = Path(args.models_dir)
            present = {p.name for p in root.rglob("*") if p.is_file()}
            missing = [m for m in report.models if Path(m).name not in present]
            for m in missing:
                report.findings.append(
                    _missing_finding(m)
                )

        if report.errors:
            exit_code = max(exit_code, 1)

        if args.json:
            payload.append(
                {
                    "file": path,
                    "format": report.fmt,
                    "nodes": report.node_count,
                    "links": report.link_count,
                    "models": report.models,
                    "missing_models": missing,
                    "findings": [
                        {
                            "severity": f.severity,
                            "code": f.code,
                            "message": f.message,
                            "node_id": f.node_id,
                            "node_type": f.node_type,
                        }
                        for f in report.findings
                    ],
                }
            )
        else:
            print(f"== {path} ({report.fmt} format, {report.node_count} nodes, "
                  f"{report.link_count} links)")
            if report.models:
                print(f"   models expected ({len(report.models)}):")
                for m in report.models:
                    mark = "  MISSING" if m in missing else ""
                    print(f"     - {m}{mark}")
            if not report.findings:
                print("   OK: no problems found")
            for finding in report.findings:
                print("  " + finding.render())
            print(f"   -> {len(report.errors)} error(s), "
                  f"{len(report.warnings)} warning(s)")

    if args.json:
        print(json.dumps(payload, indent=2))
    return exit_code


def _missing_finding(model: str):
    from .audit import Finding

    return Finding(
        "error", "missing-model",
        f"model file not found under models dir: {model}",
    )


if __name__ == "__main__":
    raise SystemExit(main())
