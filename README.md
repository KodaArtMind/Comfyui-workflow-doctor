# comfyui-workflow-doctor

**Find out why a ComfyUI workflow will fail *before* you queue it.**

Workflows shared by the community break in predictable ways: a bypassed
node left in the middle of an active path (ComfyUI validation rejects
links routed through bypassed nodes), links pointing at nodes that no
longer exist, model files you do not have, LoRA strengths that quietly
destroy identity. `comfyui-workflow-doctor` audits the workflow JSON and
tells you, in plain language, what is wrong and where.

```console
$ comfyui-workflow-doctor H3_UltraRaissa.json
== H3_UltraRaissa.json (ui format, 145 nodes, 109 links)
   models expected (12):
     - Minimax-h3_Singularity_ref2va_Pruned_v1.3_int8.safetensors
     - h3_character_swap_pro4500_1000.safetensors
     - ...
  ERROR   bypass-in-active-path [node 115 VAEDecodeAudio]: bypassed node
          sits in the middle of an active path; ComfyUI validation rejects
          links routed through bypassed nodes. Rewire around it or enable it.
   -> 14 error(s), 34 warning(s)
```

## Install

```bash
pip install git+https://github.com/KodaArtMind/Comfyui-workflow-doctor
```

(PyPI package coming soon.) No dependencies beyond Python 3.10+.

Note: this is a standalone CLI that audits workflow JSON before you run it —
not a ComfyUI custom node.

## Usage

```bash
# audit one or more workflows (UI or API format, auto-detected)
comfyui-workflow-doctor workflow.json another.json

# also check which expected model files are missing from your models/ tree
comfyui-workflow-doctor workflow.json --models-dir ~/ComfyUI/models

# machine-readable output for scripts and CI
comfyui-workflow-doctor workflow.json --json

# also compare against a running ComfyUI: report custom nodes it does
# not have installed and widget values that no longer fit a node's
# inputs (the silent "shifted widget" failure, e.g. a sampler name
# landing in the scheduler field after a custom-node update)
comfyui-workflow-doctor workflow.json --object-info http://127.0.0.1:8188/object_info

# ...or against a saved copy of /object_info, fully offline
comfyui-workflow-doctor workflow.json --object-info object_info.json
```

Exit code is `1` when errors are found, so it drops straight into CI or a
pre-commit hook for workflow repositories.

## What it checks

| Check | Severity | Why it matters |
|---|---|---|
| `bypass-in-active-path` | error | Bypassed node wired between two active nodes; queue validation fails |
| `broken-link` / `missing-link-ref` | error | Links to nodes or link ids that do not exist |
| `duplicate-node-id` | error | Corrupted or hand-merged workflow files |
| `missing-model` | error | Expected `.safetensors`/`.gguf`/… not under `--models-dir` |
| `bypass-connected` | warning | Bypassed node still wired into the graph |
| `muted-feeds-graph` | warning | Muted node feeding downstream inputs |
| `lora-strength` | warning | LoRA strength outside 0..1 (identity drift territory) |
| `orphan-node` | info | Active node with no links still runs every queue |
| `missing-custom-node` | error | Node type absent from `--object-info` (custom node not installed) |
| `widget-type-mismatch` | error | Widget value does not fit its input (shifted values included) |
| `widget-count-mismatch` | warning | Stored widget count differs from what this ComfyUI expects |

Both ComfyUI formats are supported: saved UI workflows
(`{"nodes": [...], "links": [...]}`) and API prompts
(`{"1": {"class_type": ...}}`).

## Why

This tool exists because a real 145-node video workflow kept failing
validation for a reason nobody could see in the graph: bypassed nodes
sitting in the middle of active paths. The graph *looked* fine. The JSON
knew better. Now the JSON can just tell you.

## Contributing

New checks are very welcome — see [CONTRIBUTING.md](CONTRIBUTING.md).
If a workflow failed on you in a way the doctor did not warn about,
please open an issue with a minimal example.

## License

MIT
