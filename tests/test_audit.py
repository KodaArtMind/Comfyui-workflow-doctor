from comfyui_workflow_doctor.audit import audit_workflow


def ui(nodes, links):
    return {"nodes": nodes, "links": links}


def node(nid, ntype="KSampler", mode=0, widgets=None, inputs=None):
    return {
        "id": nid,
        "type": ntype,
        "mode": mode,
        "widgets_values": widgets or [],
        "inputs": inputs or [],
        "outputs": [],
    }


def test_bypass_in_active_path_is_error():
    data = ui(
        [node(1, "CheckpointLoaderSimple"), node(2, "LoraLoader", mode=4), node(3)],
        [[10, 1, 0, 2, 0, "MODEL"], [11, 2, 0, 3, 0, "MODEL"]],
    )
    report = audit_workflow(data)
    assert [f.code for f in report.errors] == ["bypass-in-active-path"]


def test_bypass_at_edge_is_only_warning():
    data = ui(
        [node(1), node(2, "PreviewImage", mode=4)],
        [[10, 1, 0, 2, 0, "IMAGE"]],
    )
    report = audit_workflow(data)
    assert not report.errors
    assert any(f.code == "bypass-connected" for f in report.warnings)


def test_broken_link_and_missing_ref():
    data = ui(
        [node(1, inputs=[{"name": "model", "link": 99}])],
        [[10, 1, 0, 42, 0, "MODEL"]],
    )
    codes = {f.code for f in audit_workflow(data).errors}
    assert codes == {"broken-link", "missing-link-ref"}


def test_models_and_lora_strength():
    data = ui(
        [
            node(1, "CheckpointLoaderSimple", widgets=["flux1-dev.safetensors"]),
            node(2, "LoraLoader", widgets=["style-lora.safetensors", 1.4, 1.0]),
        ],
        [[10, 1, 0, 2, 0, "MODEL"]],
    )
    report = audit_workflow(data)
    assert report.models == ["flux1-dev.safetensors", "style-lora.safetensors"]
    assert any(f.code == "lora-strength" for f in report.warnings)


def test_duplicate_node_id():
    report = audit_workflow(ui([node(1), node(1)], []))
    assert any(f.code == "duplicate-node-id" for f in report.errors)


def test_api_format_broken_ref():
    data = {
        "1": {"class_type": "CheckpointLoaderSimple",
              "inputs": {"ckpt_name": "model.safetensors"}},
        "2": {"class_type": "KSampler", "inputs": {"model": ["9", 0]}},
    }
    report = audit_workflow(data)
    assert report.fmt == "api"
    assert report.models == ["model.safetensors"]
    assert any(f.code == "broken-link" for f in report.errors)


def test_unknown_format():
    report = audit_workflow({"hello": "world"})
    assert any(f.code == "unknown-format" for f in report.errors)


import json
from pathlib import Path

from comfyui_workflow_doctor.audit import load_object_info

OBJECT_INFO = load_object_info(
    str(Path(__file__).parent / "object_info_sample.json"))


def test_object_info_missing_custom_node():
    data = ui([node(1, "CheckpointLoaderSimple",
                    widgets=["flux1-dev.safetensors"]),
               node(2, "FancyCustomNode"), node(3, "MarkdownNote")],
              [[10, 1, 0, 2, 0, "MODEL"]])
    report = audit_workflow(data, object_info=OBJECT_INFO)
    missing = [f for f in report.errors if f.code == "missing-custom-node"]
    assert [f.node_type for f in missing] == ["FancyCustomNode"]


def test_object_info_shifted_widget_sampler_in_scheduler():
    # sampler/scheduler values swapped, as after a custom-node update
    widgets = [42, "randomize", 20, 8.0, "normal", "euler", 1.0]
    report = audit_workflow(ui([node(1, widgets=widgets)], []),
                            object_info=OBJECT_INFO)
    mismatches = [f for f in report.errors
                  if f.code == "widget-type-mismatch"]
    assert len(mismatches) == 2
    assert any("shifted" in f.message for f in mismatches)


def test_object_info_clean_workflow_no_new_findings():
    widgets = [42, "fixed", 20, 8.0, "euler", "normal", 1.0]
    report = audit_workflow(ui([node(1, widgets=widgets)], []),
                            object_info=OBJECT_INFO)
    assert not [f for f in report.findings
                if f.code in ("widget-type-mismatch", "missing-custom-node",
                              "widget-count-mismatch")]


def test_object_info_api_format_named_inputs():
    data = {"1": {"class_type": "KSampler",
                  "inputs": {"seed": 1, "steps": 20, "cfg": 8.0,
                             "sampler_name": "karras", "scheduler": "normal",
                             "denoise": 1.0}},
            "2": {"class_type": "UnknownNode", "inputs": {}}}
    report = audit_workflow(data, object_info=OBJECT_INFO)
    codes = {f.code for f in report.errors}
    assert codes == {"widget-type-mismatch", "missing-custom-node"}


def test_without_object_info_nothing_changes():
    report = audit_workflow(ui([node(1, "FancyCustomNode")], []))
    assert not any(f.code == "missing-custom-node" for f in report.findings)
