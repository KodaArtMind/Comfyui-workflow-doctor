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
