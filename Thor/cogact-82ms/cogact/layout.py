"""Static module groups and preferred branches for the released CogACT-Base architecture."""

WIDTHS = (2, 4, 6, 8)


def backbone_blocks(config):
    groups = (
        ("vlm.vision_backbone.dino_featurizer.blocks", "dino"),
        ("vlm.vision_backbone.siglip_featurizer.blocks", "siglip"),
        ("vlm.llm_backbone.llm.model.layers", "language"),
    )
    for prefix, family in groups:
        for index, preferred in enumerate(config["preferred_widths"][family]):
            yield f"{prefix}.{index}", family, preferred


def route_labels(config):
    return [name for name, _, _ in backbone_blocks(config)] + [f"denoise.{i}" for i in range(10)]


def projection_plan(config):
    banks = []
    def add(members, depths):
        banks.append({"members": list(members), "depths": list(depths)})

    for block, family, preferred in backbone_blocks(config):
        if family == "language":
            continue
        for suffix in ("attn.qkv", "attn.proj", "mlp.fc1", "mlp.fc2"):
            add([f"{block}.{suffix}"], [preferred])
    for index in (0, 2, 4):
        add([f"vlm.projector.projector.{index}"], [8])
    for block, family, preferred in backbone_blocks(config):
        if family == "language":
            for suffixes in (("self_attn.q_proj","self_attn.k_proj","self_attn.v_proj"),("self_attn.o_proj",),
                             ("mlp.gate_proj","mlp.up_proj"),("mlp.down_proj",)):
                add([f"{block}.{s}" for s in suffixes], [preferred])
    add(["vlm.llm_backbone.llm.lm_head"], [8])
    for suffix in ("x_embedder.linear", "t_embedder.mlp.0", "t_embedder.mlp.2", "z_embedder.linear"):
        add([f"action_model.net.{suffix}"], WIDTHS)
    for i in range(12):
        for suffix in ("attn.qkv","attn.proj","mlp.fc1","mlp.fc2"):
            add([f"action_model.net.blocks.{i}.{suffix}"], WIDTHS)
    add(["action_model.net.final_layer.linear"], WIDTHS)
    return {"declared_banks": banks}
