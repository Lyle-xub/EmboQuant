import pytest
import torch
from safetensors.torch import save_file

from emboquant import (
    ComputeConfig,
    RMSCrestRouter,
    FusedGateUpSliceLinear,
    FusedQKVSliceLinear,
    ResidualSliceLinear,
    SliceLayerConfig,
    pack_weights,
    prepare_producer,
    produce_into,
)
from emboquant.checkpoint import EmboQuantCheckpoint, audit_slice_banks
from emboquant.tuner import KernelChoice, ShapeKernelTuner


def test_stream_fused_projection_across_shards(tmp_path):
    ws = [torch.randn(h, 257).bfloat16() for h in (123, 37, 37)]
    refs = []
    for i, w in enumerate(ws):
        file = tmp_path / f"{i}.safetensors"
        save_file({"weight": w}, str(file))
        refs.append((file, "weight"))
    layer = FusedQKVSliceLinear.from_checkpoints(
        refs, widths=[len(w) for w in ws], config=SliceLayerConfig(chunk_rows=9)
    )
    one = pack_weights([torch.cat(ws)])
    for name in ("planes", "scales", "neg_sz", "palette"):
        assert torch.equal(getattr(one, name), getattr(layer, name))
    x = torch.randn(2, 5, 257, device="cuda", dtype=torch.bfloat16)
    q, k, v = layer(x)
    assert q.shape == (2, 5, 123) and k.shape == v.shape == (2, 5, 37)
    assert len({t.untyped_storage().data_ptr() for t in (q, k, v)}) == 1
    assert audit_slice_banks(layer)["banks"] == 1
    layer.shadow = {4: torch.ones(1, device="cuda")}
    with pytest.raises(ValueError, match="unregistered"):
        audit_slice_banks(layer)


@pytest.mark.parametrize("activation", ["geglu", "swiglu"])
def test_gated_projection_uses_strided_bf16_views(activation):
    torch.manual_seed(7)
    gate, up = (torch.randn(151, 256).bfloat16() for _ in range(2))
    down = ResidualSliceLinear(pack_weights([torch.randn(64, 151).bfloat16()]))
    layer = FusedGateUpSliceLinear(pack_weights((gate, up)), down, activation=activation)
    x = torch.randn(2, 5, 256, device="cuda", dtype=torch.bfloat16)
    plan = layer.prepare(x, down_options={"forced_bits": 4}, down_compute=ComputeConfig("skinny"))
    out = plan.run().clone()
    g, u = plan.gate_up.gemm.out.chunk(2, -1)
    assert plan.activation.x.data_ptr() == g.data_ptr() and plan.activation.x.stride(0) == 302
    reference = produce_into(
        prepare_producer(
            g.contiguous(),
            activation,
            aux=u.contiguous(),
            forced_bits=4,
            **KernelChoice("skinny").producer_options(),
        )
    )
    # Force the same backend across the reference and routed plan for this synthetic shape.
    ref = down.prepare(reference, compute=ComputeConfig("skinny")).run().view_as(out)
    torch.testing.assert_close(out, ref, rtol=0, atol=0)
    assert audit_slice_banks(layer)["banks"] == 2


def test_eight_query_router_and_anchor():
    obs = [
        {"a": torch.full((3, 4), float(i)), "b": torch.full((3, 4), 2.0 * i)} for i in range(1, 9)
    ]
    router = RMSCrestRouter.calibrate(obs)
    torch.testing.assert_close(router.thresholds[0].cpu(), torch.tensor([4.1, 6.2, 7.95]))
    x = torch.zeros(3, 128, device="cuda", dtype=torch.bfloat16)
    p = prepare_producer(x, **router.producer_options("a", anchor=True))
    z = prepare_producer(x, **router.producer_options("b"))
    produce_into(p)
    produce_into(z)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        produce_into(p)
        produce_into(z)
    graph.replay()
    assert router.route_bits.tolist() == [4, 2]
    router.force("a", 8)
    graph.replay()
    assert router.route_bits.tolist() == [8, 2]
    with pytest.raises(ValueError, match="eight"):
        RMSCrestRouter.calibrate(obs[:7])


def test_checkpoint_inventory_and_tuner(tmp_path):
    path = tmp_path / "test.safetensors"
    save_file(
        {
            "layer.weight": torch.randn(512, 512),
            "token_embedding.weight": torch.randn(128, 512),
            "norm.weight": torch.ones(512),
        },
        str(path),
    )
    store = EmboQuantCheckpoint.load([path])
    assert audit_slice_banks(store)["banks"] == 1
    assert store["token_embedding.weight"].dtype == torch.bfloat16
    shape = (10, 512, 512)
    a, b = KernelChoice("skinny"), KernelChoice("humming")
    tuner = ShapeKernelTuner()
    assert tuner.fit(shape, {a: [[10, 11]] * 4, b: [[5, 6]] * 4}) == b
    file = tmp_path / "profile.json"
    tuner.save(file)
    assert ShapeKernelTuner.load(file).choose(shape) == b
    p = prepare_producer(torch.zeros(10, 512, device="cuda", dtype=torch.bfloat16), fp4=False)
    assert tuner.choose(shape, producer=p) == a


def test_indexed_checkpoint_with_split_bias(tmp_path):
    import json

    from emboquant import load_weight
    from emboquant.slice_bank import resolve_weight_file

    a, b = tmp_path / "a.safetensors", tmp_path / "b.safetensors"
    q = torch.randn(256, 128).bfloat16()
    k = torch.randn(128, 128).half()
    v = torch.randn(128, 128).float()
    bias = torch.randn(256).bfloat16()
    save_file({"q.weight": q, "v.weight": v}, str(a))
    save_file({"k.weight": k, "q.bias": bias}, str(b))
    index = {"q.weight": a.name, "v.weight": a.name, "k.weight": b.name, "q.bias": b.name}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    refs = [(tmp_path, name + ".weight") for name in ("q", "k", "v")]
    fused = FusedQKVSliceLinear.from_checkpoints(refs)
    torch.testing.assert_close(fused.bias.cpu(), torch.cat([bias, torch.zeros(256).bfloat16()]))
    vec = torch.randn(10, 128, device="cuda", dtype=torch.bfloat16)
    parts = fused(vec, compute=ComputeConfig("skinny"))
    for ref, expected in zip(refs, parts, strict=True):
        layer = ResidualSliceLinear.from_checkpoint(*ref)
        torch.testing.assert_close(layer(vec, compute=ComputeConfig("skinny")), expected)
    store = EmboQuantCheckpoint.load([a, b])
    assert store["q.weight"].bias.data_ptr() == store["q.bias"].data_ptr()
    assert audit_slice_banks(store)["banks"] == 3
    assert resolve_weight_file(tmp_path, "k.weight") == b
    with pytest.raises(ValueError, match="one weight row"):
        load_weight(tmp_path, "q.weight", config=SliceLayerConfig(max_staging_bytes=16))


def test_store_rejects_hidden_weight_and_missing_shard(tmp_path):
    import json

    from emboquant.checkpoint import checkpoint_files

    file = tmp_path / "a.safetensors"
    save_file({"layer.weight": torch.randn(256, 128)}, str(file))
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(
        json.dumps({"weight_map": {"layer.weight": file.name, "b.weight": "b.safetensors"}})
    )
    with pytest.raises(FileNotFoundError):
        list(checkpoint_files(tmp_path))
    index.write_text(json.dumps({"weight_map": {"wrong.weight": file.name}}))
    with pytest.raises(ValueError, match="inventory"):
        list(checkpoint_files(index))
    index.write_text(json.dumps({"weight_map": {"layer.weight": file.name}}))
    store = EmboQuantCheckpoint.load(index)
    store.projections.spurious_bank = {2: torch.zeros(128, device="cuda")}
    with pytest.raises(ValueError, match="unregistered"):
        audit_slice_banks(store)
    del store.projections.spurious_bank
    store.register_parameter("shadow", torch.nn.Parameter(torch.zeros(128, device="cuda")))
    with pytest.raises(ValueError, match="parameters"):
        audit_slice_banks(store)
