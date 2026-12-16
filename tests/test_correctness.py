import pytest

from conv2d import ConvShape, build, make_conv2d, verify

SHAPES = [
    ConvShape(C=8, H=12, W=12, K=4),                      # 3x3, pad 1
    ConvShape(C=3, H=15, W=15, K=5, stride=2, pad=1),     # strided, odd size
    ConvShape(C=6, H=9, W=11, K=4, R=5, S=3, pad=2),      # non-square filter/input
    ConvShape(N=2, C=4, H=7, W=7, K=3, R=1, S=1, pad=0),  # 1x1, batch 2
]


@pytest.mark.parametrize("s", SHAPES, ids=str)
def test_naive(s):
    verify(build(make_conv2d(s)), s)


@pytest.mark.parametrize("s", SHAPES, ids=str)
def test_hand_schedules(s):
    from conv2d.schedules import all_variants
    for name, v in all_variants(make_conv2d(s), s).items():
        verify(build(v), s)


@pytest.mark.parametrize("s", SHAPES, ids=str)
def test_gpu_schedule_logic_on_cpu(s):
    """Same tiling / shared-memory structure as the CUDA schedules, minus thread
    bindings, executed on the CPU: checks the index math without a GPU."""
    from conv2d.gpu_schedules import all_gpu_variants
    for name, v in all_gpu_variants(make_conv2d(s), s, gpu=False).items():
        verify(build(v), s)


def test_gpu_kernels_compile():
    """Compile the real CUDA kernels for a T4 (sm_75). Needs NVRTC, not a GPU."""
    pytest.importorskip("cuda.bindings")
    import tvm
    from conv2d.gpu_schedules import all_gpu_variants, gpu_ablation_variants
    s = ConvShape()
    target = tvm.target.Target("nvidia/nvidia-t4")
    f = make_conv2d(s)
    for name, v in {**all_gpu_variants(f, s), **gpu_ablation_variants(f, s)}.items():
        tvm.compile(v.mod, target=target)


@pytest.mark.parametrize("s", SHAPES, ids=str)
def test_cpu_ablation_and_fusion(s):
    from conv2d.kernel import make_conv2d_bias_relu
    from conv2d.schedules import ablation_variants, fusion_variants
    for name, v in ablation_variants(make_conv2d(s), s).items():
        verify(build(v), s)
    for name, v in fusion_variants(make_conv2d_bias_relu(s), s).items():
        verify(build(v), s, bias_relu=True)


@pytest.mark.parametrize("s", SHAPES, ids=str)
def test_gpu_ablation_and_fusion_logic_on_cpu(s):
    from conv2d.gpu_schedules import gpu_ablation_variants, gpu_fusion_variants
    from conv2d.kernel import make_conv2d_bias_relu
    for name, v in gpu_ablation_variants(make_conv2d(s), s, gpu=False).items():
        verify(build(v), s)
    for name, v in gpu_fusion_variants(make_conv2d_bias_relu(s), s, gpu=False).items():
        verify(build(v), s, bias_relu=True)


def test_fused_gpu_kernel_is_one_launch():
    """Fused conv+bias+ReLU must compile to a single CUDA kernel (unfused: 3)."""
    pytest.importorskip("cuda.bindings")
    import tvm
    from conv2d.gpu_schedules import gpu_fusion_variants
    from conv2d.kernel import make_conv2d_bias_relu
    s = ConvShape()
    target = tvm.target.Target("nvidia/nvidia-t4")
    v = gpu_fusion_variants(make_conv2d_bias_relu(s), s)
    count = lambda sch: tvm.compile(sch.mod, target=target).mod.imports[0] \
        .inspect_source().count("__global__") // 2  # noqa: E731  (decl + def)
    assert count(v["conv+bias+relu fused"]) == 1
    assert count(v["conv+bias+relu unfused"]) == 3
