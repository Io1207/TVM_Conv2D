"""2D convolution written directly in TensorIR (TVMScript, TVM >= 0.27).

Layout: input NCHW, weight OIHW (K, C, R, S), output NKPQ.

The kernel is split into two blocks on purpose:
  * "pad"  - materialises the zero-padded input
  * "conv" - the 7-deep reduction loop nest
Keeping padding as its own block means a schedule can later inline it,
cache it, or compute it at a tile of the conv loop nest.
"""

from dataclasses import dataclass

from tvm.script import tirx as T


@dataclass(frozen=True)
class ConvShape:
    N: int = 1      # batch
    C: int = 64     # input channels
    H: int = 56     # input height
    W: int = 56     # input width
    K: int = 64     # output channels
    R: int = 3      # filter height
    S: int = 3      # filter width
    stride: int = 1
    pad: int = 1
    dtype: str = "float32"

    @property
    def P(self) -> int:  # output height
        return (self.H + 2 * self.pad - self.R) // self.stride + 1

    @property
    def Q(self) -> int:  # output width
        return (self.W + 2 * self.pad - self.S) // self.stride + 1

    @property
    def flops(self) -> int:  # one multiply + one add per MAC
        return 2 * self.N * self.K * self.P * self.Q * self.C * self.R * self.S

    def __str__(self) -> str:
        return (f"N{self.N}_C{self.C}_H{self.H}_W{self.W}_K{self.K}_"
                f"R{self.R}S{self.S}_s{self.stride}_p{self.pad}")


def make_conv2d(s: ConvShape):
    """Return an unscheduled TensorIR PrimFunc for the given shape.

    The Python ints below are captured by the TVMScript parser as
    compile-time constants, so every shape gets its own specialised kernel.
    """
    N, C, H, W, K, R, S = s.N, s.C, s.H, s.W, s.K, s.R, s.S
    P, Q, stride, pad, dtype = s.P, s.Q, s.stride, s.pad, s.dtype
    Hp, Wp = H + 2 * pad, W + 2 * pad

    @T.prim_func(s_tir=True)
    def conv2d(
        data: T.Buffer((N, C, H, W), dtype),
        weight: T.Buffer((K, C, R, S), dtype),
        out: T.Buffer((N, K, P, Q), dtype),
    ):
        T.func_attr({"global_symbol": "conv2d", "tirx.noalias": True})
        # sblock_alloc_buffer (not alloc_buffer): in TVM 0.27 only block-level
        # allocations can be moved / re-scoped by schedule primitives.
        data_pad = T.sblock_alloc_buffer((N, C, Hp, Wp), dtype)

        # Zero padding. All four axes are spatial ("S").
        for n, c, h, w in T.grid(N, C, Hp, Wp):
            with T.sblock("pad"):
                vn, vc, vh, vw = T.axis.remap("SSSS", [n, c, h, w])
                data_pad[vn, vc, vh, vw] = T.if_then_else(
                    pad <= vh and vh < H + pad and pad <= vw and vw < W + pad,
                    data[vn, vc, vh - pad, vw - pad],
                    T.Cast(dtype, 0),
                )

        # out[n,k,p,q] = sum_{c,r,s} pad[n, c, p*stride + r, q*stride + s] * w[k,c,r,s]
        # n,k,p,q are spatial; c,r,s are reduction ("R") axes.
        for n, k, p, q, c, r, ss in T.grid(N, K, P, Q, C, R, S):
            with T.sblock("conv"):
                vn, vk, vp, vq, vc, vr, vs = T.axis.remap("SSSSRRR", [n, k, p, q, c, r, ss])
                with T.init():
                    out[vn, vk, vp, vq] = T.Cast(dtype, 0)
                out[vn, vk, vp, vq] = out[vn, vk, vp, vq] + (
                    data_pad[vn, vc, vp * stride + vr, vq * stride + vs]
                    * weight[vk, vc, vr, vs]
                )

    return conv2d


def make_conv2d_bias_relu(s: ConvShape):
    """conv2d followed by a per-channel bias add and ReLU, as three separate blocks.

        conv_out[n,k,p,q] = conv2d(data, weight)
        bias_out[n,k,p,q] = conv_out[n,k,p,q] + bias[k]
        out[n,k,p,q]      = max(bias_out[n,k,p,q], 0)

    Unscheduled, this is what a framework running one operator at a time does:
    each stage writes a full N*K*P*Q tensor to memory and the next reads it back.
    A schedule can fuse bias + ReLU into the conv's final write instead
    (see fusion.py).
    """
    N, C, H, W, K, R, S = s.N, s.C, s.H, s.W, s.K, s.R, s.S
    P, Q, stride, pad, dtype = s.P, s.Q, s.stride, s.pad, s.dtype
    Hp, Wp = H + 2 * pad, W + 2 * pad

    @T.prim_func(s_tir=True)
    def conv2d(
        data: T.Buffer((N, C, H, W), dtype),
        weight: T.Buffer((K, C, R, S), dtype),
        bias: T.Buffer((K,), dtype),
        out: T.Buffer((N, K, P, Q), dtype),
    ):
        T.func_attr({"global_symbol": "conv2d", "tirx.noalias": True})
        data_pad = T.sblock_alloc_buffer((N, C, Hp, Wp), dtype)
        conv_out = T.sblock_alloc_buffer((N, K, P, Q), dtype)
        bias_out = T.sblock_alloc_buffer((N, K, P, Q), dtype)

        for n, c, h, w in T.grid(N, C, Hp, Wp):
            with T.sblock("pad"):
                vn, vc, vh, vw = T.axis.remap("SSSS", [n, c, h, w])
                data_pad[vn, vc, vh, vw] = T.if_then_else(
                    pad <= vh and vh < H + pad and pad <= vw and vw < W + pad,
                    data[vn, vc, vh - pad, vw - pad],
                    T.Cast(dtype, 0),
                )

        for n, k, p, q, c, r, ss in T.grid(N, K, P, Q, C, R, S):
            with T.sblock("conv"):
                vn, vk, vp, vq, vc, vr, vs = T.axis.remap("SSSSRRR", [n, k, p, q, c, r, ss])
                with T.init():
                    conv_out[vn, vk, vp, vq] = T.Cast(dtype, 0)
                conv_out[vn, vk, vp, vq] = conv_out[vn, vk, vp, vq] + (
                    data_pad[vn, vc, vp * stride + vr, vq * stride + vs]
                    * weight[vk, vc, vr, vs]
                )

        for n, k, p, q in T.grid(N, K, P, Q):
            with T.sblock("bias"):
                vn, vk, vp, vq = T.axis.remap("SSSS", [n, k, p, q])
                bias_out[vn, vk, vp, vq] = conv_out[vn, vk, vp, vq] + bias[vk]

        for n, k, p, q in T.grid(N, K, P, Q):
            with T.sblock("relu"):
                vn, vk, vp, vq = T.axis.remap("SSSS", [n, k, p, q])
                out[vn, vk, vp, vq] = T.max(bias_out[vn, vk, vp, vq], T.Cast(dtype, 0))

    return conv2d
