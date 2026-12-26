"""FlashVSR+ (streaming, turbo) with less work around the model, for pano_upscale.py. Same picture:
  - norm, rotary embedding and window order of q and k in one pass (FlashVSR+: twenty passes over the tokens, half of them in float64), the angles only once per chunk
  - at the size of a strip the top-k choice of windows always takes every window within reach (checked for every size, else the old code runs): it is not computed
  - the kernel finds the windows by itself, without a list of them
  - old and new keys stay where they are; only what the next chunk needs is copied, once"""
import math
from functools import lru_cache
import torch, torch.nn.functional as F
import triton, triton.language as tl

@triton.jit
def _turn(x_ptr, r_ptr, w_ptr, cos_ptr, sin_ptr, o_ptr, S, H, W, ROPE: tl.constexpr):
    """One token: 12 heads of 64 pairs"""
    s = tl.program_id(0); i = tl.arange(0, 2048)                                                         # Triton wants powers of two: 16 heads, 4 of them empty
    x = tl.load(x_ptr + s * 1536 + i, mask=i < 1536, other=0.).to(tl.float32); r = tl.load(r_ptr + s)
    x = ((x * r).to(tl.bfloat16).to(tl.float32) * tl.load(w_ptr + i, mask=i < 1536, other=0.).to(tl.float32)).to(tl.bfloat16)
    x = tl.reshape(x, (16, 128)); h = tl.arange(0, 16); d = tl.arange(0, 128); at = s
    if ROPE:
        f = s // (H * W); y = (s // W) % H; c = s % W; p = tl.arange(0, 64)
        a, b = tl.split(tl.reshape(x, (16, 64, 2))); a = a.to(tl.float32).to(tl.float64); b = b.to(tl.float32).to(tl.float64)
        co = tl.load(cos_ptr + s * 64 + p)[None, :]; si = tl.load(sin_ptr + s * 64 + p)[None, :]
        x = tl.reshape(tl.join((a * co - b * si).to(tl.float32).to(tl.bfloat16), (b * co + a * si).to(tl.float32).to(tl.bfloat16)), (16, 128))
        at = (((f // 2) * (H // 8) + y // 8) * (W // 8) + c // 8) * 128 + (f % 2) * 64 + (y % 8) * 8 + c % 8
    tl.store(o_ptr + (h[:, None] * S + at) * 128 + d[None, :], x, mask=h[:, None] < 12)

@triton.jit
def _add(q, k_ptr, v_ptr, T, R, C, r0, nr, c0, nc, m, l, acc, N: tl.constexpr):
    cut: tl.constexpr = 128 // N; n = tl.arange(0, N); d = tl.arange(0, 128)
    for i in tl.range(0, T * nr * nc * cut):
        j = i // cut; b = ((j // (nr * nc)) * R + r0 + (j // nc) % nr) * C + c0 + j % nc; at = b * 16384 + ((i % cut) * N + n[:, None]) * 128 + d[None, :]
        k = tl.load(k_ptr + at); v = tl.load(v_ptr + at); s = tl.dot(q, tl.trans(k)) * 0.08838834764831845
        new = tl.maximum(m, tl.max(s, axis=1)); a = tl.exp(m - new); p = tl.exp(s - new[:, None]); l = l * a + tl.sum(p, axis=1); acc = acc * a[:, None] + tl.dot(p.to(tl.bfloat16), v).to(tl.float32); m = new
    return m, l, acc

@triton.jit
def _attend(q_ptr, kc_ptr, vc_ptr, kn_ptr, vn_ptr, o_ptr, TC, R, C, reach, M: tl.constexpr, N: tl.constexpr):
    pid = tl.program_id(0); z = R * C; s = pid % z; g = (pid // z) % (256 // M); h = pid // (z * (256 // M)); row = s // C; col = s % C; half = reach // 2
    r0 = tl.maximum(row - half, 0); nr = tl.minimum(row - half + reach, R) - r0; c0 = tl.maximum(col - half, 0); nc = tl.minimum(col - half + reach, C) - c0
    m = g * M + tl.arange(0, M); at = ((h * 2 + m[:, None] // 128) * z + s) * 16384 + (m[:, None] % 128) * 128 + tl.arange(0, 128)[None, :]; q = tl.load(q_ptr + at)
    top = tl.full((M,), float('-inf'), tl.float32); l = tl.zeros((M,), tl.float32); acc = tl.zeros((M, 128), tl.float32)
    top, l, acc = _add(q, kc_ptr + h * TC * z * 16384, vc_ptr + h * TC * z * 16384, TC, R, C, r0, nr, c0, nc, top, l, acc, N)
    top, l, acc = _add(q, kn_ptr + h * 2 * z * 16384, vn_ptr + h * 2 * z * 16384, 2, R, C, r0, nr, c0, nc, top, l, acc, N)
    tl.store(o_ptr + at, acc / l[:, None])

KERNEL = dict(M=128, N=128, num_warps=8, num_stages=3)

@lru_cache(2)
def angles(shape, offset):
    from models.embeddings import rope_angles_3d
    a = rope_angles_3d(shape, 128, torch.device('cuda'), temporal_offset=offset).double(); return a.cos().contiguous(), a.sin().contiguous()

@lru_cache(16)
def all_taken(R, C, reach, T, topk):
    one = lambda n: sum(min(k - reach // 2 + reach, n) - max(k - reach // 2, 0) for k in range(n)); return 2 * one(R) * one(C) * T <= min(2 * R * C * R * C * T - 1, topk)

def normed(x, norm, shape=None, offset=0):
    """bf16 [1, tokens, 1536] -> [1, 12, tokens, 128]; with a shape turned and in the order of the windows"""
    n = x.shape[1]; o = torch.empty(1, 12, n, 128, dtype=x.dtype, device=x.device); c, s = angles(shape, offset) if shape else (x, x); H, W = shape[1:] if shape else (0, 0)
    x = x.contiguous(); r = torch.cat([torch.rsqrt(y.float().pow_(2).mean(-1) + norm.eps) for y in x[0].split(1 << 16)])        # by PyTorch, so its sums are the same to the last bit
    _turn[(n,)](x, r, norm.weight, c, s, o, n, H, W, ROPE=shape is not None, num_warps=8); return o

def patch(A):
    """A: models.attention"""
    slow = A.BlockSparseSelfAttention._forward_stream_impl
    def attend(self, x, runtime, *, use_cache, cache_temporal_windows=None):
        T, H, W = shape = runtime.token_shape; R, C = H // 8, W // 8; z = R * C; reach = self._stream_local_range(); old = runtime.stream_cache if use_cache else None; tc = old[0].shape[2] // z if old else 0
        if not (len(x) == 1 and T == 4 and H % 8 == W % 8 == 0 and x.dtype == torch.bfloat16 and reach and self.config.kernel == 'triton_block_sparse' and runtime.stream_block_size == 2 and tuple(self.config.sparse.window_size) == (2, 8, 8)
                and all_taken(R, C, reach, tc + 2, runtime.stream_topk)): return slow(self, x, runtime, use_cache=use_cache, cache_temporal_windows=cache_temporal_windows)
        q = normed(self.q(x), self.norm_q, shape, runtime.temporal_offset); k = normed(self.k(x), self.norm_k, shape, runtime.temporal_offset).view(1, 12, 2 * z, 128, 128)
        v = self.v(x).view(2, 2, R, 8, C, 8, 12, 128).permute(6, 0, 2, 4, 1, 3, 5, 7).reshape(1, 12, 2 * z, 128, 128); o = torch.empty_like(q); kc, vc = old if old else (k, v)
        _attend[(12 * z * (256 // KERNEL['M']),)](q, kc, vc, k, v, o, tc, R, C, reach, **KERNEL); del q
        o = self.o(o.view(12, 2, R, C, 2, 8, 8, 128).permute(1, 4, 2, 5, 3, 6, 0, 7).reshape(1, T * H * W, 1536))
        if not (use_cache and runtime.stream_write_cache): return o, None
        n = min(max(int(runtime.stream_cache_blocks if cache_temporal_windows is None else cache_temporal_windows), 1), tc + 2)
        return o, tuple(b[:, :, (2 - n) * z:].clone() if n <= 2 else torch.cat([a[:, :, (tc + 2 - n) * z:], b], 2) for a, b in ((kc, k), (vc, v)))
    A.BlockSparseSelfAttention._forward_stream_impl = attend
    def cross(self, x, context, context_mask=None):
        b, n, d = x.shape; assert b == 1 and context_mask is None; heads = lambda y: y.view(1, -1, self.num_heads, self.head_dim).transpose(1, 2)
        return self.o(F.scaled_dot_product_attention(normed(self.q(x), self.norm_q), heads(self.norm_k(self.k(context))), heads(self.v(context))).transpose(1, 2).reshape(1, n, d))
    from inference.decoders.tiny import DecodeResult, TinyDecoder
    def segment(self, latents, lq_video, *, first=False):
        """Frame by frame as before, but its memory (2.8 GB) and the frames stay on the card: they went to the CPU and back for every 32 frames"""
        if first: self.reset()
        z = latents.cuda().to(next(self.module.parameters()).dtype); out = []
        for k in range(0, z.shape[2], 4):
            y = z[:, :, k:k + 4]; a, b = max(4 * k - 3 * first, 0), 4 * (k + y.shape[2]) - 3 * first
            out.append(self.module.decode_video(y.transpose(1, 2), parallel=False, show_progress_bar=False, cond=lq_video[:, :, a:b].to(z)).transpose(1, 2))
        self.last_execution_mode = 'serial'; return DecodeResult(torch.cat(out, 2).mul_(2).sub_(1), None)
    fast = attend, cross, torch.inference_mode()(segment); was = slow, A.CrossAttention.forward, TinyDecoder.decode_stream_segment
    def use(new): A.BlockSparseSelfAttention._forward_stream_impl, A.CrossAttention.forward, TinyDecoder.decode_stream_segment = fast if new else was
    use(True); return use
