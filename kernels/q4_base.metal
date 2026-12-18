// Qwen4-35B-A3B kernels 的共用工具。每個 q4 library 的原始碼前面接這個檔（q4_kernels.c 組合），
// 所以這裡只有 inline 函式與巨集、沒有 kernel。數值定義照 qwenark（src/kq、src/kops）：
//   - 整數 GEMM：activation 每 64 個值一個 scale、三片 int8（kq_qact.cuh）；每區塊（Q8_0 32 個值、S8_K 64 個值）
//     各片的整數和是精確的，G = (S1·254 + S2)·254 + S3，acc = fmaf(G, scale, acc) 依區塊順序（kq_gemm_i8.cu）
//   - FWHT-128：正規化 Sylvester Walsh–Hadamard ×1/√128，蝶形順序同 Strata / qwenark common.cuh 的 fwht128_warp
//   - fast-math（MTLMathModeFast）會重排與合併乘加：決定逐位元的中間值用 q4_pin（經過一次 simd_shuffle，
//     同 hyper_gg.metal 的 gh_pin）釘住，或寫成明確的 fma()
#include <metal_stdlib>
using namespace metal;

#define Q4_EPS 1e-6f

// ---------------------------------------------------------------- 型別轉換
inline float q4_h2f(ushort u) { return float(as_type<half>(u)); }
inline ushort q4_f2h(float f) { return as_type<ushort>(half(f)); }
// BF16 → float（精確）：一個 uint 兩個值，低位在前（同 hyper_gg.metal 的 bf_lo / bf_hi）
inline float q4_bf_lo(uint u) { return as_type<float>(u << 16); }
inline float q4_bf_hi(uint u) { return as_type<float>(u & 0xffff0000u); }
inline float q4_bf2f(ushort u) { return as_type<float>(uint(u) << 16); }
inline ushort q4_f2bf(float f) { uint u = as_type<uint>(f); return ushort((u + 0x7fffu + ((u >> 16) & 1u)) >> 16); }

inline float q4_silu(float x) { return x / (1.0f + exp(-x)); }
inline float q4_sigm(float x) { return 1.0f / (1.0f + exp(-x)); }

// 釘住運算順序：fast-math 下中間值經過一次 simd_shuffle（自己的 lane）編譯器就不能再重排（同 gh_pin）
inline float q4_pin(float v, ushort lane) { return simd_shuffle(v, lane); }

// ---------------------------------------------------------------- 整數 GEMM 的數值
// int32 → float（|v| < 2^22 時精確，不用 I2F：2^22 的尾數加法；同 kq_gemm_i8.cu 的 i2f<1>）
inline float q4_i2f(int v) { return as_type<float>(v + 0x4B400000) - 12582912.0f; }
// 整數和的一步（G = (S1·254 + S2)·254 + S3；kq_gemm_i8.cu 的 gsum<3> 與 kq_sxmoe.cuh 的 sx_gsum 都是這個鏈）：
//   三片 sxmoe：q4_gsum3(q4_gsum3(S1, S2), S3)；dense GEMM 先用 int32 算 ia = s1·254 + s2 再 q4_gsum3(ia, S3)
// (float)ia 是 I2F（ia 可能超過 2^22）；q4_i2f(ib) 是快速轉換（|ib| < 2^22，跟 (float)ib 逐位元相同）。
// 兩片（量測用 KQ_QX_NS = 2）：G = (float)(s1·254 + s2)，直接用 (float)、不用 q4_i2f
inline float q4_gsum3(int ia, int ib) { return fma((float)ia, 254.0f, q4_i2f(ib)); }

// ---------------------------------------------------------------- S_K superblock（Ultra；kq_dec.cuh）
// 一塊 256 個值 / 262 位元組：fp16 D、4 個 u8 子 scale u[g]（各管 64 個值）、payload pl = b + 6。
// eff = D·(u / 255)（IEEE 除法；div255 對 u = 0…255 逐位元相同）
inline float q4_div255(float u) {
    const float r = 1.0f / 255.0f;
    const float q = u * r;
    return fma(fma(-q, 255.0f, u), r, q);
}
inline float q4_s_eff(device const uchar *b, uint gq) {
    return q4_h2f(ushort(b[0] | (b[1] << 8))) * q4_div255(float(b[2 + gq]));
}
// 4 個位元 → 4 個位元組的第 0 位元（sp1）；4 個 2 位元欄位 → 4 個位元組的第 0–1 位元（sp2）
inline uint q4_sp1(uint x) { return (x * 0x00204081u) & 0x01010101u; }
inline uint q4_sp2(uint x) { return (x & 3u) | ((x & 0xcu) << 6) | ((x & 0x30u) << 12) | ((x & 0xc0u) << 18); }
// 值組 o（值 8o…8o + 7）的 8 個原始整數 → 兩個 32 位元字（sraw 的 C = 8 情形：S8_K 的 int8 位元原樣）。
// 其他 code 在 q4_moe.metal 用 sp1 / sp2 與 e8p codebook 組出（sraw<C>：3 = 2 位元＋第 3 位元、4–6 = 4 位元（＋第 5、5–6 位元）、
// 7 = 查 e8p_tab）；dense 路徑（kq_gemm、matvec 的 MVS<8>）只用 C = 8
inline uint2 q4_sraw8(device const uchar *pl, uint o) { // C = 8：int8 原樣
    const uint w0 = uint(pl[8 * o]) | (uint(pl[8 * o + 1]) << 8) | (uint(pl[8 * o + 2]) << 16) | (uint(pl[8 * o + 3]) << 24);
    const uint w1 = uint(pl[8 * o + 4]) | (uint(pl[8 * o + 5]) << 8) | (uint(pl[8 * o + 6]) << 16) | (uint(pl[8 * o + 7]) << 24);
    return uint2(w0, w1);
}
// code 3–6 的 half（值 = q − half）；7（±|q|）與 8（int8）沒有 half 偏移（同 kq_dec.cuh 的 SK<C>::half）
#define Q4_SK_HALF(C) ((C) == 3 ? 3.5f : (C) == 4 ? 7.5f : (C) == 5 ? 15.5f : (C) == 6 ? 31.5f : 0.0f)

// ---------------------------------------------------------------- activation 量化（kq_qact.cuh 的 kq_qx_put4）
// 一個 warp 的前、後 16 個 lane 各 4 個連續值，各是一組 64 個值。o = 這個 lane 第一個值的位置（列·K + k，4 的倍數）。
// 整個 warp 都要呼叫。每組：am = max|x|、inv = 127 / am、q1 = rint(x·inv)、e = (x·inv − q1)·254、q2 = rint(e)、
// q3 = rint((e − q2)·254)、xs = am / (127·254·254)。x ≈ ((q1·254 + q2)·254 + q3)·xs
inline void q4_qx_put4(device int8_t *q1, device int8_t *q2, device int8_t *q3, device float *xs, thread const float v[4], uint lane,
                       ulong o) {
    float am = fmax(fmax(fabs(v[0]), fabs(v[1])), fmax(fabs(v[2]), fabs(v[3])));
#pragma unroll
    for (uint m = 8; m; m >>= 1) am = max(am, simd_shuffle_xor(am, m));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    constexpr float MG = 12582912.0f; // 1.5·2^23：|u| < 2^22 時 u + MG 捨入到整數（同 rintf），位元的低 8 位 = 整數的 int8
    uint b1[4], b2[4], b3[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float u = q4_pin(v[k] * inv, lane); // 釘住：不被併成 fma(v, inv, MG)
        const float m1 = u + MG, r1 = m1 - MG;
        const float e = q4_pin((u - r1) * 254.0f, lane);
        const float m2 = e + MG, r2 = m2 - MG;
        const float m3 = q4_pin((e - r2) * 254.0f, lane) + MG;
        b1[k] = as_type<uint>(m1);
        b2[k] = as_type<uint>(m2);
        b3[k] = as_type<uint>(m3);
    }
    const uint p1 = (b1[0] & 255u) | ((b1[1] & 255u) << 8) | ((b1[2] & 255u) << 16) | ((b1[3] & 255u) << 24);
    const uint p2 = (b2[0] & 255u) | ((b2[1] & 255u) << 8) | ((b2[2] & 255u) << 16) | ((b2[3] & 255u) << 24);
    const uint p3 = (b3[0] & 255u) | ((b3[1] & 255u) << 8) | ((b3[2] & 255u) << 16) | ((b3[3] & 255u) << 24);
    *(device uint *)(q1 + o) = p1;
    *(device uint *)(q2 + o) = p2;
    if (q3) *(device uint *)(q3 + o) = p3;
    if ((lane & 15u) == 0u) xs[o >> 6] = am / (127.0f * 254.0f * 254.0f);
}

// ---------------------------------------------------------------- FWHT-128（qwenark common.cuh 的 fwht128_warp）
// 正規化 Sylvester Walsh–Hadamard（×1/√128，自反）：warp 的 lane l 持有 128 個元素裡的 4l…4l + 3。
// 蝶形順序與正規化的位置照 Strata：跨度 h = 1、2（暫存器內）、4…64（shuffle），每對 (a, b) → (a + b, a − b)，
// 最後才 ×1/√128。整個 SIMD group 都要呼叫。
#define Q4_FWHT_NORM 0.08838834764831845f // 1 / √128
inline void q4_fwht128(thread float &v0, thread float &v1, thread float &v2, thread float &v3, uint lane) {
    {
        const float a = v0, b = v1;
        v0 = a + b;
        v1 = a - b;
    }
    {
        const float a = v2, b = v3;
        v2 = a + b;
        v3 = a - b;
    }
    {
        const float a = v0, b = v2;
        v0 = a + b;
        v2 = a - b;
    }
    {
        const float a = v1, b = v3;
        v1 = a + b;
        v3 = a - b;
    }
#pragma unroll
    for (uint mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0u;
        const float o0 = simd_shuffle_xor(v0, mask);
        const float o1 = simd_shuffle_xor(v1, mask);
        const float o2 = simd_shuffle_xor(v2, mask);
        const float o3 = simd_shuffle_xor(v3, mask);
        v0 = hi ? o0 - v0 : v0 + o0;
        v1 = hi ? o1 - v1 : v1 + o1;
        v2 = hi ? o2 - v2 : v2 + o2;
        v3 = hi ? o3 - v3 : v3 + o3;
    }
    v0 *= Q4_FWHT_NORM;
    v1 *= Q4_FWHT_NORM;
    v2 *= Q4_FWHT_NORM;
    v3 *= Q4_FWHT_NORM;
}

// ---------------------------------------------------------------- 其他
// block 內加總（所有執行緒都要呼叫；tmp 至少 32 個 float；ntg 是 32 的倍數且 ≤ 1024）。
// 結果每個執行緒都拿到（kops common.cuh 的 block_sum：第二階段用 lane 索引讀 tmp，每個 lane 讀一個 warp 的部分和）
inline float q4_block_sum(float v, threadgroup float *tmp, uint tid, uint ntg) {
    v = simd_sum(v);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((tid & 31u) == 0u) tmp[tid >> 5] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = (tid & 31u) < (ntg >> 5u) ? tmp[tid & 31u] : 0.0f;
    return simd_sum(r);
}
// RoPE（rotate_half、前 64 維、theta 1e7）：第 d 對（d < 32）的 (cos, sin)，位置 pos。
// FP64 算角度再轉 float（位置大時 float 的 f·pos 誤差大；kops common.cuh 的 rope_cs）
inline void q4_rope_cs(int d, int pos, thread float &c, thread float &s) {
    const double inv = exp2(-(double)(2 * d) / 64.0 * 23.253496664211536); // log2(1e7)
    const double f = inv * (double)pos;
    double sd, cd;
    sincos(f, &sd, &cd);
    c = (float)cd;
    s = (float)sd;
}