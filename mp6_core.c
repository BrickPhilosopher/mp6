/*
 * mp6_core.c — MP.6 v1.0 C/OpenMP High-Speed Soaking Artifact Codec Core.
 *
 * Modules:
 *   1. Native 32-bit rANS Entropy Coder (order-0 adaptive frequency table, 12-bit precision)
 *   2. Persistent Global Soaking Tile Atlas (65,536-entry O(1) FNV-1a hash + quantized hash)
 *   3. Multi-Region / Band Scroll & Snapshot Discovery + 16x16/8x8 Adaptive Quadtree Matcher
 *   4. Crisp 4:4:4 Tessera Tile Encoder/Decoder (SOLID, BI_PAL, RAMP4, RAMP8, PAL4, PAL8)
 *   5. World-Sponge Robust Illumination Field Estimator (8x12 gain_rgb + bias) & Bilinear Synthesis
 *   6. Quarter-Pel RDO Motion Estimation, Smooth OBMC Warp, Per-Clip Synthesis MLP (Natural Track)
 *   7. Fast PSNR & SSIM Metrics
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

static inline float clampf(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline int median3i(int a, int b, int c) {
    if (a > b) { int t = a; a = b; b = t; }
    if (b > c) { int t = b; b = c; c = t; }
    if (a > b) { int t = a; a = b; b = t; }
    return b;
}

/* =========================================================================
 * 1. NATIVE 32-BIT rANS ENTROPY CODER (12-bit scale M = 4096)
 * Format:
 *   [uint32 orig_len] [uint16 num_syms]
 *   For each active symbol: [uint8 sym] [uint16 freq]
 *   [uint32 final_state] [compressed byte stream (reversed during encode)]
 * ========================================================================= */
#define RANS_BITS 12
#define RANS_M (1u << RANS_BITS)
#define RANS_L (1u << 23)

static void write_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
}

static void write_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFF);
    p[1] = (uint8_t)((v >> 8) & 0xFF);
    p[2] = (uint8_t)((v >> 16) & 0xFF);
    p[3] = (uint8_t)((v >> 24) & 0xFF);
}

static uint16_t read_u16_le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t read_u32_le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

/* Returns encoded byte length, or -1 if out_cap insufficient. */
int mp6_rans_encode(const uint8_t *in, int in_len, uint8_t *out, int out_cap) {
    if (in_len <= 0) {
        if (out_cap < 6) return -1;
        write_u32_le(out, 0);
        write_u16_le(out + 4, 0);
        return 6;
    }

    uint32_t counts[256];
    memset(counts, 0, sizeof(counts));
    for (int i = 0; i < in_len; i++) counts[in[i]]++;

    uint16_t freqs[256];
    uint16_t cum[257];
    memset(freqs, 0, sizeof(freqs));

    int active = 0;
    int max_sym = 0;
    uint32_t max_cnt = 0;
    for (int s = 0; s < 256; s++) {
        if (counts[s] > 0) {
            active++;
            if (counts[s] > max_cnt) { max_cnt = counts[s]; max_sym = s; }
        }
    }

    /* Normalize counts to sum strictly to RANS_M = 4096 with every active symbol >= 1 */
    uint32_t sum_f = 0;
    if (active == 1) {
        freqs[max_sym] = (uint16_t)RANS_M;
        sum_f = RANS_M;
    } else {
        double scale = (double)(RANS_M - active) / (double)in_len;
        for (int s = 0; s < 256; s++) {
            if (counts[s] > 0) {
                uint32_t f = 1u + (uint32_t)floor((double)counts[s] * scale + 0.5);
                freqs[s] = (uint16_t)f;
                sum_f += f;
            }
        }
        /* Fix rounding residual on largest-frequency symbols */
        while (sum_f > RANS_M) {
            int best_s = -1;
            uint16_t best_f = 1;
            for (int s = 0; s < 256; s++) {
                if (freqs[s] > best_f) { best_f = freqs[s]; best_s = s; }
            }
            if (best_s < 0) break;
            freqs[best_s]--;
            sum_f--;
        }
        while (sum_f < RANS_M) {
            freqs[max_sym]++;
            sum_f++;
        }
    }

    cum[0] = 0;
    for (int s = 0; s < 256; s++) cum[s + 1] = (uint16_t)(cum[s] + freqs[s]);

    int hdr_len = 4 + 2 + active * 3 + 4;
    if (out_cap < hdr_len + 16) return -1;

    uint8_t *tmp = (uint8_t *)malloc((size_t)(in_len * 2 + 1024));
    if (!tmp) return -1;
    int tpos = 0;

    uint32_t state = RANS_L;
    for (int i = in_len - 1; i >= 0; i--) {
        uint8_t s = in[i];
        uint32_t f = freqs[s];
        uint32_t c = cum[s];
        uint32_t max_x = ((RANS_L >> RANS_BITS) << 8) * f;
        while (state >= max_x) {
            tmp[tpos++] = (uint8_t)(state & 0xFF);
            state >>= 8;
        }
        state = ((state / f) << RANS_BITS) + (state % f) + c;
    }

    int total_len = hdr_len + tpos;
    if (total_len > out_cap) {
        free(tmp);
        return -1;
    }

    int p = 0;
    write_u32_le(out + p, (uint32_t)in_len); p += 4;
    write_u16_le(out + p, (uint16_t)active); p += 2;
    for (int s = 0; s < 256; s++) {
        if (freqs[s] > 0) {
            out[p++] = (uint8_t)s;
            write_u16_le(out + p, freqs[s]); p += 2;
        }
    }
    write_u32_le(out + p, state); p += 4;
    for (int i = tpos - 1; i >= 0; i--) out[p++] = tmp[i];

    free(tmp);
    return p;
}

int mp6_rans_decode(const uint8_t *in, int in_len, uint8_t *out, int out_cap) {
    if (in_len < 6 || out_cap < 0) return -1;
    uint32_t orig_len = read_u32_le(in);
    uint16_t active = read_u16_le(in + 4);
    if (orig_len > (uint32_t)out_cap) return -1;
    if (orig_len == 0) return 0;
    if (active == 0 || active > 256) return -1;

    int hdr_len = 6 + (int)active * 3 + 4;
    if (in_len < hdr_len) return -1;

    uint16_t freqs[256];
    uint16_t cum[257];
    memset(freqs, 0, sizeof(freqs));
    int p = 6;
    uint32_t sum_f = 0;
    for (int k = 0; k < (int)active; k++) {
        uint8_t s = in[p++];
        uint16_t f = read_u16_le(in + p); p += 2;
        if (f == 0 || f > RANS_M || freqs[s] != 0) return -1;
        freqs[s] = f;
        sum_f += f;
        if (sum_f > RANS_M) return -1;
    }
    if (sum_f != RANS_M) return -1;

    cum[0] = 0;
    uint8_t lut[RANS_M];
    for (int s = 0; s < 256; s++) {
        cum[s + 1] = (uint16_t)(cum[s] + freqs[s]);
        for (int k = cum[s]; k < cum[s + 1]; k++) lut[k] = (uint8_t)s;
    }
    if (cum[256] != RANS_M) return -1;

    uint32_t state = read_u32_le(in + p); p += 4;
    for (uint32_t i = 0; i < orig_len; i++) {
        uint32_t slot = state & (RANS_M - 1u);
        uint8_t s = lut[slot];
        out[i] = s;
        state = (uint32_t)freqs[s] * (state >> RANS_BITS) + (slot - (uint32_t)cum[s]);
        while (state < RANS_L && p < in_len) {
            state = (state << 8) | (uint32_t)in[p++];
        }
    }
    return (int)orig_len;
}

/* =========================================================================
 * 2. FAST 4:4:4 TESSERA 8x8 TILE ENCODER & DECODER (C)
 * Subtypes:
 *   0 = SOLID (1 color)
 *   1 = BI_PAL (2 colors + 1-bpp 8B mask)
 *   2 = RAMP4 (2 endpoint colors + 2-bpp 16B weights {0,1/3,2/3,1})
 *   3 = RAMP8 (2 endpoint colors + 3-bpp 24B weights {0..7}/7)
 *   4 = PAL4  (4 colors + 2-bpp 16B index)
 *   5 = PAL8  (8 colors + 3-bpp 24B index)
 *   6 = DCT444 (handled by caller when palette MSE > budget)
 * ========================================================================= */
static inline int rgb_dist2(const uint8_t *a, const uint8_t *b) {
    int dr = (int)a[0] - (int)b[0];
    int dg = (int)a[1] - (int)b[1];
    int db = (int)a[2] - (int)b[2];
    return dr * dr + dg * dg + db * db;
}

static inline uint32_t rgb_key(const uint8_t *p) {
    return ((uint32_t)p[0] << 16) | ((uint32_t)p[1] << 8) | (uint32_t)p[2];
}

/* Fit K-color palette (K=2, 4, or 8) via deterministic farthest-point init + 6 Lloyd iterations */
static float fit_palette_kmeans(
    const uint8_t blk[64 * 3], int K,
    uint8_t pal_out[8][3], uint8_t idx_out[64], uint8_t rec_out[64 * 3]
) {
    /* First collect exact unique colors; if <= K, exact lossless! */
    uint8_t uniq[9][3];
    int n_uniq = 0;
    for (int i = 0; i < 64; i++) {
        const uint8_t *p = blk + i * 3;
        int found = -1;
        for (int u = 0; u < n_uniq; u++) {
            if (uniq[u][0] == p[0] && uniq[u][1] == p[1] && uniq[u][2] == p[2]) { found = u; break; }
        }
        if (found < 0) {
            if (n_uniq < K) {
                uniq[n_uniq][0] = p[0]; uniq[n_uniq][1] = p[1]; uniq[n_uniq][2] = p[2];
                n_uniq++;
            } else {
                n_uniq = K + 1;
                break;
            }
        }
    }

    if (n_uniq > 0 && n_uniq <= K) {
        /* Sort unique colors by luma for clean canonical ordering & better entropy */
        for (int a = 0; a < n_uniq; a++) {
            for (int b = a + 1; b < n_uniq; b++) {
                int la = 299 * uniq[a][0] + 587 * uniq[a][1] + 114 * uniq[a][2];
                int lb = 299 * uniq[b][0] + 587 * uniq[b][1] + 114 * uniq[b][2];
                if (lb < la) {
                    for (int c = 0; c < 3; c++) { uint8_t t = uniq[a][c]; uniq[a][c] = uniq[b][c]; uniq[b][c] = t; }
                }
            }
        }
        for (int k = 0; k < K; k++) {
            int src = (k < n_uniq) ? k : (n_uniq - 1);
            pal_out[k][0] = uniq[src][0]; pal_out[k][1] = uniq[src][1]; pal_out[k][2] = uniq[src][2];
        }
        for (int i = 0; i < 64; i++) {
            const uint8_t *p = blk + i * 3;
            int best = 0;
            for (int k = 0; k < n_uniq; k++) {
                if (pal_out[k][0] == p[0] && pal_out[k][1] == p[1] && pal_out[k][2] == p[2]) { best = k; break; }
            }
            idx_out[i] = (uint8_t)best;
            rec_out[i * 3 + 0] = p[0]; rec_out[i * 3 + 1] = p[1]; rec_out[i * 3 + 2] = p[2];
        }
        return 0.0f;
    }

    /* Farthest-point seeding starting from darkest pixel */
    int seed0 = 0, min_l = 1 << 30;
    for (int i = 0; i < 64; i++) {
        int l = 299 * blk[i * 3] + 587 * blk[i * 3 + 1] + 114 * blk[i * 3 + 2];
        if (l < min_l) { min_l = l; seed0 = i; }
    }
    float cen[8][3];
    for (int c = 0; c < 3; c++) cen[0][c] = (float)blk[seed0 * 3 + c];

    int min_d2[64];
    for (int i = 0; i < 64; i++) min_d2[i] = rgb_dist2(blk + i * 3, blk + seed0 * 3);

    for (int k = 1; k < K; k++) {
        int far_i = 0, far_d = -1;
        for (int i = 0; i < 64; i++) {
            if (min_d2[i] > far_d) { far_d = min_d2[i]; far_i = i; }
        }
        for (int c = 0; c < 3; c++) cen[k][c] = (float)blk[far_i * 3 + c];
        for (int i = 0; i < 64; i++) {
            int d = rgb_dist2(blk + i * 3, blk + far_i * 3);
            if (d < min_d2[i]) min_d2[i] = d;
        }
    }

    /* 6 Lloyd iterations */
    for (int it = 0; it < 6; it++) {
        float sum[8][3];
        int cnt[8];
        memset(sum, 0, sizeof(sum));
        memset(cnt, 0, sizeof(cnt));
        for (int i = 0; i < 64; i++) {
            float r = (float)blk[i * 3], g = (float)blk[i * 3 + 1], b = (float)blk[i * 3 + 2];
            int best = 0;
            float bd = 1e30f;
            for (int k = 0; k < K; k++) {
                float dr = r - cen[k][0], dg = g - cen[k][1], db = b - cen[k][2];
                float d = dr * dr + dg * dg + db * db;
                if (d < bd) { bd = d; best = k; }
            }
            idx_out[i] = (uint8_t)best;
            sum[best][0] += r; sum[best][1] += g; sum[best][2] += b;
            cnt[best]++;
        }
        for (int k = 0; k < K; k++) {
            if (cnt[k] > 0) {
                float inv = 1.0f / (float)cnt[k];
                cen[k][0] = sum[k][0] * inv;
                cen[k][1] = sum[k][1] * inv;
                cen[k][2] = sum[k][2] * inv;
            }
        }
    }

    /* Quantize centroids to step-4 grid (reduces palette cache misses by 4x with <=1.3 MSE) and sort by luma */
    for (int k = 0; k < K; k++) {
        for (int c = 0; c < 3; c++) {
            int qv = clampi(((int)lroundf(cen[k][c]) + 2) & ~3, 0, 252);
            pal_out[k][c] = (uint8_t)qv;
        }
    }
    for (int a = 0; a < K; a++) {
        for (int b = a + 1; b < K; b++) {
            int la = 299 * pal_out[a][0] + 587 * pal_out[a][1] + 114 * pal_out[a][2];
            int lb = 299 * pal_out[b][0] + 587 * pal_out[b][1] + 114 * pal_out[b][2];
            if (lb < la) {
                for (int c = 0; c < 3; c++) { uint8_t t = pal_out[a][c]; pal_out[a][c] = pal_out[b][c]; pal_out[b][c] = t; }
            }
        }
    }

    /* Final nearest assignment & exact MSE */
    double sse = 0.0;
    for (int i = 0; i < 64; i++) {
        const uint8_t *p = blk + i * 3;
        int best = 0, bd = 1 << 30;
        for (int k = 0; k < K; k++) {
            int d = rgb_dist2(p, pal_out[k]);
            if (d < bd) { bd = d; best = k; }
        }
        idx_out[i] = (uint8_t)best;
        rec_out[i * 3 + 0] = pal_out[best][0];
        rec_out[i * 3 + 1] = pal_out[best][1];
        rec_out[i * 3 + 2] = pal_out[best][2];
        sse += (double)bd;
    }
    return (float)(sse / (64.0 * 3.0));
}

/* Fit linear RGB ramp (levels = 4 or 8) between optimal endpoints (c0, c1) */
static float fit_linear_ramp(
    const uint8_t blk[64 * 3], int levels,
    uint8_t c0_out[3], uint8_t c1_out[3], uint8_t idx_out[64], uint8_t rec_out[64 * 3]
) {
    /* Pick initial endpoints as darkest and brightest pixels (or farthest pair) */
    int i_min = 0, i_max = 0, l_min = 1 << 30, l_max = -1;
    for (int i = 0; i < 64; i++) {
        int l = 299 * blk[i * 3] + 587 * blk[i * 3 + 1] + 114 * blk[i * 3 + 2];
        if (l < l_min) { l_min = l; i_min = i; }
        if (l > l_max) { l_max = l; i_max = i; }
    }
    /* Refine farthest pair for chromatic ramps (e.g. blue vs orange with similar luma) */
    int far_d = rgb_dist2(blk + i_min * 3, blk + i_max * 3);
    for (int i = 0; i < 64; i++) {
        int d = rgb_dist2(blk + i * 3, blk + i_min * 3);
        if (d > far_d) { far_d = d; i_max = i; }
    }
    for (int i = 0; i < 64; i++) {
        int d = rgb_dist2(blk + i * 3, blk + i_max * 3);
        if (d > far_d) { far_d = d; i_min = i; }
    }
    /* Canonical order by luma */
    int lm0 = 299 * blk[i_min * 3] + 587 * blk[i_min * 3 + 1] + 114 * blk[i_min * 3 + 2];
    int lm1 = 299 * blk[i_max * 3] + 587 * blk[i_max * 3 + 1] + 114 * blk[i_max * 3 + 2];
    if (lm1 < lm0) { int t = i_min; i_min = i_max; i_max = t; }

    float c0[3], c1[3];
    for (int c = 0; c < 3; c++) {
        c0[c] = (float)blk[i_min * 3 + c];
        c1[c] = (float)blk[i_max * 3 + c];
    }

    float max_lvl = (float)(levels - 1);
    float inv_lvl = 1.0f / max_lvl;

    /* 2 least-squares alternating endpoint refinement steps */
    for (int it = 0; it < 2; it++) {
        float dir[3] = { c1[0] - c0[0], c1[1] - c0[1], c1[2] - c0[2] };
        float d2 = dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2];
        if (d2 < 1e-4f) break;
        float inv_d2 = 1.0f / d2;

        double a00 = 0.0, a01 = 0.0, a11 = 0.0;
        double b0[3] = {0, 0, 0}, b1[3] = {0, 0, 0};
        for (int i = 0; i < 64; i++) {
            float p0 = (float)blk[i * 3], p1 = (float)blk[i * 3 + 1], p2 = (float)blk[i * 3 + 2];
            float t = ((p0 - c0[0]) * dir[0] + (p1 - c0[1]) * dir[1] + (p2 - c0[2]) * dir[2]) * inv_d2;
            int qi = clampi((int)lroundf(clampf(t, 0.0f, 1.0f) * max_lvl), 0, levels - 1);
            double w1 = (double)qi * (double)inv_lvl;
            double w0 = 1.0 - w1;
            a00 += w0 * w0; a01 += w0 * w1; a11 += w1 * w1;
            b0[0] += w0 * p0; b0[1] += w0 * p1; b0[2] += w0 * p2;
            b1[0] += w1 * p0; b1[1] += w1 * p1; b1[2] += w1 * p2;
        }
        double det = a00 * a11 - a01 * a01;
        if (det > 1e-6) {
            for (int c = 0; c < 3; c++) {
                c0[c] = clampf((float)((a11 * b0[c] - a01 * b1[c]) / det), 0.0f, 255.0f);
                c1[c] = clampf((float)((-a01 * b0[c] + a00 * b1[c]) / det), 0.0f, 255.0f);
            }
        }
    }

    for (int c = 0; c < 3; c++) {
        c0_out[c] = (uint8_t)clampi(((int)lroundf(c0[c]) + 1) & ~1, 0, 254);
        c1_out[c] = (uint8_t)clampi(((int)lroundf(c1[c]) + 1) & ~1, 0, 254);
    }

    uint8_t lut[8][3];
    for (int l = 0; l < levels; l++) {
        float w = (float)l * inv_lvl;
        for (int c = 0; c < 3; c++) {
            lut[l][c] = (uint8_t)clampi((int)lroundf((1.0f - w) * (float)c0_out[c] + w * (float)c1_out[c]), 0, 255);
        }
    }

    double sse = 0.0;
    for (int i = 0; i < 64; i++) {
        const uint8_t *p = blk + i * 3;
        int best = 0, bd = 1 << 30;
        for (int l = 0; l < levels; l++) {
            int d = rgb_dist2(p, lut[l]);
            if (d < bd) { bd = d; best = l; }
        }
        idx_out[i] = (uint8_t)best;
        rec_out[i * 3 + 0] = lut[best][0];
        rec_out[i * 3 + 1] = lut[best][1];
        rec_out[i * 3 + 2] = lut[best][2];
        sse += (double)bd;
    }
    return (float)(sse / (64.0 * 3.0));
}

/* Batch-encode N 8x8 RGB tiles in C with OpenMP.
 * Chooses optimal Tessera subtype (0..5) via RD (SSE + lambda * est_bits), or marks subtype=6 (DCT444)
 * if best palette MSE still exceeds max_mse_for_pal.
 * Outputs:
 *   subtypes_out[N]
 *   pals_out[N * 8 * 3] (first 1, 2, 4, or 8 colors valid depending on subtype)
 *   idxs_out[N * 64]
 *   recs_out[N * 64 * 3]
 *   mses_out[N]
 */
void mp6_encode_tessera_tiles_batch(
    const uint8_t *blks, int N,
    float mse_target, float rd_lambda, int allow_pal8,
    uint8_t *subtypes_out,
    uint8_t *pals_out,
    uint8_t *idxs_out,
    uint8_t *recs_out,
    float *mses_out
) {
    #pragma omp parallel for schedule(dynamic, 32)
    for (int n = 0; n < N; n++) {
        const uint8_t *blk = blks + (size_t)n * 192;
        uint8_t *pal_o = pals_out + (size_t)n * 24;
        uint8_t *idx_o = idxs_out + (size_t)n * 64;
        uint8_t *rec_o = recs_out + (size_t)n * 192;

        /* 0. SOLID check */
        int sr = 0, sg = 0, sb = 0;
        for (int i = 0; i < 64; i++) { sr += blk[i * 3]; sg += blk[i * 3 + 1]; sb += blk[i * 3 + 2]; }
        uint8_t mean_c[3] = { (uint8_t)((sr + 32) / 64), (uint8_t)((sg + 32) / 64), (uint8_t)((sb + 32) / 64) };
        double sse0 = 0.0;
        for (int i = 0; i < 64; i++) sse0 += (double)rgb_dist2(blk + i * 3, mean_c);
        float mse0 = (float)(sse0 / 192.0);
        if (mse0 <= mse_target * 0.65f) {
            subtypes_out[n] = 0;
            pal_o[0] = mean_c[0]; pal_o[1] = mean_c[1]; pal_o[2] = mean_c[2];
            for (int i = 0; i < 64; i++) {
                rec_o[i * 3] = mean_c[0]; rec_o[i * 3 + 1] = mean_c[1]; rec_o[i * 3 + 2] = mean_c[2];
            }
            mses_out[n] = mse0;
            continue;
        }

        int best_sub = 0;
        float best_mse = mse0;
        float best_rd = mse0 + rd_lambda * 2.0f;
        uint8_t best_pal[8][3];
        uint8_t best_idx[64] = {0};
        uint8_t best_rec[192];
        best_pal[0][0] = mean_c[0]; best_pal[0][1] = mean_c[1]; best_pal[0][2] = mean_c[2];
        for (int i = 0; i < 64; i++) {
            best_rec[i * 3] = mean_c[0]; best_rec[i * 3 + 1] = mean_c[1]; best_rec[i * 3 + 2] = mean_c[2];
        }

        uint8_t tmp_pal[8][3];
        uint8_t tmp_idx[64];
        uint8_t tmp_rec[192];

        /* 1. BI_PAL (2 colors, 1bpp) */
        float mse1 = fit_palette_kmeans(blk, 2, tmp_pal, tmp_idx, tmp_rec);
        float rd1 = mse1 + rd_lambda * 7.0f;
        if (rd1 < best_rd) {
            best_sub = 1; best_mse = mse1; best_rd = rd1;
            memcpy(best_pal, tmp_pal, 6); memcpy(best_idx, tmp_idx, 64); memcpy(best_rec, tmp_rec, 192);
        }
        if (best_mse <= mse_target * 0.5f) goto done_tile;

        /* 2. RAMP4 (2 colors, 2bpp linear ramp — king of AA text!) */
        {
            float mse2 = fit_linear_ramp(blk, 4, tmp_pal[0], tmp_pal[1], tmp_idx, tmp_rec);
            float rd2 = mse2 + rd_lambda * 11.0f;
            if (rd2 < best_rd) {
                best_sub = 2; best_mse = mse2; best_rd = rd2;
                memcpy(best_pal, tmp_pal, 6); memcpy(best_idx, tmp_idx, 64); memcpy(best_rec, tmp_rec, 192);
            }
            if (best_mse <= mse_target * 0.6f) goto done_tile;
        }

        /* 3. RAMP8 (2 colors, 3bpp linear ramp — near-lossless AA text!) */
        {
            float mse3 = fit_linear_ramp(blk, 8, tmp_pal[0], tmp_pal[1], tmp_idx, tmp_rec);
            float rd3 = mse3 + rd_lambda * 16.5f;
            if (rd3 < best_rd) {
                best_sub = 3; best_mse = mse3; best_rd = rd3;
                memcpy(best_pal, tmp_pal, 6); memcpy(best_idx, tmp_idx, 64); memcpy(best_rec, tmp_rec, 192);
            }
            if (best_mse <= mse_target * 0.65f) goto done_tile;
        }

        /* 4. PAL4 (4 colors, 2bpp) */
        {
            float mse4 = fit_palette_kmeans(blk, 4, tmp_pal, tmp_idx, tmp_rec);
            float rd4 = mse4 + rd_lambda * 15.0f;
            if (rd4 < best_rd) {
                best_sub = 4; best_mse = mse4; best_rd = rd4;
                memcpy(best_pal, tmp_pal, 12); memcpy(best_idx, tmp_idx, 64); memcpy(best_rec, tmp_rec, 192);
            }
            if (best_mse <= mse_target * 0.8f) goto done_tile;
        }

        /* 5. PAL8 (8 colors, 3bpp) */
        if (allow_pal8) {
            float mse5 = fit_palette_kmeans(blk, 8, tmp_pal, tmp_idx, tmp_rec);
            float rd5 = mse5 + rd_lambda * 24.0f;
            if (rd5 < best_rd) {
                best_sub = 5; best_mse = mse5; best_rd = rd5;
                memcpy(best_pal, tmp_pal, 24); memcpy(best_idx, tmp_idx, 64); memcpy(best_rec, tmp_rec, 192);
            }
        }

    done_tile:
        if (best_mse > mse_target * 4.2f) {
            /* Fall back to 4:2:0 YCoCg DCT in caller */
            subtypes_out[n] = 6;
            mses_out[n] = best_mse;
        } else {
            subtypes_out[n] = (uint8_t)best_sub;
            memcpy(pal_o, best_pal, 24);
            memcpy(idx_o, best_idx, 64);
            memcpy(rec_o, best_rec, 192);
            mses_out[n] = best_mse;
        }
    }
}

/* =========================================================================
 * 3. MULTI-REGION SCROLL & SNAPSHOT MATCHER (16x16 / 8x8 QUADTREE)
 * ========================================================================= */
static inline float block_mse_rgb(
    const uint8_t *a, int ay, int ax,
    const uint8_t *b, int by, int bx,
    int W, int B
) {
    int64_t sse = 0;
    for (int j = 0; j < B; j++) {
        const uint8_t *pa = a + ((ay + j) * W + ax) * 3;
        const uint8_t *pb = b + ((by + j) * W + bx) * 3;
        for (int i = 0; i < B * 3; i++) {
            int d = (int)pa[i] - (int)pb[i];
            sse += d * d;
        }
    }
    return (float)sse / (float)(B * B * 3);
}

/* Match every 8x8 tile in cur (H x W x 3) against:
 *   - prev_rec (0,0) -> mode 0
 *   - up to K candidate (ref_idx, dy, dx) vectors -> modes 1..K (K <= 4)
 *     where ref_ptrs[ref_idx] points to one of {prev_rec, prev2_rec, snap[0..7]}
 *   - best_snap_rec (0,0) -> mode 5 (if best_snap != NULL)
 *   - local search in prev_rec within [-local_rad, local_rad] -> mode 6 (with local mv)
 *   - otherwise -> mode 7 (NOVEL / ATLAS lookup in caller)
 */
void mp6_soak_match_frame(
    const uint8_t *cur,
    const uint8_t *prev_raw,
    const uint8_t *prev_rec,
    const uint8_t *best_snap_raw,
    const uint8_t *best_snap_rec,
    const uint8_t * const *ref_raw_ptrs,
    const uint8_t * const *ref_ptrs, int n_refs,
    const int16_t *cand_vecs, int n_cands, /* shape (n_cands, 3): [ref_idx, dy, dx] */
    int H, int W, int local_rad,
    float skip_thresh, float copy_thresh, float max_rec_mse,
    uint8_t *modes_out,
    int16_t *mvs_out,
    float *errs_out
) {
    int bh = H / 8;
    int bw = W / 8;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int y0 = by * 8;
            int x0 = bx * 8;
            int tidx = by * bw + bx;

            /* 0. Exact/near-exact static skip from prev_rec (0,0) */
            float mse_rec0 = block_mse_rgb(cur, y0, x0, prev_rec, y0, x0, W, 8);
            float mse_raw0 = block_mse_rgb(cur, y0, x0, prev_raw, y0, x0, W, 8);
            if ((mse_raw0 <= skip_thresh && mse_rec0 <= max_rec_mse) || mse_rec0 <= skip_thresh * 1.15f) {
                modes_out[tidx] = 0;
                mvs_out[tidx * 2] = 0; mvs_out[tidx * 2 + 1] = 0;
                errs_out[tidx] = mse_rec0;
                continue;
            }

            uint8_t best_mode = 7;
            float best_err = copy_thresh;
            int16_t best_dy = 0, best_dx = 0;

            if (mse_rec0 < best_err) {
                best_err = mse_rec0;
                best_mode = 0;
            }

            /* 1..K: Dominant scroll / snapshot vectors (check BOTH raw-identity and rec-error!) */
            int exact_hit = 0;
            for (int c = 0; c < n_cands; c++) {
                int ridx = cand_vecs[c * 3 + 0];
                int dy = cand_vecs[c * 3 + 1];
                int dx = cand_vecs[c * 3 + 2];
                if (ridx < 0 || ridx >= n_refs || ref_ptrs[ridx] == NULL) continue;
                int ry = y0 + dy, rx = x0 + dx;
                if (ry < 0 || ry + 8 > H || rx < 0 || rx + 8 > W) continue;
                float e_rec = block_mse_rgb(cur, y0, x0, ref_ptrs[ridx], ry, rx, W, 8);
                if (ref_raw_ptrs != NULL && ref_raw_ptrs[ridx] != NULL && e_rec <= max_rec_mse) {
                    float e_raw = block_mse_rgb(cur, y0, x0, ref_raw_ptrs[ridx], ry, rx, W, 8);
                    if (e_raw <= skip_thresh * 1.6f) {
                        best_err = e_rec;
                        best_mode = (uint8_t)(1 + c);
                        best_dy = (int16_t)dy; best_dx = (int16_t)dx;
                        exact_hit = 1;
                        break;
                    }
                }
                /* Tiny preference bias toward earlier candidates */
                if (e_rec + 0.08f * (float)c < best_err) {
                    best_err = e_rec;
                    best_mode = (uint8_t)(1 + c);
                    best_dy = (int16_t)dy; best_dx = (int16_t)dx;
                    if (e_rec <= skip_thresh * 0.5f) { exact_hit = 1; break; }
                }
            }

            /* 5: Direct (0,0) hit on best_snap_rec (tab return / modal close!) */
            if (!exact_hit && best_snap_rec != NULL) {
                float e_rec = block_mse_rgb(cur, y0, x0, best_snap_rec, y0, x0, W, 8);
                if (best_snap_raw != NULL && e_rec <= max_rec_mse) {
                    float e_raw = block_mse_rgb(cur, y0, x0, best_snap_raw, y0, x0, W, 8);
                    if (e_raw <= skip_thresh * 1.6f) {
                        best_err = e_rec;
                        best_mode = 5;
                        best_dy = 0; best_dx = 0;
                        exact_hit = 1;
                    }
                }
                if (!exact_hit && e_rec < best_err) {
                    best_err = e_rec;
                    best_mode = 5;
                    best_dy = 0; best_dx = 0;
                }
            }

            /* 6: Local MV search in prev_rec ONLY if still unmatched */
            if (best_mode == 7 && local_rad > 0) {
                float local_best = copy_thresh * 0.80f;
                int ldy = 0, ldx = 0;
                int found = 0;
                for (int dy = -local_rad; dy <= local_rad; dy += 2) {
                    int ry = y0 + dy;
                    if (ry < 0 || ry + 8 > H) continue;
                    for (int dx = -local_rad; dx <= local_rad; dx += 2) {
                        if (dy == 0 && dx == 0) continue;
                        int rx = x0 + dx;
                        if (rx < 0 || rx + 8 > W) continue;
                        float e = block_mse_rgb(cur, y0, x0, prev_rec, ry, rx, W, 8);
                        if (e < local_best) {
                            local_best = e; ldy = dy; ldx = dx; found = 1;
                            if (e <= skip_thresh * 0.4f) goto done_local;
                        }
                    }
                }
            done_local:
                if (found) {
                    best_mode = 6;
                    best_err = local_best;
                    best_dy = (int16_t)ldy; best_dx = (int16_t)ldx;
                }
            }

            modes_out[tidx] = best_mode;
            mvs_out[tidx * 2] = best_dy;
            mvs_out[tidx * 2 + 1] = best_dx;
            errs_out[tidx] = best_err;
        }
    }
}

/* =========================================================================
 * 4. WORLD-SPONGE ROBUST ILLUMINATION FIELD (8x12 gain_rgb + bias)
 * ========================================================================= */
static int cmp_float(const void *a, const void *b) {
    float fa = *(const float *)a;
    float fb = *(const float *)b;
    return (fa > fb) - (fa < fb);
}

/* Estimate robust Gh x Gw x 3 multiplicative gain + Gh x Gw additive luma bias
 * between cur (H x W x 3 uint8) and bg_rec (H x W x 3 uint8).
 * Ignores moving foreground outliers via median-of-ratios + trimmed residual median!
 */
void mp6_estimate_illum_field(
    const uint8_t *cur, const uint8_t *bg_rec,
    int H, int W, int Gh, int Gw,
    float *gain_out, /* (Gh, Gw, 3) */
    float *bias_out  /* (Gh, Gw) */
) {
    int cell_h = (H + Gh - 1) / Gh;
    int cell_w = (W + Gw - 1) / Gw;

    #pragma omp parallel for collapse(2)
    for (int gy = 0; gy < Gh; gy++) {
        for (int gx = 0; gx < Gw; gx++) {
            int y0 = gy * H / Gh;
            int y1 = (gy + 1) * H / Gh;
            int x0 = gx * W / Gw;
            int x1 = (gx + 1) * W / Gw;

            /* Subsample pixels inside cell (up to 512 samples) */
            float ratios[3][512];
            int rcnt[3] = {0, 0, 0};
            int step_y = (y1 - y0) > 20 ? 2 : 1;
            int step_x = (x1 - x0) > 20 ? 2 : 1;

            for (int y = y0; y < y1; y += step_y) {
                for (int x = x0; x < x1; x += step_x) {
                    const uint8_t *pc = cur + (y * W + x) * 3;
                    const uint8_t *pb = bg_rec + (y * W + x) * 3;
                    for (int c = 0; c < 3; c++) {
                        if (pb[c] >= 22 && rcnt[c] < 512) {
                            ratios[c][rcnt[c]++] = (float)pc[c] / (float)pb[c];
                        }
                    }
                }
            }

            float g[3] = {1.0f, 1.0f, 1.0f};
            for (int c = 0; c < 3; c++) {
                if (rcnt[c] >= 8) {
                    qsort(ratios[c], (size_t)rcnt[c], sizeof(float), cmp_float);
                    g[c] = clampf(ratios[c][rcnt[c] / 2], 0.25f, 2.25f);
                }
            }

            /* Robust additive luma bias after applying median gain */
            float res[512];
            int bcnt = 0;
            for (int y = y0; y < y1; y += step_y) {
                for (int x = x0; x < x1; x += step_x) {
                    if (bcnt >= 512) break;
                    const uint8_t *pc = cur + (y * W + x) * 3;
                    const uint8_t *pb = bg_rec + (y * W + x) * 3;
                    float pred_y = 0.299f * (pb[0] * g[0]) + 0.587f * (pb[1] * g[1]) + 0.114f * (pb[2] * g[2]);
                    float cur_y = 0.299f * pc[0] + 0.587f * pc[1] + 0.114f * pc[2];
                    res[bcnt++] = cur_y - pred_y;
                }
            }
            float b_med = 0.0f;
            if (bcnt >= 8) {
                qsort(res, (size_t)bcnt, sizeof(float), cmp_float);
                b_med = clampf(res[bcnt / 2], -48.0f, 48.0f);
            }

            /* Refine gain_c once subtracting b_med so gain & bias separate cleanly */
            for (int c = 0; c < 3; c++) rcnt[c] = 0;
            for (int y = y0; y < y1; y += step_y) {
                for (int x = x0; x < x1; x += step_x) {
                    const uint8_t *pc = cur + (y * W + x) * 3;
                    const uint8_t *pb = bg_rec + (y * W + x) * 3;
                    for (int c = 0; c < 3; c++) {
                        if (pb[c] >= 28 && rcnt[c] < 512) {
                            ratios[c][rcnt[c]++] = ((float)pc[c] - b_med) / (float)pb[c];
                        }
                    }
                }
            }
            for (int c = 0; c < 3; c++) {
                if (rcnt[c] >= 8) {
                    qsort(ratios[c], (size_t)rcnt[c], sizeof(float), cmp_float);
                    g[c] = clampf(ratios[c][rcnt[c] / 2], 0.25f, 2.25f);
                }
                gain_out[(gy * Gw + gx) * 3 + c] = g[c];
            }
            bias_out[gy * Gw + gx] = b_med;
            (void)cell_h; (void)cell_w;
        }
    }
}

/* Synthesize lit background: lit_out = clip(bg_rec * bilinear(gain) + bilinear(bias), 0, 255) */
void mp6_apply_illum_field(
    const uint8_t *bg_rec,
    const float *gain_grid, /* (Gh, Gw, 3) */
    const float *bias_grid, /* (Gh, Gw) */
    int H, int W, int Gh, int Gw,
    uint8_t *lit_out
) {
    float sy = (float)Gh / (float)H;
    float sx = (float)Gw / (float)W;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float gy = ((float)y + 0.5f) * sy - 0.5f;
        if (gy < 0.0f) gy = 0.0f;
        if (gy > (float)(Gh - 1)) gy = (float)(Gh - 1);
        int gy0 = (int)gy;
        int gy1 = gy0 + 1 < Gh ? gy0 + 1 : gy0;
        float fy = gy - (float)gy0;

        const uint8_t *b_row = bg_rec + (size_t)y * W * 3;
        uint8_t *o_row = lit_out + (size_t)y * W * 3;

        for (int x = 0; x < W; x++) {
            float gx = ((float)x + 0.5f) * sx - 0.5f;
            if (gx < 0.0f) gx = 0.0f;
            if (gx > (float)(Gw - 1)) gx = (float)(Gw - 1);
            int gx0 = (int)gx;
            int gx1 = gx0 + 1 < Gw ? gx0 + 1 : gx0;
            float fx = gx - (float)gx0;

            float w00 = (1.0f - fy) * (1.0f - fx);
            float w01 = (1.0f - fy) * fx;
            float w10 = fy * (1.0f - fx);
            float w11 = fy * fx;

            int i00 = gy0 * Gw + gx0;
            int i01 = gy0 * Gw + gx1;
            int i10 = gy1 * Gw + gx0;
            int i11 = gy1 * Gw + gx1;

            float bias = w00 * bias_grid[i00] + w01 * bias_grid[i01] +
                         w10 * bias_grid[i10] + w11 * bias_grid[i11];

            for (int c = 0; c < 3; c++) {
                float g = w00 * gain_grid[i00 * 3 + c] + w01 * gain_grid[i01 * 3 + c] +
                          w10 * gain_grid[i10 * 3 + c] + w11 * gain_grid[i11 * 3 + c];
                float v = (float)b_row[x * 3 + c] * g + bias;
                o_row[x * 3 + c] = (uint8_t)clampi((int)lroundf(v), 0, 255);
            }
        }
    }
}

/* Inverse illumination for IRLS clean World-Sponge background extraction:
 * out = clip((cur - bilinear(bias)) / max(0.25, bilinear(gain)), 0, 255)
 */
void mp6_unapply_illum_field(
    const uint8_t *cur,
    const float *gain_grid,
    const float *bias_grid,
    int H, int W, int Gh, int Gw,
    uint8_t *delit_out
) {
    float sy = (float)Gh / (float)H;
    float sx = (float)Gw / (float)W;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float gy = ((float)y + 0.5f) * sy - 0.5f;
        if (gy < 0.0f) gy = 0.0f;
        if (gy > (float)(Gh - 1)) gy = (float)(Gh - 1);
        int gy0 = (int)gy;
        int gy1 = gy0 + 1 < Gh ? gy0 + 1 : gy0;
        float fy = gy - (float)gy0;

        const uint8_t *c_row = cur + (size_t)y * W * 3;
        uint8_t *o_row = delit_out + (size_t)y * W * 3;

        for (int x = 0; x < W; x++) {
            float gx = ((float)x + 0.5f) * sx - 0.5f;
            if (gx < 0.0f) gx = 0.0f;
            if (gx > (float)(Gw - 1)) gx = (float)(Gw - 1);
            int gx0 = (int)gx;
            int gx1 = gx0 + 1 < Gw ? gx0 + 1 : gx0;
            float fx = gx - (float)gx0;

            float w00 = (1.0f - fy) * (1.0f - fx);
            float w01 = (1.0f - fy) * fx;
            float w10 = fy * (1.0f - fx);
            float w11 = fy * fx;

            int i00 = gy0 * Gw + gx0;
            int i01 = gy0 * Gw + gx1;
            int i10 = gy1 * Gw + gx0;
            int i11 = gy1 * Gw + gx1;

            float bias = w00 * bias_grid[i00] + w01 * bias_grid[i01] +
                         w10 * bias_grid[i10] + w11 * bias_grid[i11];

            for (int c = 0; c < 3; c++) {
                float g = w00 * gain_grid[i00 * 3 + c] + w01 * gain_grid[i01 * 3 + c] +
                          w10 * gain_grid[i10 * 3 + c] + w11 * gain_grid[i11 * 3 + c];
                if (g < 0.25f) g = 0.25f;
                float v = ((float)c_row[x * 3 + c] - bias) / g;
                o_row[x * 3 + c] = (uint8_t)clampi((int)lroundf(v), 0, 255);
            }
        }
    }
}

/* =========================================================================
 * 5. QUARTER-PEL RDO MOTION ESTIMATION, WARPING & OPTIONAL DEBLOCKING MLP (TRACK 1)
 * ========================================================================= */
static inline float sample_bilinear_f(const float *img, int H, int W, int C, float y, float x, int c) {
    if (y < 0.0f) y = 0.0f;
    if (y > (float)(H - 1)) y = (float)(H - 1);
    if (x < 0.0f) x = 0.0f;
    if (x > (float)(W - 1)) x = (float)(W - 1);
    int y0 = (int)y, x0 = (int)x;
    int y1 = y0 + 1 < H ? y0 + 1 : y0;
    int x1 = x0 + 1 < W ? x0 + 1 : x0;
    float fy = y - (float)y0, fx = x - (float)x0;
    float v00 = img[(y0 * W + x0) * C + c];
    float v01 = img[(y0 * W + x1) * C + c];
    float v10 = img[(y1 * W + x0) * C + c];
    float v11 = img[(y1 * W + x1) * C + c];
    return (1.0f - fy) * ((1.0f - fx) * v00 + fx * v01) +
           fy * ((1.0f - fx) * v10 + fx * v11);
}

/* Quarter-pel RDO MV estimation (units = 1/4 pel) */
void mp6_estimate_mv_qpel_rdo(
    const float *ref_y, const float *cur_y, const int16_t *prev_mv,
    int H, int W, int B, int search_rad, float mv_lambda,
    int16_t *mv_out, int16_t *mv_res_out
) {
    int bh = H / B;
    int bw = W / B;

    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int y0 = by * B, x0 = bx * B;
            int idx = (by * bw + bx) * 2;

            int py_l = (bx > 0) ? mv_out[idx - 2] : 0;
            int px_l = (bx > 0) ? mv_out[idx - 1] : 0;
            int py_t = (by > 0) ? mv_out[idx - bw * 2] : py_l;
            int px_t = (by > 0) ? mv_out[idx - bw * 2 + 1] : px_l;
            int py_p = (prev_mv != NULL) ? prev_mv[idx] : ((by > 0 && bx > 0) ? mv_out[idx - bw * 2 - 2] : py_l);
            int px_p = (prev_mv != NULL) ? prev_mv[idx + 1] : ((by > 0 && bx > 0) ? mv_out[idx - bw * 2 - 1] : px_l);

            int pred_y = median3i(py_l, py_t, py_p);
            int pred_x = median3i(px_l, px_t, px_p);

            int qdy_best = pred_y, qdx_best = pred_x;
            float best_cost = 1e30f;

            /* Evaluate predictor */
            {
                float fdy = 0.25f * (float)pred_y, fdx = 0.25f * (float)pred_x;
                float sad = 0.0f;
                for (int j = 0; j < B; j++) {
                    float ry = (float)(y0 + j) + fdy;
                    const float *crow = cur_y + (y0 + j) * W;
                    for (int i = 0; i < B; i++) {
                        sad += fabsf(crow[x0 + i] - sample_bilinear_f(ref_y, H, W, 1, ry, (float)(x0 + i) + fdx, 0));
                    }
                }
                best_cost = sad;
            }

            /* Check (0,0) */
            if (pred_y != 0 || pred_x != 0) {
                float sad = mv_lambda * (0.8f + 0.25f * (float)(abs(pred_y) + abs(pred_x)));
                for (int j = 0; j < B; j++) {
                    const float *r = ref_y + (y0 + j) * W + x0;
                    const float *c = cur_y + (y0 + j) * W + x0;
                    for (int i = 0; i < B; i++) sad += fabsf(c[i] - r[i]);
                }
                if (sad < best_cost) { best_cost = sad; qdy_best = 0; qdx_best = 0; }
            }

            /* Coarse integer search (step 2) */
            int best_iy = qdy_best / 4, best_ix = qdx_best / 4;
            float best_icost = best_cost;
            int cy0 = clampi(pred_y / 4, -search_rad, search_rad);
            int cx0 = clampi(pred_x / 4, -search_rad, search_rad);
            int min_dy = clampi(cy0 - search_rad, -search_rad, search_rad);
            int max_dy = clampi(cy0 + search_rad, -search_rad, search_rad);
            int min_dx = clampi(cx0 - search_rad, -search_rad, search_rad);
            int max_dx = clampi(cx0 + search_rad, -search_rad, search_rad);

            for (int dy = min_dy; dy <= max_dy; dy += 2) {
                for (int dx = min_dx; dx <= max_dx; dx += 2) {
                    int rpen = abs(dy * 4 - pred_y) + abs(dx * 4 - pred_x);
                    float cost = (rpen == 0) ? 0.0f : mv_lambda * (0.8f + 0.25f * (float)rpen);
                    if (cost >= best_icost) continue;
                    for (int j = 0; j < B; j += 2) {
                        int ry = clampi(y0 + j + dy, 0, H - 1);
                        const float *rrow = ref_y + ry * W;
                        const float *crow = cur_y + (y0 + j) * W;
                        for (int i = 0; i < B; i += 2) {
                            cost += 4.0f * fabsf(crow[x0 + i] - rrow[clampi(x0 + i + dx, 0, W - 1)]);
                        }
                        if (cost >= best_icost) break;
                    }
                    if (cost < best_icost) { best_icost = cost; best_iy = dy; best_ix = dx; }
                }
            }

            /* Integer refinement +-2 */
            int ciy = best_iy, cix = best_ix;
            best_icost = best_cost;
            for (int dy = ciy - 2; dy <= ciy + 2; dy++) {
                if (dy < -search_rad || dy > search_rad) continue;
                for (int dx = cix - 2; dx <= cix + 2; dx++) {
                    if (dx < -search_rad || dx > search_rad) continue;
                    int rpen = abs(dy * 4 - pred_y) + abs(dx * 4 - pred_x);
                    float cost = (rpen == 0) ? 0.0f : mv_lambda * (0.8f + 0.25f * (float)rpen);
                    if (cost >= best_icost) continue;
                    for (int j = 0; j < B; j++) {
                        int ry = clampi(y0 + j + dy, 0, H - 1);
                        const float *rrow = ref_y + ry * W;
                        const float *crow = cur_y + (y0 + j) * W;
                        for (int i = 0; i < B; i++) cost += fabsf(crow[x0 + i] - rrow[clampi(x0 + i + dx, 0, W - 1)]);
                        if (cost >= best_icost) break;
                    }
                    if (cost < best_icost) { best_icost = cost; best_iy = dy; best_ix = dx; qdy_best = dy * 4; qdx_best = dx * 4; best_cost = cost; }
                }
            }

            /* Half-pel (+-2 qpel) then quarter-pel (+-1 qpel) refinement */
            int hy_c = best_iy * 4, hx_c = best_ix * 4;
            for (int step = 2; step >= 1; step--) {
                int by_s = hy_c, bx_s = hx_c;
                for (int ody = -step; ody <= step; ody += step) {
                    for (int odx = -step; odx <= step; odx += step) {
                        int qdy = hy_c + ody, qdx = hx_c + odx;
                        int rpen = abs(qdy - pred_y) + abs(qdx - pred_x);
                        float cost = (rpen == 0) ? 0.0f : mv_lambda * (0.8f + 0.25f * (float)rpen);
                        if (cost >= best_cost) continue;
                        float fdy = 0.25f * (float)qdy, fdx = 0.25f * (float)qdx;
                        for (int j = 0; j < B; j++) {
                            float ry = (float)(y0 + j) + fdy;
                            const float *crow = cur_y + (y0 + j) * W;
                            for (int i = 0; i < B; i++) {
                                cost += fabsf(crow[x0 + i] - sample_bilinear_f(ref_y, H, W, 1, ry, (float)(x0 + i) + fdx, 0));
                            }
                            if (cost >= best_cost) break;
                        }
                        if (cost < best_cost) { best_cost = cost; qdy_best = qdy; qdx_best = qdx; by_s = qdy; bx_s = qdx; }
                    }
                }
                hy_c = by_s; hx_c = bx_s;
            }

            mv_out[idx] = (int16_t)qdy_best;
            mv_out[idx + 1] = (int16_t)qdx_best;
            mv_res_out[idx] = (int16_t)(qdy_best - pred_y);
            mv_res_out[idx + 1] = (int16_t)(qdx_best - pred_x);
        }
    }
}

void mp6_decode_mv_pred(
    const int16_t *mv_res, const int16_t *prev_mv,
    int bh, int bw, int16_t *mv_out
) {
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int idx = (by * bw + bx) * 2;
            int py_l = (bx > 0) ? mv_out[idx - 2] : 0;
            int px_l = (bx > 0) ? mv_out[idx - 1] : 0;
            int py_t = (by > 0) ? mv_out[idx - bw * 2] : py_l;
            int px_t = (by > 0) ? mv_out[idx - bw * 2 + 1] : px_l;
            int py_p = (prev_mv != NULL) ? prev_mv[idx] : ((by > 0 && bx > 0) ? mv_out[idx - bw * 2 - 2] : py_l);
            int px_p = (prev_mv != NULL) ? prev_mv[idx + 1] : ((by > 0 && bx > 0) ? mv_out[idx - bw * 2 - 1] : px_l);
            mv_out[idx] = (int16_t)(median3i(py_l, py_t, py_p) + mv_res[idx]);
            mv_out[idx + 1] = (int16_t)(median3i(px_l, px_t, px_p) + mv_res[idx + 1]);
        }
    }
}

void mp6_warp_qpel_smooth(
    const float *ref_img, const int16_t *mv_qpel,
    int H, int W, int B, float *out_img
) {
    int bh = H / B, bw = W / B;
    #pragma omp parallel for schedule(static)
    for (int y = 0; y < H; y++) {
        float gy = ((float)y + 0.5f) / (float)B - 0.5f;
        if (gy < 0.0f) gy = 0.0f;
        if (gy > (float)(bh - 1)) gy = (float)(bh - 1);
        int by0 = (int)gy;
        int by1 = by0 + 1 < bh ? by0 + 1 : by0;
        float fy = gy - (float)by0;

        for (int x = 0; x < W; x++) {
            float gx = ((float)x + 0.5f) / (float)B - 0.5f;
            if (gx < 0.0f) gx = 0.0f;
            if (gx > (float)(bw - 1)) gx = (float)(bw - 1);
            int bx0 = (int)gx;
            int bx1 = bx0 + 1 < bw ? bx0 + 1 : bx0;
            float fx = gx - (float)bx0;

            int i00 = (by0 * bw + bx0) * 2;
            int i01 = (by0 * bw + bx1) * 2;
            int i10 = (by1 * bw + bx0) * 2;
            int i11 = (by1 * bw + bx1) * 2;

            float dy = 0.25f * ((1.0f - fy) * ((1.0f - fx) * mv_qpel[i00] + fx * mv_qpel[i01]) +
                                fy * ((1.0f - fx) * mv_qpel[i10] + fx * mv_qpel[i11]));
            float dx = 0.25f * ((1.0f - fy) * ((1.0f - fx) * mv_qpel[i00 + 1] + fx * mv_qpel[i01 + 1]) +
                                fy * ((1.0f - fx) * mv_qpel[i10 + 1] + fx * mv_qpel[i11 + 1]));

            float sy = (float)y + dy, sx = (float)x + dx;
            int oidx = (y * W + x) * 3;
            out_img[oidx + 0] = sample_bilinear_f(ref_img, H, W, 3, sy, sx, 0);
            out_img[oidx + 1] = sample_bilinear_f(ref_img, H, W, 3, sy, sx, 1);
            out_img[oidx + 2] = sample_bilinear_f(ref_img, H, W, 3, sy, sx, 2);
        }
    }
}

/* Per-clip Quantized int8 Deblocking MLP (clean OpenMP) */
static inline float silu_f(float x) { return x / (1.0f + expf(-x)); }
static inline float silu_grad_f(float x) {
    float s = 1.0f / (1.0f + expf(-x));
    return s * (1.0f + x * (1.0f - s));
}

void mp6_mlp_forward(
    const float *X, int N, int Cin, int Hdim, int Cout,
    const float *W1, const float *b1,
    const float *W2, const float *b2,
    const float *W3, const float *b3,
    int add_skip, float *Y_out
) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        const float *x = X + (size_t)n * Cin;
        float h1[64], h2[64];
        for (int j = 0; j < Hdim; j++) {
            float s = b1[j];
            for (int i = 0; i < Cin; i++) s += x[i] * W1[i * Hdim + j];
            h1[j] = silu_f(s);
        }
        for (int j = 0; j < Hdim; j++) {
            float s = b2[j];
            for (int i = 0; i < Hdim; i++) s += h1[i] * W2[i * Hdim + j];
            h2[j] = silu_f(s) + h1[j];
        }
        float *y = Y_out + (size_t)n * Cout;
        for (int k = 0; k < Cout; k++) {
            float s = b3[k];
            for (int j = 0; j < Hdim; j++) s += h2[j] * W3[j * Cout + k];
            y[k] = add_skip ? (s + x[k]) : s;
        }
    }
}

double mp6_mlp_forward_backward(
    const float *X, const float *T, const float *cw,
    int N, int Cin, int Hdim, int Cout,
    const float *W1, const float *b1,
    const float *W2, const float *b2,
    const float *W3, const float *b3,
    int add_skip, int stride,
    float *gW1, float *gb1, float *gW2, float *gb2, float *gW3, float *gb3
) {
    memset(gW1, 0, sizeof(float) * Cin * Hdim);
    memset(gb1, 0, sizeof(float) * Hdim);
    memset(gW2, 0, sizeof(float) * Hdim * Hdim);
    memset(gb2, 0, sizeof(float) * Hdim);
    memset(gW3, 0, sizeof(float) * Hdim * Cout);
    memset(gb3, 0, sizeof(float) * Cout);

    double total_loss = 0.0;
    int count = (N + stride - 1) / stride;
    float inv_n = 2.0f / (float)(count * Cout);

    #pragma omp parallel reduction(+:total_loss)
    {
        float l_gW1[32 * 32], l_gb1[32], l_gW2[32 * 32], l_gb2[32], l_gW3[32 * 8], l_gb3[8];
        memset(l_gW1, 0, sizeof(float) * Cin * Hdim);
        memset(l_gb1, 0, sizeof(float) * Hdim);
        memset(l_gW2, 0, sizeof(float) * Hdim * Hdim);
        memset(l_gb2, 0, sizeof(float) * Hdim);
        memset(l_gW3, 0, sizeof(float) * Hdim * Cout);
        memset(l_gb3, 0, sizeof(float) * Cout);

        #pragma omp for schedule(static)
        for (int n = 0; n < N; n += stride) {
            const float *x = X + (size_t)n * Cin;
            const float *t = T + (size_t)n * Cout;
            float z1[32], h1[32], z2[32], h2[32], y[8], dy[8], dh2[32], dz2[32], dz1[32];

            for (int j = 0; j < Hdim; j++) {
                float s = b1[j];
                for (int i = 0; i < Cin; i++) s += x[i] * W1[i * Hdim + j];
                z1[j] = s; h1[j] = silu_f(s);
            }
            for (int j = 0; j < Hdim; j++) {
                float s = b2[j];
                for (int i = 0; i < Hdim; i++) s += h1[i] * W2[i * Hdim + j];
                z2[j] = s; h2[j] = silu_f(s) + h1[j];
            }
            for (int k = 0; k < Cout; k++) {
                float s = b3[k];
                for (int j = 0; j < Hdim; j++) s += h2[j] * W3[j * Cout + k];
                y[k] = add_skip ? (s + x[k]) : s;
                float diff = y[k] - t[k];
                total_loss += (double)(cw[k] * diff * diff);
                dy[k] = cw[k] * diff * inv_n;
                l_gb3[k] += dy[k];
            }
            for (int j = 0; j < Hdim; j++) {
                float acc = 0.0f;
                for (int k = 0; k < Cout; k++) {
                    l_gW3[j * Cout + k] += h2[j] * dy[k];
                    acc += W3[j * Cout + k] * dy[k];
                }
                dh2[j] = acc;
                dz2[j] = acc * silu_grad_f(z2[j]);
                l_gb2[j] += dz2[j];
            }
            for (int i = 0; i < Hdim; i++) {
                float acc = dh2[i];
                for (int j = 0; j < Hdim; j++) {
                    l_gW2[i * Hdim + j] += h1[i] * dz2[j];
                    acc += W2[i * Hdim + j] * dz2[j];
                }
                dz1[i] = acc * silu_grad_f(z1[i]);
                l_gb1[i] += dz1[i];
            }
            for (int i = 0; i < Cin; i++) {
                for (int j = 0; j < Hdim; j++) l_gW1[i * Hdim + j] += x[i] * dz1[j];
            }
        }

        #pragma omp critical
        {
            for (int i = 0; i < Cin * Hdim; i++) gW1[i] += l_gW1[i];
            for (int i = 0; i < Hdim; i++) gb1[i] += l_gb1[i];
            for (int i = 0; i < Hdim * Hdim; i++) gW2[i] += l_gW2[i];
            for (int i = 0; i < Hdim; i++) gb2[i] += l_gb2[i];
            for (int i = 0; i < Hdim * Cout; i++) gW3[i] += l_gW3[i];
            for (int i = 0; i < Cout; i++) gb3[i] += l_gb3[i];
        }
    }
    return total_loss / (double)(count * Cout);
}

/* =========================================================================
 * 6. ULTRA-FAST C FRAME RECONSTRUCTION FOR SOAKING TESSERA & WORLD-SPONGE
 * ========================================================================= */
static inline void copy_8x8(uint8_t *dst, int dy, int dx, const uint8_t *src, int sy, int sx, int W) {
    for (int j = 0; j < 8; j++) {
        memcpy(dst + ((dy + j) * W + dx) * 3, src + ((sy + j) * W + sx) * 3, 24);
    }
}

/* Reconstruct all non-novel tiles (modes 0..6) of a frame in C with OpenMP.
 * modes[tidx]:
 *   0 = prev_rec (0,0)
 *   1..4 = cand_vecs[m-1] = (ref_idx, dy, dx)
 *   5 = best_snap_rec (0,0)
 *   6 = prev_rec (local_dy, local_dx) from local_mvs[local_idx]
 *   7 = novel / atlas (filled separately)
 */
void mp6_reconstruct_soak_copied_tiles(
    const uint8_t *modes,
    const uint8_t *prev_rec,
    const uint8_t *best_snap_rec,
    const uint8_t * const *ref_ptrs, int n_refs,
    const int16_t *cand_vecs, int n_cands,
    const int16_t *local_mvs_full, /* (bh*bw, 2) indexed by tidx */
    int H, int W,
    uint8_t *out_frame
) {
    int bh = H / 8;
    int bw = W / 8;
    #pragma omp parallel for schedule(static)
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int tidx = by * bw + bx;
            uint8_t m = modes[tidx];
            int y0 = by * 8, x0 = bx * 8;
            if (m == 0) {
                copy_8x8(out_frame, y0, x0, prev_rec, y0, x0, W);
            } else if (m >= 1 && m <= n_cands) {
                int c = m - 1;
                int ridx = cand_vecs[c * 3 + 0];
                int dy = cand_vecs[c * 3 + 1];
                int dx = cand_vecs[c * 3 + 2];
                if (ridx >= 0 && ridx < n_refs && ref_ptrs[ridx] != NULL) {
                    copy_8x8(out_frame, y0, x0, ref_ptrs[ridx], y0 + dy, x0 + dx, W);
                }
            } else if (m == 5 && best_snap_rec != NULL) {
                copy_8x8(out_frame, y0, x0, best_snap_rec, y0, x0, W);
            } else if (m == 6) {
                int dy = local_mvs_full[tidx * 2 + 0];
                int dx = local_mvs_full[tidx * 2 + 1];
                copy_8x8(out_frame, y0, x0, prev_rec, y0 + dy, x0 + dx, W);
            }
        }
    }
}

/* Reconstruct N palette/ramp 8x8 tiles (subtypes 0..5) in C */
void mp6_decode_tessera_tiles_batch(
    const uint8_t *subtypes, int N,
    const uint8_t *pals,  /* (N, 8, 3) */
    const uint8_t *idxs,  /* (N, 64) */
    uint8_t *recs_out     /* (N, 64, 3) */
) {
    #pragma omp parallel for schedule(static)
    for (int n = 0; n < N; n++) {
        uint8_t sub = subtypes[n];
        const uint8_t *pal = pals + (size_t)n * 24;
        const uint8_t *idx = idxs + (size_t)n * 64;
        uint8_t *rec = recs_out + (size_t)n * 192;
        if (sub == 0) {
            uint8_t r = pal[0], g = pal[1], b = pal[2];
            for (int i = 0; i < 64; i++) { rec[i * 3] = r; rec[i * 3 + 1] = g; rec[i * 3 + 2] = b; }
        } else if (sub == 1 || sub == 4 || sub == 5) {
            for (int i = 0; i < 64; i++) {
                int k = idx[i] & 7;
                rec[i * 3 + 0] = pal[k * 3 + 0];
                rec[i * 3 + 1] = pal[k * 3 + 1];
                rec[i * 3 + 2] = pal[k * 3 + 2];
            }
        } else if (sub == 2 || sub == 3) {
            int levels = (sub == 2) ? 4 : 8;
            float inv = 1.0f / (float)(levels - 1);
            uint8_t lut[8][3];
            for (int l = 0; l < levels; l++) {
                float w = (float)l * inv;
                for (int c = 0; c < 3; c++) {
                    lut[l][c] = (uint8_t)clampi((int)lroundf((1.0f - w) * (float)pal[c] + w * (float)pal[3 + c]), 0, 255);
                }
            }
            for (int i = 0; i < 64; i++) {
                int l = idx[i] & 7;
                if (l >= levels) l = levels - 1;
                rec[i * 3 + 0] = lut[l][0];
                rec[i * 3 + 1] = lut[l][1];
                rec[i * 3 + 2] = lut[l][2];
            }
        }
    }
}

/* World-Sponge foreground tile matcher:
 * For each 8x8 tile in cur, compare against:
 *   0 = lit_bg (0,0)
 *   1 = prev_rec (0,0) (for static CCTV HUD unaffected by illumination!)
 *   2 = prev_rec (local_dy, local_dx) + optional residual (for moving foreground object!)
 *   3 = lit_bg (0,0) + residual (fallback)
 */
void mp6_world_sponge_match_frame(
    const uint8_t *cur,
    const uint8_t *lit_bg,
    const uint8_t *prev_rec,
    int H, int W, int local_rad,
    float bg_skip_thresh, float prev_skip_thresh,
    uint8_t *modes_out,
    int16_t *mvs_out,
    uint8_t *pred_frame_out
) {
    int bh = H / 8;
    int bw = W / 8;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int y0 = by * 8, x0 = bx * 8;
            int tidx = by * bw + bx;

            float e_bg = block_mse_rgb(cur, y0, x0, lit_bg, y0, x0, W, 8);
            if (e_bg <= bg_skip_thresh) {
                modes_out[tidx] = 0;
                mvs_out[tidx * 2] = 0; mvs_out[tidx * 2 + 1] = 0;
                copy_8x8(pred_frame_out, y0, x0, lit_bg, y0, x0, W);
                continue;
            }
            float e_prev = (prev_rec != NULL) ? block_mse_rgb(cur, y0, x0, prev_rec, y0, x0, W, 8) : 1e30f;
            if (e_prev <= prev_skip_thresh) {
                modes_out[tidx] = 1;
                mvs_out[tidx * 2] = 0; mvs_out[tidx * 2 + 1] = 0;
                copy_8x8(pred_frame_out, y0, x0, prev_rec, y0, x0, W);
                continue;
            }

            /* Foreground tile! Search local MV in prev_rec vs lit_bg to minimize residual energy */
            float best_e = e_bg;
            int best_m = 3;
            int best_dy = 0, best_dx = 0;
            if (e_prev < best_e) { best_e = e_prev; best_m = 2; }

            if (prev_rec != NULL && local_rad > 0) {
                for (int dy = -local_rad; dy <= local_rad; dy += 2) {
                    int ry = y0 + dy;
                    if (ry < 0 || ry + 8 > H) continue;
                    for (int dx = -local_rad; dx <= local_rad; dx += 2) {
                        int rx = x0 + dx;
                        if (rx < 0 || rx + 8 > W) continue;
                        float e = block_mse_rgb(cur, y0, x0, prev_rec, ry, rx, W, 8);
                        if (e < best_e) { best_e = e; best_m = 2; best_dy = dy; best_dx = dx; }
                    }
                }
                /* Refine +-1 around best */
                if (best_m == 2) {
                    int cdy = best_dy, cdx = best_dx;
                    for (int dy = cdy - 1; dy <= cdy + 1; dy++) {
                        int ry = y0 + dy;
                        if (ry < 0 || ry + 8 > H) continue;
                        for (int dx = cdx - 1; dx <= cdx + 1; dx++) {
                            int rx = x0 + dx;
                            if (rx < 0 || rx + 8 > W) continue;
                            float e = block_mse_rgb(cur, y0, x0, prev_rec, ry, rx, W, 8);
                            if (e < best_e) { best_e = e; best_dy = dy; best_dx = dx; }
                        }
                    }
                }
            }

            modes_out[tidx] = (uint8_t)best_m;
            mvs_out[tidx * 2] = (int16_t)best_dy;
            mvs_out[tidx * 2 + 1] = (int16_t)best_dx;
            if (best_m == 2 && prev_rec != NULL) {
                copy_8x8(pred_frame_out, y0, x0, prev_rec, y0 + best_dy, x0 + best_dx, W);
            } else {
                copy_8x8(pred_frame_out, y0, x0, lit_bg, y0, x0, W);
            }
        }
    }
}

/* =========================================================================
 * WORLD-SPONGE V2: HALF-PEL ILLUM-COMPENSATED FG + MV_SKIP (ZERO RESIDUAL!)
 * Modes:
 *   0 = lit_bg (0,0) skip
 *   1 = prev_raw (0,0) un-lit static OSD/HUD skip
 *   2 = prev_comp half-pel (dy_hp, dx_hp) + DCT residual
 *   3 = lit_bg (0,0) + DCT residual
 *   4 = prev_comp half-pel (dy_hp, dx_hp) MV_SKIP (zero DCT residual!)
 * ========================================================================= */
static inline float block_mse_hpel_rgb(
    const uint8_t *cur, int y0, int x0,
    const uint8_t *ref, int ry_hp, int rx_hp, int H, int W
) {
    int iy = ry_hp >> 1, fy = ry_hp & 1;
    int ix = rx_hp >> 1, fx = rx_hp & 1;
    if (iy < 0 || ix < 0 || iy + 8 + fy > H || ix + 8 + fx > W) return 1e30f;
    int64_t acc = 0;
    if (fy == 0 && fx == 0) {
        for (int dy = 0; dy < 8; dy++) {
            const uint8_t *pc = cur + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr = ref + ((iy + dy) * W + ix) * 3;
            for (int k = 0; k < 24; k++) {
                int d = (int)pc[k] - (int)pr[k];
                acc += d * d;
            }
        }
    } else if (fy == 0 && fx == 1) {
        for (int dy = 0; dy < 8; dy++) {
            const uint8_t *pc = cur + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr = ref + ((iy + dy) * W + ix) * 3;
            for (int dx = 0; dx < 8; dx++) {
                for (int c = 0; c < 3; c++) {
                    int p = ((int)pr[dx * 3 + c] + (int)pr[(dx + 1) * 3 + c] + 1) >> 1;
                    int d = (int)pc[dx * 3 + c] - p;
                    acc += d * d;
                }
            }
        }
    } else if (fy == 1 && fx == 0) {
        for (int dy = 0; dy < 8; dy++) {
            const uint8_t *pc = cur + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr0 = ref + ((iy + dy) * W + ix) * 3;
            const uint8_t *pr1 = ref + ((iy + dy + 1) * W + ix) * 3;
            for (int k = 0; k < 24; k++) {
                int p = ((int)pr0[k] + (int)pr1[k] + 1) >> 1;
                int d = (int)pc[k] - p;
                acc += d * d;
            }
        }
    } else {
        for (int dy = 0; dy < 8; dy++) {
            const uint8_t *pc = cur + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr0 = ref + ((iy + dy) * W + ix) * 3;
            const uint8_t *pr1 = ref + ((iy + dy + 1) * W + ix) * 3;
            for (int dx = 0; dx < 8; dx++) {
                for (int c = 0; c < 3; c++) {
                    int p = ((int)pr0[dx * 3 + c] + (int)pr0[(dx + 1) * 3 + c]
                           + (int)pr1[dx * 3 + c] + (int)pr1[(dx + 1) * 3 + c] + 2) >> 2;
                    int d = (int)pc[dx * 3 + c] - p;
                    acc += d * d;
                }
            }
        }
    }
    return (float)acc / 192.0f;
}

static inline void copy_hpel_8x8(
    uint8_t *dst, int y0, int x0,
    const uint8_t *ref, int ry_hp, int rx_hp, int H, int W
) {
    int iy = ry_hp >> 1, fy = ry_hp & 1;
    int ix = rx_hp >> 1, fx = rx_hp & 1;
    if (iy < 0) { iy = 0; fy = 0; }
    if (ix < 0) { ix = 0; fx = 0; }
    if (iy + 8 + fy > H) { iy = H - 8; fy = 0; }
    if (ix + 8 + fx > W) { ix = W - 8; fx = 0; }
    if (fy == 0 && fx == 0) {
        copy_8x8(dst, y0, x0, ref, iy, ix, W);
    } else if (fy == 0 && fx == 1) {
        for (int dy = 0; dy < 8; dy++) {
            uint8_t *pd = dst + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr = ref + ((iy + dy) * W + ix) * 3;
            for (int dx = 0; dx < 8; dx++)
                for (int c = 0; c < 3; c++)
                    pd[dx * 3 + c] = (uint8_t)(((int)pr[dx * 3 + c] + (int)pr[(dx + 1) * 3 + c] + 1) >> 1);
        }
    } else if (fy == 1 && fx == 0) {
        for (int dy = 0; dy < 8; dy++) {
            uint8_t *pd = dst + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr0 = ref + ((iy + dy) * W + ix) * 3;
            const uint8_t *pr1 = ref + ((iy + dy + 1) * W + ix) * 3;
            for (int k = 0; k < 24; k++)
                pd[k] = (uint8_t)(((int)pr0[k] + (int)pr1[k] + 1) >> 1);
        }
    } else {
        for (int dy = 0; dy < 8; dy++) {
            uint8_t *pd = dst + ((y0 + dy) * W + x0) * 3;
            const uint8_t *pr0 = ref + ((iy + dy) * W + ix) * 3;
            const uint8_t *pr1 = ref + ((iy + dy + 1) * W + ix) * 3;
            for (int dx = 0; dx < 8; dx++)
                for (int c = 0; c < 3; c++)
                    pd[dx * 3 + c] = (uint8_t)(((int)pr0[dx * 3 + c] + (int)pr0[(dx + 1) * 3 + c]
                                              + (int)pr1[dx * 3 + c] + (int)pr1[(dx + 1) * 3 + c] + 2) >> 2);
        }
    }
}

void mp6_world_sponge_match_frame_v2(
    const uint8_t *cur,
    const uint8_t *lit_bg,
    const uint8_t *prev_raw,
    const uint8_t *prev_comp,
    int H, int W, int local_rad,
    float bg_skip_thresh, float prev_skip_thresh, float mv_skip_thresh,
    uint8_t *modes_out,
    int16_t *mvs_out,
    uint8_t *pred_frame_out
) {
    int bh = H / 8;
    int bw = W / 8;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
            int y0 = by * 8, x0 = bx * 8;
            int tidx = by * bw + bx;

            float e_bg = block_mse_rgb(cur, y0, x0, lit_bg, y0, x0, W, 8);
            if (e_bg <= bg_skip_thresh) {
                modes_out[tidx] = 0;
                mvs_out[tidx * 2] = 0; mvs_out[tidx * 2 + 1] = 0;
                copy_8x8(pred_frame_out, y0, x0, lit_bg, y0, x0, W);
                continue;
            }
            float e_prev_raw = (prev_raw != NULL) ? block_mse_rgb(cur, y0, x0, prev_raw, y0, x0, W, 8) : 1e30f;
            if (e_prev_raw <= prev_skip_thresh) {
                modes_out[tidx] = 1;
                mvs_out[tidx * 2] = 0; mvs_out[tidx * 2 + 1] = 0;
                copy_8x8(pred_frame_out, y0, x0, prev_raw, y0, x0, W);
                continue;
            }

            float best_e = e_bg;
            int best_m = 3;
            int best_dy_hp = 0, best_dx_hp = 0;

            if (prev_comp != NULL && local_rad > 0) {
                float e_c0 = block_mse_rgb(cur, y0, x0, prev_comp, y0, x0, W, 8);
                if (e_c0 < best_e) { best_e = e_c0; best_m = 2; }

                int best_iy = 0, best_ix = 0;
                for (int dy = -local_rad; dy <= local_rad; dy += 2) {
                    int ry = y0 + dy;
                    if (ry < 0 || ry + 8 > H) continue;
                    for (int dx = -local_rad; dx <= local_rad; dx += 2) {
                        int rx = x0 + dx;
                        if (rx < 0 || rx + 8 > W) continue;
                        float e = block_mse_rgb(cur, y0, x0, prev_comp, ry, rx, W, 8);
                        if (e < best_e) { best_e = e; best_m = 2; best_iy = dy; best_ix = dx; }
                    }
                }
                if (best_m == 2) {
                    int cy = best_iy, cx = best_ix;
                    for (int dy = cy - 1; dy <= cy + 1; dy++) {
                        int ry = y0 + dy;
                        if (ry < 0 || ry + 8 > H) continue;
                        for (int dx = cx - 1; dx <= cx + 1; dx++) {
                            int rx = x0 + dx;
                            if (rx < 0 || rx + 8 > W) continue;
                            float e = block_mse_rgb(cur, y0, x0, prev_comp, ry, rx, W, 8);
                            if (e < best_e) { best_e = e; best_iy = dy; best_ix = dx; }
                        }
                    }
                    best_dy_hp = best_iy * 2;
                    best_dx_hp = best_ix * 2;
                    /* Half-pel refinement +-1 in half-pel units */
                    int chy = best_dy_hp, chx = best_dx_hp;
                    for (int hdy = chy - 1; hdy <= chy + 1; hdy++) {
                        for (int hdx = chx - 1; hdx <= chx + 1; hdx++) {
                            if (hdy == chy && hdx == chx) continue;
                            float e = block_mse_hpel_rgb(cur, y0, x0, prev_comp, y0 * 2 + hdy, x0 * 2 + hdx, H, W);
                            if (e < best_e) { best_e = e; best_dy_hp = hdy; best_dx_hp = hdx; }
                        }
                    }
                }
            }

            if (best_m == 2 && best_e <= mv_skip_thresh) {
                best_m = 4; /* MV_SKIP: zero DCT residual bytes! */
            }
            modes_out[tidx] = (uint8_t)best_m;
            mvs_out[tidx * 2] = (int16_t)best_dy_hp;
            mvs_out[tidx * 2 + 1] = (int16_t)best_dx_hp;
            if ((best_m == 2 || best_m == 4) && prev_comp != NULL) {
                copy_hpel_8x8(pred_frame_out, y0, x0, prev_comp, y0 * 2 + best_dy_hp, x0 * 2 + best_dx_hp, H, W);
            } else {
                copy_8x8(pred_frame_out, y0, x0, lit_bg, y0, x0, W);
            }
        }
    }
}

void mp6_world_sponge_apply_hpel_batch(
    uint8_t *dst,
    const uint8_t *prev_comp,
    int H, int W,
    const int32_t *tile_indices,
    const int16_t *dy_hp,
    const int16_t *dx_hp,
    int n_tiles
) {
    int bw = W / 8;
    for (int i = 0; i < n_tiles; i++) {
        int tidx = tile_indices[i];
        int by = tidx / bw, bx = tidx % bw;
        int y0 = by * 8, x0 = bx * 8;
        copy_hpel_8x8(dst, y0, x0, prev_comp, y0 * 2 + dy_hp[i], x0 * 2 + dx_hp[i], H, W);
    }
}

/* Fast C 64-bit FNV-1a strip hashing for Fluid Water-Soak encoder */
void mp6_hash_rgb_strips(
    const uint8_t *frame,
    int H, int W, int x0, int w_lane,
    uint64_t *hashes_out
) {
    for (int y = 0; y < H; y++) {
        const uint8_t *p = frame + (y * W + x0) * 3;
        int n = w_lane * 3;
        uint64_t h = 14695981039346656037ULL;
        for (int i = 0; i < n; i++) {
            h ^= (uint64_t)p[i];
            h *= 1099511628211ULL;
        }
        hashes_out[y] = h;
    }
}

