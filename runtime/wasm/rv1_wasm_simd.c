/*
 * Resoa-V1 (RV1) v1.6 Freestanding WebAssembly SIMD Cryptographic & Entropy Core
 *
 * Compiles with: clang --target=wasm32 -msimd128 -O3 -nostdlib -fno-builtin -c
 * Linked via:    python3 python/build_wasm.py -> runtime/webgpu/rv1_wasm_simd.wasm
 *
 * Provides zero-dependency browser/Node execution of:
 *   1. FIPS-202 Keccak-f[1600] (SHA3-256, SHA3-512, SHAKE-128, SHAKE-256)
 *   2. NIST FIPS-203 ML-KEM-768 (Key Encapsulation & Decapsulation, interoperable with OpenSSL 3.6+)
 *   3. NIST FIPS-204 ML-DSA-65  (Pure-Mode Lattice Signature Verification, interoperable with OpenSSL 3.6+)
 *   4. Pure FIPS-202 SHAKE-256 Fisher-Yates Hyperprior Decryption & Cryptographic Sign Unmasking
 *   5. 14-Bit 64-Scale Gaussian rANS, 3-Wavefront SC-ChARM Checkerboard rANS, and 0xD2 2D-Context Detail rANS
 *   6. Wet-Paper Viterbi Syndrome-Trellis Code (h=7) Blind Syndrome Extractor
 */

#include <stdint.h>
#include <stddef.h>
#include <wasm_simd128.h>

#define EXPORT(name) __attribute__((export_name(name)))

static inline void mem_zero(void* dst, size_t n) {
    uint8_t* p = (uint8_t*)dst;
    for (size_t i = 0; i < n; ++i) p[i] = 0;
}

static inline void mem_copy(void* dst, const void* src, size_t n) {
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    for (size_t i = 0; i < n; ++i) d[i] = s[i];
}

static inline uint32_t read_u32_le(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline uint64_t read_u64_le(const uint8_t* p) {
    return (uint64_t)read_u32_le(p) | ((uint64_t)read_u32_le(p + 4) << 32);
}

static inline void write_u64_le(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i) p[i] = (uint8_t)((v >> (8 * i)) & 0xFFu);
}

/* =====================================================================
 * 1. FIPS-202 KECCAK-f[1600] (SHA3-256, SHA3-512, SHAKE-128, SHAKE-256)
 * ===================================================================== */
static const uint64_t KECCAK_RC[24] = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
};

static const uint8_t KECCAK_ROTC[24] = {
    1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
    27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
};

static const uint8_t KECCAK_PILN[24] = {
    10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
};

static inline uint64_t rotl64(uint64_t x, uint32_t n) {
    return (x << n) | (x >> (64u - n));
}

static void keccak_f1600(uint64_t st[25]) {
    uint64_t bc[5];
    for (int round = 0; round < 24; ++round) {
        for (int i = 0; i < 5; ++i) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (int i = 0; i < 5; ++i) {
            uint64_t t = bc[(i + 4) % 5] ^ rotl64(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = KECCAK_PILN[i];
            uint64_t tmp = st[j];
            st[j] = rotl64(t, KECCAK_ROTC[i]);
            t = tmp;
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i) st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
        }
        st[0] ^= KECCAK_RC[round];
    }
}

typedef struct {
    uint8_t  bytes[200];
    uint32_t rate;
    uint32_t pos;
} KeccakCtx;

static void keccak_init(KeccakCtx* ctx, uint32_t rate) {
    mem_zero(ctx->bytes, 200);
    ctx->rate = rate;
    ctx->pos = 0;
}

static void keccak_permute_bytes(uint8_t bytes[200]) {
    uint64_t st[25];
    for (int i = 0; i < 25; ++i) st[i] = read_u64_le(bytes + i * 8);
    keccak_f1600(st);
    for (int i = 0; i < 25; ++i) write_u64_le(bytes + i * 8, st[i]);
}

static void keccak_absorb(KeccakCtx* ctx, const uint8_t* data, size_t len) {
    for (size_t i = 0; i < len; ++i) {
        ctx->bytes[ctx->pos++] ^= data[i];
        if (ctx->pos == ctx->rate) {
            keccak_permute_bytes(ctx->bytes);
            ctx->pos = 0;
        }
    }
}

static void keccak_finalize(KeccakCtx* ctx, uint8_t pad) {
    ctx->bytes[ctx->pos] ^= pad;
    ctx->bytes[ctx->rate - 1] ^= 0x80u;
    keccak_permute_bytes(ctx->bytes);
    ctx->pos = 0;
}

static void keccak_squeeze(KeccakCtx* ctx, uint8_t* out, size_t out_len) {
    size_t written = 0;
    while (written < out_len) {
        if (ctx->pos == ctx->rate) {
            keccak_permute_bytes(ctx->bytes);
            ctx->pos = 0;
        }
        size_t avail = ctx->rate - ctx->pos;
        size_t take = (out_len - written < avail) ? (out_len - written) : avail;
        mem_copy(out + written, ctx->bytes + ctx->pos, take);
        ctx->pos += (uint32_t)take;
        written += take;
    }
}

static void sha3_256_once(const uint8_t* in, size_t len, uint8_t out[32]) {
    KeccakCtx ctx;
    keccak_init(&ctx, 136);
    keccak_absorb(&ctx, in, len);
    keccak_finalize(&ctx, 0x06);
    keccak_squeeze(&ctx, out, 32);
}

static void sha3_512_once(const uint8_t* in, size_t len, uint8_t out[64]) {
    KeccakCtx ctx;
    keccak_init(&ctx, 72);
    keccak_absorb(&ctx, in, len);
    keccak_finalize(&ctx, 0x06);
    keccak_squeeze(&ctx, out, 64);
}

static void shake256_once(const uint8_t* in, size_t len, uint8_t* out, size_t out_len) {
    KeccakCtx ctx;
    keccak_init(&ctx, 136);
    keccak_absorb(&ctx, in, len);
    keccak_finalize(&ctx, 0x1F);
    keccak_squeeze(&ctx, out, out_len);
}

EXPORT("rv1_wasm_sha3_256")
void rv1_wasm_sha3_256(const uint8_t* in, uint32_t len, uint8_t* out32) {
    sha3_256_once(in, len, out32);
}

EXPORT("rv1_wasm_shake256")
void rv1_wasm_shake256(const uint8_t* in, uint32_t len, uint8_t* out, uint32_t out_len) {
    shake256_once(in, len, out, out_len);
}

/* =====================================================================
 * 2. PERSISTENT RUNTIME CONTEXT (INITIALIZED AT CALLER ARENA OFFSET)
 * ===================================================================== */
#define RANS_SCALE_BITS 14
#define RANS_M          16384
#define RANS_L          262144u
#define MAX_SYM_ABS     127
#define ESC_SYM         255
#define ALPHABET_SIZE   256
#define NUM_SCALES      64

typedef struct {
    uint32_t magic;
    int32_t  kyber_zetas[128];
    int32_t  kyber_gammas[128];
    int32_t  dsa_zetas[256];
    uint16_t freq[NUM_SCALES][ALPHABET_SIZE];
    uint16_t cum[NUM_SCALES][ALPHABET_SIZE + 1];
    uint8_t  lut[NUM_SCALES][RANS_M];
} Rv1WasmTables;

static Rv1WasmTables* g_tbl = (Rv1WasmTables*)0;

static uint32_t pow_mod_u64(uint64_t base, uint32_t exp, uint32_t mod) {
    uint64_t res = 1;
    base %= mod;
    while (exp > 0) {
        if (exp & 1u) res = (res * base) % mod;
        base = (base * base) % mod;
        exp >>= 1;
    }
    return (uint32_t)res;
}

static uint32_t bitrev7(uint32_t x) {
    uint32_t r = 0;
    for (int i = 0; i < 7; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

static uint32_t bitrev8(uint32_t x) {
    uint32_t r = 0;
    for (int i = 0; i < 8; ++i) r = (r << 1) | ((x >> i) & 1u);
    return r;
}

/* Pure C double math helpers (freestanding, no libm dependency!) */
static double c_abs(double x) { return x < 0.0 ? -x : x; }

static double c_exp(double x) {
    if (x < -700.0) return 0.0;
    if (x > 700.0) x = 700.0;
    /* Range reduction: x = k * ln(2) + r, |r| <= ln(2)/2 */
    const double ln2 = 0.69314718055994530942;
    int k = (int)(x / ln2 + (x >= 0.0 ? 0.5 : -0.5));
    double r = x - (double)k * ln2;
    double term = 1.0, sum = 1.0;
    for (int n = 1; n <= 22; ++n) {
        term *= r / (double)n;
        sum += term;
    }
    if (k >= 0) {
        while (k >= 30) { sum *= (double)(1u << 30); k -= 30; }
        sum *= (double)(1u << k);
    } else {
        int nk = -k;
        while (nk >= 30) { sum /= (double)(1u << 30); nk -= 30; }
        sum /= (double)(1u << nk);
    }
    return sum;
}

static double c_erf(double x) {
    double sign = x < 0.0 ? -1.0 : 1.0;
    double ax = c_abs(x);
    if (ax > 9.0) return sign;
    const double two_over_sqrt_pi = 1.12837916709551257390;
    const double inv_sqrt_pi = 0.56418958354775628695;
    if (ax < 3.5) {
        double x2 = ax * ax;
        double term = ax, sum = ax;
        for (int n = 1; n <= 65; ++n) {
            term *= -x2 / (double)n;
            double add = term / (double)(2 * n + 1);
            sum += add;
            if (c_abs(add) < 1e-16) break;
        }
        return sign * two_over_sqrt_pi * sum;
    }
    double b = ax, c = 1e30, d = 1.0 / b, h = d;
    for (int i = 1; i <= 60; ++i) {
        double a = -0.5 * (double)i;
        b = (i & 1) ? 1.0 : ax;
        d = b + a * d;
        if (c_abs(d) < 1e-30) d = 1e-30;
        c = b + a / c;
        if (c_abs(c) < 1e-30) c = 1e-30;
        d = 1.0 / d;
        double del = c * d;
        h *= del;
        if (c_abs(del - 1.0) < 1e-15) break;
    }
    return sign * (1.0 - c_exp(-ax * ax) * inv_sqrt_pi * h);
}

EXPORT("rv1_wasm_tables_bytes")
uint32_t rv1_wasm_tables_bytes(void) {
    return (uint32_t)sizeof(Rv1WasmTables);
}

EXPORT("rv1_wasm_init")
void rv1_wasm_init(uint8_t* table_mem) {
    g_tbl = (Rv1WasmTables*)table_mem;
    if (g_tbl->magic == 0x52563136u) return;

    /* 1. FIPS-203 ML-KEM-768 NTT roots mod 3329 (zeta = 17) */
    for (uint32_t i = 0; i < 128; ++i) {
        uint32_t br = bitrev7(i);
        g_tbl->kyber_zetas[i] = (int32_t)pow_mod_u64(17, br, 3329);
        g_tbl->kyber_gammas[i] = (int32_t)pow_mod_u64(17, 2u * br + 1u, 3329);
    }

    /* 2. FIPS-204 ML-DSA-65 NTT roots mod 8380417 (zeta = 1753) */
    for (uint32_t m = 0; m < 256; ++m) {
        g_tbl->dsa_zetas[m] = (int32_t)pow_mod_u64(1753, bitrev8(m), 8380417u);
    }

    /* 3. 14-bit 64-scale Gaussian rANS CDF & O(1) LUTs matching runtime/cpp/rv1_core_native.cpp */
    const double log_min = -2.2072749131897207; /* ln(0.11) */
    const double log_max =  3.6888794541139363; /* ln(40.0) */
    const double inv_sqrt2 = 0.7071067811865475;

    for (int s = 0; s < NUM_SCALES; ++s) {
        double frac = (double)s / (double)(NUM_SCALES - 1);
        double sigma = c_exp(log_min + frac * (log_max - log_min));
        int32_t rad = (int32_t)(6.0 * sigma);
        if (6.0 * sigma > (double)rad) rad += 1; /* ceil(6 * sigma) */
        if (rad < 1) rad = 1;
        if (rad > MAX_SYM_ABS) rad = MAX_SYM_ABS;

        double probs[ALPHABET_SIZE];
        for (int i = 0; i < ALPHABET_SIZE; ++i) probs[i] = 0.0;
        double sum_p = 0.0;
        uint32_t active_count = 0;
        for (int v = -rad; v <= rad; ++v) {
            double upper = ((double)v + 0.5) / sigma * inv_sqrt2;
            double lower = ((double)v - 0.5) / sigma * inv_sqrt2;
            double p = 0.5 * (c_erf(upper) - c_erf(lower));
            if (p < 1e-12) p = 1e-12;
            probs[v + MAX_SYM_ABS] = p;
            sum_p += p;
            active_count++;
        }
        double tail = 1.0 - sum_p;
        if (tail < 1e-7) tail = 1e-7;
        probs[ESC_SYM] = tail;
        sum_p += tail;
        active_count++;

        uint32_t total = 0;
        int max_idx = MAX_SYM_ABS;
        for (int i = 0; i < ALPHABET_SIZE; ++i) {
            if (probs[i] <= 0.0) {
                g_tbl->freq[s][i] = 0;
            } else {
                double scaled = (probs[i] / sum_p) * (double)(RANS_M - active_count);
                uint32_t f = (uint32_t)(scaled + 0.5) + 1u;
                g_tbl->freq[s][i] = (uint16_t)f;
                total += f;
                if (g_tbl->freq[s][i] > g_tbl->freq[s][max_idx]) max_idx = i;
            }
        }
        while (total > RANS_M) {
            if (g_tbl->freq[s][max_idx] > 1) {
                g_tbl->freq[s][max_idx]--;
                total--;
            } else {
                for (int i = 0; i < ALPHABET_SIZE && total > RANS_M; ++i) {
                    if (g_tbl->freq[s][i] > 1) { g_tbl->freq[s][i]--; total--; }
                }
            }
        }
        while (total < RANS_M) {
            g_tbl->freq[s][max_idx]++;
            total++;
        }

        uint16_t c = 0;
        for (int i = 0; i < ALPHABET_SIZE; ++i) {
            g_tbl->cum[s][i] = c;
            uint16_t fq = g_tbl->freq[s][i];
            for (uint16_t k = 0; k < fq; ++k) g_tbl->lut[s][c + k] = (uint8_t)i;
            c += fq;
        }
        g_tbl->cum[s][ALPHABET_SIZE] = c;
    }

    g_tbl->magic = 0x52563136u;
}

/* =====================================================================
 * 3. NIST FIPS-203 ML-KEM-768 (DECAPSULATION & ENCAPSULATION)
 * ===================================================================== */
#define KYBER_Q 3329
#define KYBER_K 3

static void kyber_ntt(int32_t f[256]) {
    int idx = 1;
    for (int len = 128; len >= 2; len >>= 1) {
        for (int start = 0; start < 256; start += 2 * len) {
            int32_t z = g_tbl->kyber_zetas[idx++];
            for (int j = start; j < start + len; ++j) {
                int32_t t = (z * f[j + len]) % KYBER_Q;
                int32_t a = f[j] - t;
                if (a < 0) a += KYBER_Q;
                f[j + len] = a;
                int32_t b = f[j] + t;
                if (b >= KYBER_Q) b -= KYBER_Q;
                f[j] = b;
            }
        }
    }
}

static void kyber_invntt(int32_t f[256]) {
    int idx = 127;
    for (int len = 2; len <= 128; len <<= 1) {
        for (int start = 0; start < 256; start += 2 * len) {
            int32_t z = g_tbl->kyber_zetas[idx--];
            for (int j = start; j < start + len; ++j) {
                int32_t t = f[j];
                int32_t sum = t + f[j + len];
                if (sum >= KYBER_Q) sum -= KYBER_Q;
                f[j] = sum;
                int32_t diff = f[j + len] - t;
                if (diff < 0) diff += KYBER_Q;
                f[j + len] = (z * diff) % KYBER_Q;
            }
        }
    }
    for (int j = 0; j < 256; ++j) f[j] = (f[j] * 3303) % KYBER_Q;
}

static void kyber_mul_add_ntt(int32_t acc[256], const int32_t a[256], const int32_t b[256]) {
    for (int i = 0; i < 128; ++i) {
        int32_t a0 = a[2 * i], a1 = a[2 * i + 1];
        int32_t b0 = b[2 * i], b1 = b[2 * i + 1];
        int32_t g = g_tbl->kyber_gammas[i];
        int32_t c0 = (a0 * b0 + ((a1 * b1) % KYBER_Q) * g) % KYBER_Q;
        int32_t c1 = (a0 * b1 + a1 * b0) % KYBER_Q;
        acc[2 * i] = (acc[2 * i] + c0) % KYBER_Q;
        acc[2 * i + 1] = (acc[2 * i + 1] + c1) % KYBER_Q;
    }
}

static void kyber_decode_12(const uint8_t bytes[384], int32_t poly[256]) {
    for (int i = 0; i < 128; ++i) {
        uint32_t b0 = bytes[3 * i], b1 = bytes[3 * i + 1], b2 = bytes[3 * i + 2];
        poly[2 * i] = (int32_t)((b0 | ((b1 & 0x0Fu) << 8)) % KYBER_Q);
        poly[2 * i + 1] = (int32_t)(((b1 >> 4) | (b2 << 4)) % KYBER_Q);
    }
}

static void kyber_decompress_du10(const uint8_t bytes[320], int32_t poly[256]) {
    for (int i = 0; i < 64; ++i) {
        const uint8_t* p = bytes + 5 * i;
        uint32_t t0 = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) & 0x3FFu;
        uint32_t t1 = (((uint32_t)p[1] >> 2) | ((uint32_t)p[2] << 6)) & 0x3FFu;
        uint32_t t2 = (((uint32_t)p[2] >> 4) | ((uint32_t)p[3] << 4)) & 0x3FFu;
        uint32_t t3 = (((uint32_t)p[3] >> 6) | ((uint32_t)p[4] << 2)) & 0x3FFu;
        poly[4 * i + 0] = (int32_t)((t0 * 6658u + 1024u) >> 11);
        poly[4 * i + 1] = (int32_t)((t1 * 6658u + 1024u) >> 11);
        poly[4 * i + 2] = (int32_t)((t2 * 6658u + 1024u) >> 11);
        poly[4 * i + 3] = (int32_t)((t3 * 6658u + 1024u) >> 11);
    }
}

static void kyber_compress_du10(const int32_t poly[256], uint8_t bytes[320]) {
    for (int i = 0; i < 64; ++i) {
        uint32_t c[4];
        for (int k = 0; k < 4; ++k) {
            uint32_t x = (uint32_t)poly[4 * i + k];
            c[k] = ((x * 2048u + 3329u) / 6658u) & 0x3FFu;
        }
        bytes[5 * i + 0] = (uint8_t)(c[0] & 0xFFu);
        bytes[5 * i + 1] = (uint8_t)(((c[0] >> 8) & 0x03u) | ((c[1] & 0x3Fu) << 2));
        bytes[5 * i + 2] = (uint8_t)(((c[1] >> 6) & 0x0Fu) | ((c[2] & 0x0Fu) << 4));
        bytes[5 * i + 3] = (uint8_t)(((c[2] >> 4) & 0x3Fu) | ((c[3] & 0x03u) << 6));
        bytes[5 * i + 4] = (uint8_t)((c[3] >> 2) & 0xFFu);
    }
}

static void kyber_decompress_dv4(const uint8_t bytes[128], int32_t poly[256]) {
    for (int i = 0; i < 128; ++i) {
        uint32_t t0 = bytes[i] & 0x0Fu;
        uint32_t t1 = bytes[i] >> 4;
        poly[2 * i] = (int32_t)((t0 * 6658u + 16u) >> 5);
        poly[2 * i + 1] = (int32_t)((t1 * 6658u + 16u) >> 5);
    }
}

static void kyber_compress_dv4(const int32_t poly[256], uint8_t bytes[128]) {
    for (int i = 0; i < 128; ++i) {
        uint32_t c0 = (((uint32_t)poly[2 * i] * 32u + 3329u) / 6658u) & 0x0Fu;
        uint32_t c1 = (((uint32_t)poly[2 * i + 1] * 32u + 3329u) / 6658u) & 0x0Fu;
        bytes[i] = (uint8_t)(c0 | (c1 << 4));
    }
}

static void kyber_sample_ntt(const uint8_t rho[32], uint8_t j_idx, uint8_t i_idx, int32_t out[256]) {
    uint8_t seed[34];
    mem_copy(seed, rho, 32);
    seed[32] = j_idx;
    seed[33] = i_idx;
    KeccakCtx xof;
    keccak_init(&xof, 168); /* SHAKE-128 rate = 168 */
    keccak_absorb(&xof, seed, 34);
    keccak_finalize(&xof, 0x1F);

    int cnt = 0;
    uint8_t buf[3];
    while (cnt < 256) {
        keccak_squeeze(&xof, buf, 3);
        uint32_t d1 = (uint32_t)buf[0] | (((uint32_t)buf[1] & 0x0Fu) << 8);
        uint32_t d2 = ((uint32_t)buf[1] >> 4) | ((uint32_t)buf[2] << 4);
        if (d1 < KYBER_Q) out[cnt++] = (int32_t)d1;
        if (cnt < 256 && d2 < KYBER_Q) out[cnt++] = (int32_t)d2;
    }
}

static void kyber_sample_cbd2(const uint8_t r_seed[32], uint8_t nonce, int32_t out[256]) {
    uint8_t in[33];
    mem_copy(in, r_seed, 32);
    in[32] = nonce;
    uint8_t prf[128];
    shake256_once(in, 33, prf, 128);
    for (int i = 0; i < 128; ++i) {
        uint8_t b = prf[i];
        int32_t a0 = (b & 1) + ((b >> 1) & 1);
        int32_t b0 = ((b >> 2) & 1) + ((b >> 3) & 1);
        int32_t a1 = ((b >> 4) & 1) + ((b >> 5) & 1);
        int32_t b1 = ((b >> 6) & 1) + ((b >> 7) & 1);
        out[2 * i] = (a0 - b0 + KYBER_Q) % KYBER_Q;
        out[2 * i + 1] = (a1 - b1 + KYBER_Q) % KYBER_Q;
    }
}

static void kyber_pke_encrypt(const uint8_t ek[1184], const uint8_t m[32], const uint8_t r_coins[32], uint8_t ct_out[1088]) {
    int32_t t_hat[KYBER_K][256];
    for (int i = 0; i < KYBER_K; ++i) kyber_decode_12(ek + 384 * i, t_hat[i]);
    const uint8_t* rho = ek + 1152;

    int32_t r_vec[KYBER_K][256], e1[KYBER_K][256], e2[256];
    uint8_t n = 0;
    for (int i = 0; i < KYBER_K; ++i) {
        kyber_sample_cbd2(r_coins, n++, r_vec[i]);
        kyber_ntt(r_vec[i]);
    }
    for (int i = 0; i < KYBER_K; ++i) kyber_sample_cbd2(r_coins, n++, e1[i]);
    kyber_sample_cbd2(r_coins, n++, e2);

    int32_t a_ij[256], u[256];
    /* u = NTT^{-1}(A^T * r_hat) + e1; note A^T[i, j] = A[j, i] = SampleNTT(rho, i, j) */
    for (int i = 0; i < KYBER_K; ++i) {
        mem_zero(u, sizeof(u));
        for (int j = 0; j < KYBER_K; ++j) {
            kyber_sample_ntt(rho, (uint8_t)i, (uint8_t)j, a_ij);
            kyber_mul_add_ntt(u, a_ij, r_vec[j]);
        }
        kyber_invntt(u);
        for (int c = 0; c < 256; ++c) u[c] = (u[c] + e1[i][c]) % KYBER_Q;
        kyber_compress_du10(u, ct_out + 320 * i);
    }

    int32_t v[256];
    mem_zero(v, sizeof(v));
    for (int i = 0; i < KYBER_K; ++i) kyber_mul_add_ntt(v, t_hat[i], r_vec[i]);
    kyber_invntt(v);
    for (int c = 0; c < 256; ++c) {
        uint32_t bit = (m[c >> 3] >> (c & 7)) & 1u;
        int32_t mu = bit ? 1665 : 0; /* Decompress_1(bit) = round(3329/2 * bit) = 1665 */
        v[c] = (v[c] + e2[c] + mu) % KYBER_Q;
    }
    kyber_compress_dv4(v, ct_out + 960);
}

EXPORT("rv1_wasm_mlkem768_encaps_det")
int32_t rv1_wasm_mlkem768_encaps_det(const uint8_t* ek, const uint8_t* m32, uint8_t* ct_out, uint8_t* ss_out) {
    if (!g_tbl) return -1;
    uint8_t m_and_h[64], kr[64];
    mem_copy(m_and_h, m32, 32);
    sha3_256_once(ek, 1184, m_and_h + 32);
    sha3_512_once(m_and_h, 64, kr);
    kyber_pke_encrypt(ek, m32, kr + 32, ct_out);
    mem_copy(ss_out, kr, 32);
    return 0;
}

EXPORT("rv1_wasm_mlkem768_decaps")
int32_t rv1_wasm_mlkem768_decaps(const uint8_t* dk, const uint8_t* ct, uint8_t* ss_out) {
    if (!g_tbl) return -1;
    const uint8_t* dk_pke = dk;
    const uint8_t* ek_pke = dk + 1152;
    const uint8_t* h_ek   = dk + 2336;
    const uint8_t* z_rej  = dk + 2368;

    int32_t s_hat[KYBER_K][256], u[KYBER_K][256], v[256], inner[256];
    mem_zero(inner, sizeof(inner));
    for (int i = 0; i < KYBER_K; ++i) {
        kyber_decode_12(dk_pke + 384 * i, s_hat[i]);
        kyber_decompress_du10(ct + 320 * i, u[i]);
        kyber_ntt(u[i]);
        kyber_mul_add_ntt(inner, s_hat[i], u[i]);
    }
    kyber_invntt(inner);
    kyber_decompress_dv4(ct + 960, v);

    uint8_t m_prime[32];
    mem_zero(m_prime, 32);
    for (int c = 0; c < 256; ++c) {
        int32_t w = v[c] - inner[c];
        if (w < 0) w += KYBER_Q;
        uint32_t bit = (((uint32_t)w * 4u + 3329u) / 6658u) & 1u; /* Compress_1(w) */
        if (bit) m_prime[c >> 3] |= (uint8_t)(1u << (c & 7));
    }

    uint8_t m_and_h[64], kr[64];
    mem_copy(m_and_h, m_prime, 32);
    mem_copy(m_and_h + 32, h_ek, 32);
    sha3_512_once(m_and_h, 64, kr);

    uint8_t z_and_c[32 + 1088], k_bar[32], ct_prime[1088];
    mem_copy(z_and_c, z_rej, 32);
    mem_copy(z_and_c + 32, ct, 1088);
    shake256_once(z_and_c, sizeof(z_and_c), k_bar, 32);

    kyber_pke_encrypt(ek_pke, m_prime, kr + 32, ct_prime);

    /* Constant-time ciphertext comparison & implicit rejection mux */
    uint32_t diff = 0;
    for (int i = 0; i < 1088; ++i) diff |= (uint32_t)(ct[i] ^ ct_prime[i]);
    uint8_t mask = (uint8_t)((0u - (diff != 0u)) & 0xFFu); /* 0x00 if match, 0xFF if mismatch */
    for (int i = 0; i < 32; ++i) {
        ss_out[i] = (uint8_t)((kr[i] & ~mask) | (k_bar[i] & mask));
    }
    return 0;
}

/* =====================================================================
 * 4. NIST FIPS-204 ML-DSA-65 (PURE-MODE LATTICE SIGNATURE VERIFICATION)
 * ===================================================================== */
#define DSA_Q      8380417
#define DSA_K      6
#define DSA_L      5
#define DSA_TAU    49
#define DSA_GAMMA1 524288
#define DSA_GAMMA2 261888
#define DSA_BETA   196
#define DSA_OMEGA  55

static void dsa_ntt(int32_t w[256]) {
    int m = 0;
    for (int len = 128; len >= 1; len >>= 1) {
        for (int start = 0; start < 256; start += 2 * len) {
            int64_t z = g_tbl->dsa_zetas[++m];
            for (int j = start; j < start + len; ++j) {
                int32_t t = (int32_t)((z * (int64_t)w[j + len]) % DSA_Q);
                int32_t sub = w[j] - t;
                if (sub < 0) sub += DSA_Q;
                w[j + len] = sub;
                int32_t add = w[j] + t;
                if (add >= DSA_Q) add -= DSA_Q;
                w[j] = add;
            }
        }
    }
}

static void dsa_invntt(int32_t w[256]) {
    int m = 256;
    for (int len = 1; len < 256; len <<= 1) {
        for (int start = 0; start < 256; start += 2 * len) {
            int64_t z = DSA_Q - g_tbl->dsa_zetas[--m];
            for (int j = start; j < start + len; ++j) {
                int32_t t = w[j];
                int32_t add = t + w[j + len];
                if (add >= DSA_Q) add -= DSA_Q;
                w[j] = add;
                int32_t diff = t - w[j + len];
                if (diff < 0) diff += DSA_Q;
                w[j + len] = (int32_t)((z * (int64_t)diff) % DSA_Q);
            }
        }
    }
    for (int j = 0; j < 256; ++j) {
        w[j] = (int32_t)(((int64_t)w[j] * 8347681LL) % DSA_Q);
    }
}

static void dsa_rej_ntt_poly(const uint8_t rho[32], uint8_t s_col, uint8_t r_row, int32_t out[256]) {
    uint8_t seed[34];
    mem_copy(seed, rho, 32);
    seed[32] = s_col;
    seed[33] = r_row;
    KeccakCtx xof;
    keccak_init(&xof, 168); /* SHAKE-128 */
    keccak_absorb(&xof, seed, 34);
    keccak_finalize(&xof, 0x1F);

    int cnt = 0;
    uint8_t b[3];
    while (cnt < 256) {
        keccak_squeeze(&xof, b, 3);
        uint32_t val = (uint32_t)b[0] | ((uint32_t)b[1] << 8) | (((uint32_t)b[2] & 0x7Fu) << 16);
        if (val < DSA_Q) out[cnt++] = (int32_t)val;
    }
}

static void dsa_sample_in_ball(const uint8_t c_tilde[48], int32_t c_poly[256]) {
    mem_zero(c_poly, sizeof(int32_t) * 256);
    KeccakCtx xof;
    keccak_init(&xof, 136); /* SHAKE-256 */
    keccak_absorb(&xof, c_tilde, 48);
    keccak_finalize(&xof, 0x1F);

    uint8_t sbytes[8];
    keccak_squeeze(&xof, sbytes, 8);
    uint64_t signs = read_u64_le(sbytes);

    uint8_t jb;
    for (int i = 256 - DSA_TAU; i < 256; ++i) {
        do {
            keccak_squeeze(&xof, &jb, 1);
        } while ((int)jb > i);
        c_poly[i] = c_poly[jb];
        c_poly[jb] = (signs & 1ULL) ? (DSA_Q - 1) : 1;
        signs >>= 1;
    }
}

static uint32_t dsa_use_hint(uint8_t hint, int32_t r) {
    /* FIPS-204 Algorithms 35 (Decompose) & 40 (UseHint) for gamma2 = (q-1)/32 = 261888 (m = 16) */
    const int32_t two_g2 = 2 * DSA_GAMMA2; /* 523776 */
    int32_t r_plus = r % DSA_Q;
    if (r_plus < 0) r_plus += DSA_Q;

    int32_t r0 = r_plus % two_g2;
    if (r0 > DSA_GAMMA2) r0 -= two_g2;

    int32_t r1;
    if (r_plus - r0 == DSA_Q - 1) {
        r1 = 0;
        r0 = r0 - 1;
    } else {
        r1 = (r_plus - r0) / two_g2;
    }
    if (!hint) return (uint32_t)r1;
    if (r0 > 0) return (uint32_t)((r1 + 1) & 15);
    return (uint32_t)((r1 - 1 + 16) & 15);
}

EXPORT("rv1_wasm_mldsa65_verify")
int32_t rv1_wasm_mldsa65_verify(
    const uint8_t* pk,
    const uint8_t* msg,
    int32_t msg_len,
    const uint8_t* sig,
    int32_t sig_len
) {
    if (!g_tbl || sig_len != 3309 || msg_len < 0) return 0;

    /* 1. Unpack public key pk = rho (32B) || t1_packed (1920B, 10 bits/coeff) */
    const uint8_t* rho = pk;
    int32_t t1_shift_hat[DSA_K][256];
    const uint8_t* tp = pk + 32;
    for (int i = 0; i < DSA_K; ++i) {
        for (int j = 0; j < 64; ++j) {
            const uint8_t* p = tp + (i * 64 + j) * 5;
            uint32_t v0 = ((uint32_t)p[0] | ((uint32_t)p[1] << 8)) & 0x3FFu;
            uint32_t v1 = (((uint32_t)p[1] >> 2) | ((uint32_t)p[2] << 6)) & 0x3FFu;
            uint32_t v2 = (((uint32_t)p[2] >> 4) | ((uint32_t)p[3] << 4)) & 0x3FFu;
            uint32_t v3 = (((uint32_t)p[3] >> 6) | ((uint32_t)p[4] << 2)) & 0x3FFu;
            t1_shift_hat[i][4 * j + 0] = (int32_t)(v0 << 13);
            t1_shift_hat[i][4 * j + 1] = (int32_t)(v1 << 13);
            t1_shift_hat[i][4 * j + 2] = (int32_t)(v2 << 13);
            t1_shift_hat[i][4 * j + 3] = (int32_t)(v3 << 13);
        }
        dsa_ntt(t1_shift_hat[i]);
    }

    /* 2. Unpack signature sig = c_tilde (48B) || z (5 * 640 = 3200B, 20 bits/coeff) || h (61B) */
    const uint8_t* c_tilde = sig;
    const uint8_t* zp = sig + 48;
    int32_t z_hat[DSA_L][256];
    for (int i = 0; i < DSA_L; ++i) {
        for (int j = 0; j < 128; ++j) {
            const uint8_t* p = zp + (i * 128 + j) * 5;
            uint32_t r0 = ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16)) & 0xFFFFFu;
            uint32_t r1 = (((uint32_t)p[2] >> 4) | ((uint32_t)p[3] << 4) | ((uint32_t)p[4] << 12)) & 0xFFFFFu;
            int32_t z0 = DSA_GAMMA1 - (int32_t)r0;
            int32_t z1 = DSA_GAMMA1 - (int32_t)r1;
            int32_t az0 = z0 < 0 ? -z0 : z0;
            int32_t az1 = z1 < 0 ? -z1 : z1;
            if (az0 >= (DSA_GAMMA1 - DSA_BETA) || az1 >= (DSA_GAMMA1 - DSA_BETA)) return 0;
            z_hat[i][2 * j] = z0 >= 0 ? z0 : (z0 + DSA_Q);
            z_hat[i][2 * j + 1] = z1 >= 0 ? z1 : (z1 + DSA_Q);
        }
        dsa_ntt(z_hat[i]);
    }

    /* Unpack & validate hint vector h (FIPS-204 Algorithm 21 HintBitUnpack) */
    const uint8_t* hp = sig + 48 + 3200;
    uint8_t hints[DSA_K][256];
    mem_zero(hints, sizeof(hints));
    int idx = 0;
    for (int i = 0; i < DSA_K; ++i) {
        int limit = hp[DSA_OMEGA + i];
        if (limit < idx || limit > DSA_OMEGA) return 0;
        int first = idx;
        while (idx < limit) {
            if (idx > first && hp[idx] <= hp[idx - 1]) return 0;
            hints[i][hp[idx]] = 1;
            idx++;
        }
    }
    while (idx < DSA_OMEGA) {
        if (hp[idx] != 0) return 0;
        idx++;
    }

    /* 3. Compute tr = SHAKE256(pk, 64) and mu = SHAKE256(tr || 0x00 || 0x00 || msg, 64) */
    uint8_t tr[64], mu[64];
    shake256_once(pk, 1952, tr, 64);

    KeccakCtx mu_ctx;
    keccak_init(&mu_ctx, 136);
    keccak_absorb(&mu_ctx, tr, 64);
    const uint8_t pure_hdr[2] = {0x00, 0x00}; /* Pure ML-DSA empty context domain separator */
    keccak_absorb(&mu_ctx, pure_hdr, 2);
    keccak_absorb(&mu_ctx, msg, (size_t)msg_len);
    keccak_finalize(&mu_ctx, 0x1F);
    keccak_squeeze(&mu_ctx, mu, 64);

    /* 4. Challenge c_hat = NTT(SampleInBall(c_tilde)) */
    int32_t c_hat[256];
    dsa_sample_in_ball(c_tilde, c_hat);
    dsa_ntt(c_hat);

    /* 5. Reconstruct w1' and pack w1Encode (768 bytes, 4 bits/coeff) */
    uint8_t w1_packed[DSA_K * 128];
    int32_t a_ij[256], w_approx[256];
    for (int i = 0; i < DSA_K; ++i) {
        mem_zero(w_approx, sizeof(w_approx));
        for (int j = 0; j < DSA_L; ++j) {
            dsa_rej_ntt_poly(rho, (uint8_t)j, (uint8_t)i, a_ij);
            for (int n = 0; n < 256; ++n) {
                int32_t prod = (int32_t)(((int64_t)a_ij[n] * (int64_t)z_hat[j][n]) % DSA_Q);
                int32_t s = w_approx[n] + prod;
                if (s >= DSA_Q) s -= DSA_Q;
                w_approx[n] = s;
            }
        }
        for (int n = 0; n < 256; ++n) {
            int32_t ct1 = (int32_t)(((int64_t)c_hat[n] * (int64_t)t1_shift_hat[i][n]) % DSA_Q);
            int32_t d = w_approx[n] - ct1;
            if (d < 0) d += DSA_Q;
            w_approx[n] = d;
        }
        dsa_invntt(w_approx);
        for (int j = 0; j < 128; ++j) {
            uint32_t u0 = dsa_use_hint(hints[i][2 * j], w_approx[2 * j]);
            uint32_t u1 = dsa_use_hint(hints[i][2 * j + 1], w_approx[2 * j + 1]);
            w1_packed[i * 128 + j] = (uint8_t)((u0 & 0x0Fu) | ((u1 & 0x0Fu) << 4));
        }
    }

    /* 6. c_tilde' = SHAKE256(mu || w1_packed, 48) */
    KeccakCtx ch_ctx;
    uint8_t c_tilde_prime[48];
    keccak_init(&ch_ctx, 136);
    keccak_absorb(&ch_ctx, mu, 64);
    keccak_absorb(&ch_ctx, w1_packed, sizeof(w1_packed));
    keccak_finalize(&ch_ctx, 0x1F);
    keccak_squeeze(&ch_ctx, c_tilde_prime, 48);

    uint32_t diff = 0;
    for (int i = 0; i < 48; ++i) diff |= (uint32_t)(c_tilde[i] ^ c_tilde_prime[i]);
    return diff == 0u ? 1 : 0;
}

/* =====================================================================
 * 5. PURE FIPS-202 SHAKE-256 FISHER-YATES HYPERPRIOR CIPHER & 14-BIT rANS
 * ===================================================================== */
EXPORT("rv1_wasm_decrypt_hyperprior")
void rv1_wasm_decrypt_hyperprior(
    const int32_t* z_enc,
    int32_t C,
    int32_t hw,
    const uint8_t* key32,
    uint32_t frame_id,
    int32_t* z_out,
    int32_t* scratch_perm
) {
    uint8_t msg[52];
    mem_copy(msg, key32, 32);
    static const char tag[14] = {'|','R','V','1','_','Z','_','F','Y','_','V','1','6','|'};
    mem_copy(msg + 32, tag, 14);
    for (int b = 0; b < 4; ++b) msg[46 + b] = (uint8_t)((frame_id >> (8 * b)) & 0xFFu);

    for (int32_t c = 0; c < C; ++c) {
        msg[50] = (uint8_t)(c & 0xFF);
        msg[51] = (uint8_t)((c >> 8) & 0xFF);
        KeccakCtx xof;
        keccak_init(&xof, 136);
        keccak_absorb(&xof, msg, 52);
        keccak_finalize(&xof, 0x1F);

        for (int32_t i = 0; i < hw; ++i) scratch_perm[i] = i;
        uint8_t rb[4];
        for (int32_t i = hw - 1; i > 0; --i) {
            keccak_squeeze(&xof, rb, 4);
            uint32_t r = read_u32_le(rb);
            int32_t j = (int32_t)(((uint64_t)r * (uint64_t)(i + 1)) >> 32);
            int32_t tmp = scratch_perm[i];
            scratch_perm[i] = scratch_perm[j];
            scratch_perm[j] = tmp;
        }
        const int32_t* src_c = z_enc + c * hw;
        int32_t* dst_c = z_out + c * hw;
        uint8_t sb = 0;
        for (int32_t k = 0; k < hw; ++k) {
            if ((k & 7) == 0) keccak_squeeze(&xof, &sb, 1);
            int32_t sg = ((sb >> (k & 7)) & 1u) ? -1 : 1;
            dst_c[scratch_perm[k]] = src_c[k] * sg;
        }
    }
}

static void apply_stripe_sign_mask(int32_t* data, int32_t len, const uint8_t* key32, uint64_t nonce) {
    if (len <= 0) return;
    uint8_t msg[54];
    mem_copy(msg, key32, 32);
    static const char tag[14] = {'|','R','V','1','_','S','I','G','N','_','V','1','6','|'};
    mem_copy(msg + 32, tag, 14);
    write_u64_le(msg + 46, nonce);

    KeccakCtx xof;
    keccak_init(&xof, 136);
    keccak_absorb(&xof, msg, 54);
    keccak_finalize(&xof, 0x1F);

    int32_t i = 0;
    uint8_t wb[8];
    for (; i + 64 <= len; i += 64) {
        keccak_squeeze(&xof, wb, 8);
        uint64_t bits = read_u64_le(wb);
        for (int b = 0; b < 64; ++b) {
            int32_t v = data[i + b];
            if (v != 0 && ((bits >> b) & 1ULL)) data[i + b] = -v;
        }
    }
    if (i < len) {
        keccak_squeeze(&xof, wb, 8);
        uint64_t bits = read_u64_le(wb);
        for (int b = 0; i + b < len; ++b) {
            int32_t v = data[i + b];
            if (v != 0 && ((bits >> b) & 1ULL)) data[i + b] = -v;
        }
    }
}

static int32_t rans_decode_gaussian_single(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* sidx,
    int32_t count,
    int32_t* out_syms
) {
    if (in_len < 8) return -1;
    uint32_t esc_len = read_u32_le(in_buf);
    if (8u + esc_len > (uint32_t)in_len) return -1;

    uint32_t esc_pos = 4;
    uint32_t esc_end = 4 + esc_len;
    uint32_t ptr = esc_end;
    uint32_t buf_end = (uint32_t)in_len;

    uint32_t state = ((uint32_t)in_buf[ptr] << 24) | ((uint32_t)in_buf[ptr + 1] << 16) |
                     ((uint32_t)in_buf[ptr + 2] << 8) | (uint32_t)in_buf[ptr + 3];
    ptr += 4;

    for (int32_t i = 0; i < count; ++i) {
        uint32_t s = sidx[i];
        if (s >= NUM_SCALES) s = NUM_SCALES - 1;

        uint32_t cf = state & (RANS_M - 1);
        uint32_t sym = g_tbl->lut[s][cf];
        uint32_t f = g_tbl->freq[s][sym];
        uint32_t c = g_tbl->cum[s][sym];
        state = f * (state >> RANS_SCALE_BITS) + (cf - c);

        while (state < RANS_L && ptr < buf_end) {
            state = (state << 8) | (uint32_t)in_buf[ptr++];
        }

        if (sym == ESC_SYM) {
            uint32_t u = 0, shift = 0;
            while (esc_pos < esc_end) {
                uint8_t b = in_buf[esc_pos++];
                u |= (uint32_t)(b & 0x7Fu) << shift;
                if ((b & 0x80u) == 0) break;
                shift += 7;
            }
            int32_t mag = (int32_t)((u >> 1) + 1u);
            out_syms[i] = (u & 1u) ? -mag : mag;
        } else {
            out_syms[i] = (int32_t)sym - MAX_SYM_ABS;
        }
    }
    return 0;
}

EXPORT("rv1_wasm_rans_decode_gaussian_mt")
int32_t rv1_wasm_rans_decode_gaussian_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* sidx,
    int32_t count,
    int32_t* out_syms
) {
    if (!g_tbl || in_len < 5) return -1;
    uint32_t num_stripes = in_buf[0];
    if (num_stripes < 1 || num_stripes > 16 || (uint32_t)in_len < 1u + 4u * num_stripes) return -1;

    uint32_t clens[16];
    uint32_t pos = 1;
    for (uint32_t s = 0; s < num_stripes; ++s) {
        clens[s] = read_u32_le(in_buf + pos);
        pos += 4;
    }
    int32_t base_sz = count / (int32_t)num_stripes;
    for (uint32_t s = 0; s < num_stripes; ++s) {
        int32_t start = (int32_t)s * base_sz;
        int32_t end = (s == num_stripes - 1) ? count : (start + base_sz);
        if (pos + clens[s] > (uint32_t)in_len) return -1;
        if (rans_decode_gaussian_single(in_buf + pos, (int32_t)clens[s], sidx + start, end - start, out_syms + start) != 0)
            return -1;
        pos += clens[s];
    }
    return 0;
}

EXPORT("rv1_wasm_rans_decode_checkerboard_mt")
int32_t rv1_wasm_rans_decode_checkerboard_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* sidx_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t parity,
    const uint8_t* sign_key,
    int32_t has_sign_key,
    uint32_t nonce_lo,
    uint32_t nonce_hi,
    float* out_rbar_f32,
    int32_t out_ch_offset,
    uint8_t* scratch_flat_idx,
    int32_t* scratch_flat_out
) {
    int32_t half_w = W >> 1;
    int32_t half_count = C * H * half_w;
    for (int32_t c = 0; c < C; ++c) {
        int32_t ch_par = (parity == 2) ? (c < (C >> 1) ? 1 : 0) : (parity & 1);
        int32_t ip_base = c * H * W;
        int32_t di_base = c * H * half_w;
        for (int32_t y = 0; y < H; ++y) {
            int32_t x_off = (y & 1) ^ ch_par;
            const uint8_t* irow = sidx_chw + ip_base + y * W;
            uint8_t* dirow = scratch_flat_idx + di_base + y * half_w;
            for (int32_t j = 0; j < half_w; ++j) dirow[j] = irow[2 * j + x_off];
        }
    }
    if (rv1_wasm_rans_decode_gaussian_mt(in_buf, in_len, scratch_flat_idx, half_count, scratch_flat_out) != 0) {
        return -1;
    }
    uint64_t frame_nonce = (uint64_t)nonce_lo | ((uint64_t)nonce_hi << 32);
    for (int32_t c = 0; c < C; ++c) {
        int32_t ch_par = (parity == 2) ? (c < (C >> 1) ? 1 : 0) : (parity & 1);
        int32_t sp_off = c * H * half_w;
        if (has_sign_key) {
            uint64_t ch_nonce = frame_nonce ^ ((uint64_t)c * 0x9e3779b97f4a7c15ULL) ^
                                ((uint64_t)ch_par * 0xbf58476d1ce4e5b9ULL);
            apply_stripe_sign_mask(scratch_flat_out + sp_off, H * half_w, sign_key, ch_nonce);
        }
        int32_t dp_base = (out_ch_offset + c) * H * W;
        for (int32_t y = 0; y < H; ++y) {
            int32_t x_off = (y & 1) ^ ch_par;
            const int32_t* srow = scratch_flat_out + sp_off + y * half_w;
            float* drow = out_rbar_f32 + dp_base + y * W;
            for (int32_t j = 0; j < half_w; ++j) drow[2 * j + x_off] = (float)srow[j];
        }
    }
    return 0;
}

static int32_t decode_empirical_14bit_stream(
    const uint8_t* buf,
    uint32_t* pos_io,
    uint32_t end,
    int32_t is_binary,
    int32_t* dst,
    int32_t max_dst,
    uint8_t* lut_16k
) {
    uint32_t p = *pos_io;
    if (p + 4 > end) return -1;
    uint32_t count = read_u32_le(buf + p);
    p += 4;
    if ((int32_t)count > max_dst) return -1;
    if (count == 0) {
        *pos_io = p;
        return 0;
    }
    if (p + 2 > end) return -1;
    uint32_t nz_bins = (uint32_t)buf[p] | ((uint32_t)buf[p + 1] << 8);
    p += 2;

    uint16_t freq[256], cum[257];
    mem_zero(freq, sizeof(freq));
    for (uint32_t b = 0; b < nz_bins; ++b) {
        if (p + 3 > end) return -1;
        uint8_t sym = buf[p++];
        uint16_t fq = (uint16_t)buf[p] | ((uint16_t)buf[p + 1] << 8);
        p += 2;
        freq[sym] = fq;
    }
    uint32_t c = 0;
    for (uint32_t s = 0; s < 256; ++s) {
        cum[s] = (uint16_t)c;
        for (uint32_t k = 0; k < freq[s]; ++k) {
            if (c + k < RANS_M) lut_16k[c + k] = (uint8_t)s;
        }
        c += freq[s];
    }
    if (c != RANS_M) return -1;

    if (p + 4 > end) return -1;
    uint32_t esc_len = read_u32_le(buf + p);
    p += 4;
    uint32_t esc_p = p, esc_end = p + esc_len;
    p += esc_len;
    if (p + 8 > end) return -1;

    uint32_t state = ((uint32_t)buf[p] << 24) | ((uint32_t)buf[p + 1] << 16) |
                     ((uint32_t)buf[p + 2] << 8) | (uint32_t)buf[p + 3];
    p += 4;
    uint32_t rlen = read_u32_le(buf + p);
    p += 4;
    uint32_t rp = p, rend = p + rlen;
    if (rend > end) return -1;
    p = rend;

    for (uint32_t i = 0; i < count; ++i) {
        uint32_t cf = state & (RANS_M - 1);
        uint32_t sym = lut_16k[cf];
        uint32_t f = freq[sym];
        uint32_t cs = cum[sym];
        state = f * (state >> RANS_SCALE_BITS) + (cf - cs);
        while (state < RANS_L && rp < rend) state = (state << 8) | (uint32_t)buf[rp++];
        if (is_binary) {
            dst[i] = sym != 0 ? 1 : 0;
        } else if (sym < 254) {
            dst[i] = (int32_t)sym - 127;
        } else {
            uint32_t u = 0, sh = 0;
            while (esc_p < esc_end) {
                uint8_t b = buf[esc_p++];
                u |= (uint32_t)(b & 0x7Fu) << sh;
                if ((b & 0x80u) == 0) break;
                sh += 7;
            }
            int32_t mag = (int32_t)((u >> 1) + 1u);
            dst[i] = (u & 1u) ? -mag : mag;
        }
    }
    *pos_io = p;
    return (int32_t)count;
}

EXPORT("rv1_wasm_rans_decode_detail_2d_mt")
int32_t rv1_wasm_rans_decode_detail_2d_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t C,
    int32_t H,
    int32_t W,
    const uint8_t* sign_key,
    int32_t has_sign_key,
    uint32_t nonce_lo,
    uint32_t nonce_hi,
    int32_t* out_chw,
    int32_t* scratch_i32,
    int32_t scratch_i32_cap,
    uint8_t* scratch_lut16k
) {
    if (in_len < 7 || in_buf[0] != 0xD2 || in_buf[1] != C) return -1;
    uint32_t num_stripes = in_buf[2];
    if (num_stripes < 1 || num_stripes > 16 || in_len < (int32_t)(3 + 4 * num_stripes)) return -1;

    uint32_t clens[16];
    uint32_t pos = 3;
    for (uint32_t s = 0; s < num_stripes; ++s) {
        clens[s] = read_u32_le(in_buf + pos);
        pos += 4;
    }
    int32_t th = H >> 3, tw = W >> 3;
    int32_t total_trows = C * th;
    int32_t plane = H * W;
    mem_zero(out_chw, (size_t)(C * plane) * sizeof(int32_t));
    uint64_t frame_nonce = (uint64_t)nonce_lo | ((uint64_t)nonce_hi << 32);

    for (uint32_t s = 0; s < num_stripes; ++s) {
        int32_t tr0 = (total_trows * (int32_t)s) / (int32_t)num_stripes;
        int32_t tr1 = (total_trows * (int32_t)(s + 1)) / (int32_t)num_stripes;
        uint32_t s_end = pos + clens[s];
        if (s_end > (uint32_t)in_len) return -1;
        uint32_t p = pos;
        pos = s_end;

        int32_t used = 0;
        int32_t* tflags = scratch_i32;
        int32_t nf = decode_empirical_14bit_stream(in_buf, &p, s_end, 1, tflags, scratch_i32_cap, scratch_lut16k);
        if (nf < 0) return -1;
        used += nf;

        int32_t* buckets[4];
        int32_t bpos[4] = {0, 0, 0, 0};
        for (int b = 0; b < 4; ++b) {
            buckets[b] = scratch_i32 + used;
            int32_t nb = decode_empirical_14bit_stream(
                in_buf, &p, s_end, 0, buckets[b], scratch_i32_cap - used, scratch_lut16k
            );
            if (nb < 0) return -1;
            used += nb;
        }

        uint8_t tmsg[66];
        if (has_sign_key) {
            mem_copy(tmsg, sign_key, 32);
            static const char ttag[14] = {'|','R','V','1','_','T','I','L','E','_','V','1','6','|'};
            mem_copy(tmsg + 32, ttag, 14);
            write_u64_le(tmsg + 46, frame_nonce);
        }

        for (int32_t tr = tr0; tr < tr1; ++tr) {
            int32_t c = tr / th;
            int32_t ty0 = (tr % th) * 8;
            int32_t band_tr_first = tr0 > (c * th) ? tr0 : (c * th);
            int32_t band_y_min = (band_tr_first - c * th) * 8;
            int32_t band_off = c * plane;
            int32_t wl = (c % 3 == 0) ? 2 : 1;
            int32_t wt = (c % 3 == 1) ? 2 : 1;

            for (int32_t tx = 0; tx < tw; ++tx) {
                int32_t tidx = (tr - tr0) * tw + tx;
                if (tflags[tidx] == 0) continue;
                int32_t tx0 = tx * 8;
                uint64_t tmask = 0ULL;
                if (has_sign_key) {
                    uint32_t uc = (uint32_t)c, uty = (uint32_t)ty0, utx = (uint32_t)tx0;
                    for (int b = 0; b < 4; ++b) {
                        tmsg[54 + b] = (uint8_t)((uc >> (8 * b)) & 0xFFu);
                        tmsg[58 + b] = (uint8_t)((uty >> (8 * b)) & 0xFFu);
                        tmsg[62 + b] = (uint8_t)((utx >> (8 * b)) & 0xFFu);
                    }
                    uint8_t tm8[8];
                    shake256_once(tmsg, 66, tm8, 8);
                    tmask = read_u64_le(tm8);
                }
                for (int32_t dy = 0; dy < 8; ++dy) {
                    int32_t y = ty0 + dy;
                    int32_t row_off = band_off + y * W;
                    int32_t prev_row_off = band_off + (y - 1) * W;
                    for (int32_t dx = 0; dx < 8; ++dx) {
                        int32_t x = tx0 + dx;
                        int32_t l = (x > 0) ? out_chw[row_off + x - 1] : 0;
                        if (l < 0) l = -l;
                        int32_t t = (y > band_y_min) ? out_chw[prev_row_off + x] : 0;
                        if (t < 0) t = -t;
                        int32_t tl = (x > 0 && y > band_y_min) ? out_chw[prev_row_off + x - 1] : 0;
                        if (tl < 0) tl = -tl;
                        int32_t e = wl * l + wt * t + tl;
                        int32_t ctx = (e == 0) ? 0 : (e <= 2 ? 1 : (e <= 5 ? 2 : 3));
                        int32_t v = buckets[ctx][bpos[ctx]++];
                        if (v != 0 && ((tmask >> (dy * 8 + dx)) & 1ULL)) v = -v;
                        out_chw[row_off + x] = v;
                    }
                }
            }
        }
    }
    return 0;
}

/* =====================================================================
 * 6. WET-PAPER VITERBI STC (h=7) BLIND SYNDROME EXTRACTOR
 * ===================================================================== */
static const uint8_t STC_COLS_H7[11][10] = {
    {0}, {0},
    {71, 109},
    {95, 101, 121},
    {81, 95, 107, 121},
    {75, 95, 97, 105, 117},
    {73, 83, 95, 103, 109, 123},
    {69, 77, 93, 107, 111, 115, 121},
    {69, 79, 81, 89, 93, 99, 107, 119},
    {69, 79, 81, 89, 93, 99, 107, 119, 125},
    {69, 75, 77, 83, 91, 95, 101, 109, 115, 123}
};

static uint64_t gcd_u64(uint64_t a, uint64_t b) {
    while (b != 0ULL) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

EXPORT("rv1_wasm_stc_extract_subbands")
int32_t rv1_wasm_stc_extract_subbands(
    const int32_t* q_detail_chw,
    int32_t half_h,
    int32_t half_w,
    const uint8_t* k_steg32,
    int32_t payload_byte_len,
    uint8_t* out_payload
) {
    uint64_t total_n = (uint64_t)(2 * half_h * half_w);
    uint32_t M = (uint32_t)(payload_byte_len + 2) * 8u;
    uint32_t w = (uint32_t)(total_n / (uint64_t)M);
    if (w > 10u) w = 10u;
    if (w < 2u) return -1;
    const uint8_t* cols = STC_COLS_H7[w];

    uint8_t msg[49];
    mem_copy(msg, k_steg32, 32);
    static const char tag[17] = {'|','R','V','1','_','S','T','C','_','C','O','P','R','I','M','E','|'};
    mem_copy(msg + 32, tag, 17);
    uint8_t d16[16];
    shake256_once(msg, 49, d16, 16);
    uint64_t r0 = read_u64_le(d16);
    uint64_t r1 = read_u64_le(d16 + 8);

    uint64_t pos = r0 % total_n;
    uint64_t stride = (r1 % total_n) | 1ULL;
    while (gcd_u64(stride, total_n) != 1ULL) {
        stride = (stride + 1ULL) % total_n;
        if (stride == 0ULL) stride = 1ULL;
    }

    uint32_t state = 0;
    uint8_t hdr0 = 0, hdr1 = 0;
    mem_zero(out_payload, (size_t)payload_byte_len);

    for (uint32_t block = 0; block < M; ++block) {
        for (uint32_t j = 0; j < w; ++j) {
            int32_t v = q_detail_chw[(uint32_t)pos];
            if (v < 0) v = -v;
            if (v & 1) state ^= cols[j];
            pos += stride;
            if (pos >= total_n) pos -= total_n;
        }
        uint32_t bit = state & 1u;
        state >>= 1;
        if (bit) {
            uint32_t byte_i = block >> 3;
            uint8_t bmask = (uint8_t)(1u << (block & 7u));
            if (byte_i == 0) hdr0 |= bmask;
            else if (byte_i == 1) hdr1 |= bmask;
            else if ((int32_t)(byte_i - 2u) < payload_byte_len) out_payload[byte_i - 2u] |= bmask;
        }
    }
    int32_t hdr_len = (int32_t)hdr0 | ((int32_t)hdr1 << 8);
    return hdr_len < payload_byte_len ? hdr_len : payload_byte_len;
}
