/*
 * Resoa-V1 (RV1) Native C++ / WASM Cryptographic & rANS Entropy Core
 *
 * Implements:
 *   1. 32-bit state rANS encoder & O(1)-LUT decoder (public domain, Jarek Duda 2013)
 *      with 64 logarithmically spaced discrete Gaussian CDF tables + escape coding.
 *   2. Fast zero-run + signed-magnitude rANS codec for Level-1 wavelet detail subbands.
 *   3. NIST FIPS-203 ML-KEM-768 key encapsulation (OpenSSL 3.5+ EVP or liboqs).
 *   4. NIST FIPS-204 ML-DSA-65 provenance signing & verification (OpenSSL 3.5+ EVP or liboqs).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#ifdef RV1_USE_LIBOQS
#include <oqs/oqs.h>
#else
#include <openssl/evp.h>
#include <openssl/core_names.h>
#endif

namespace {

constexpr uint32_t RANS_SCALE_BITS = 14;
constexpr uint32_t RANS_M = 1u << RANS_SCALE_BITS;   // 16384 (14-bit precision)
constexpr uint32_t RANS_L = 1u << 18;                // 262144 (fits cleanly in uint32_t)
constexpr int32_t  MAX_SYM_ABS = 127;                // [-127..+127] => 255 core symbols
constexpr uint16_t ESC_SYM = 255;                    // Symbol 255 = escape for |x| > active_rad[s]
constexpr uint16_t ALPHABET_SIZE = 256;
constexpr int      NUM_SCALES = 64;
constexpr double   SCALE_MIN = 0.11;
constexpr double   SCALE_MAX = 40.0;

struct ScaleTableSet {
    double   scales[NUM_SCALES];
    int32_t  active_rad[NUM_SCALES];
    uint16_t freq[NUM_SCALES][ALPHABET_SIZE];
    uint16_t cum[NUM_SCALES][ALPHABET_SIZE + 1];
    uint8_t  lut[NUM_SCALES][RANS_M];
    bool     initialized = false;

    void ensure_init() {
        if (initialized) return;
        const double log_min = std::log(SCALE_MIN);
        const double log_max = std::log(SCALE_MAX);
        const double inv_sqrt2 = 0.7071067811865475;

        for (int s = 0; s < NUM_SCALES; ++s) {
            double frac = static_cast<double>(s) / static_cast<double>(NUM_SCALES - 1);
            double sigma = std::exp(log_min + frac * (log_max - log_min));
            scales[s] = sigma;

            // Active symmetric support [-rad, +rad] prevents tail symbols from stealing probability mass
            int32_t rad = std::min(MAX_SYM_ABS, std::max(1, static_cast<int32_t>(std::ceil(6.0 * sigma))));
            active_rad[s] = rad;

            double probs[ALPHABET_SIZE] = {0.0};
            double sum_p = 0.0;
            uint32_t active_count = 0;
            for (int v = -rad; v <= rad; ++v) {
                double upper = (static_cast<double>(v) + 0.5) / sigma * inv_sqrt2;
                double lower = (static_cast<double>(v) - 0.5) / sigma * inv_sqrt2;
                double p = 0.5 * (std::erf(upper) - std::erf(lower));
                if (p < 1e-12) p = 1e-12;
                probs[v + MAX_SYM_ABS] = p;
                sum_p += p;
                active_count++;
            }
            // Tail probability reserved for escape symbol
            double tail = std::max(1.0 - sum_p, 1e-7);
            probs[ESC_SYM] = tail;
            sum_p += tail;
            active_count++;

            uint32_t total = 0;
            int max_idx = MAX_SYM_ABS;
            for (int i = 0; i < ALPHABET_SIZE; ++i) {
                if (probs[i] <= 0.0) {
                    freq[s][i] = 0;
                } else {
                    uint32_t f = static_cast<uint32_t>(
                        std::llround((probs[i] / sum_p) * (RANS_M - active_count))
                    ) + 1u;
                    freq[s][i] = static_cast<uint16_t>(f);
                    total += f;
                    if (freq[s][i] > freq[s][max_idx]) max_idx = i;
                }
            }
            while (total > RANS_M) {
                if (freq[s][max_idx] > 1) {
                    freq[s][max_idx]--;
                    total--;
                } else {
                    for (int i = 0; i < ALPHABET_SIZE && total > RANS_M; ++i) {
                        if (freq[s][i] > 1) { freq[s][i]--; total--; }
                    }
                }
            }
            while (total < RANS_M) {
                freq[s][max_idx]++;
                total++;
            }

            uint16_t c = 0;
            for (int i = 0; i < ALPHABET_SIZE; ++i) {
                cum[s][i] = c;
                for (uint16_t k = 0; k < freq[s][i]; ++k) {
                    lut[s][c + k] = static_cast<uint8_t>(i);
                }
                c += freq[s][i];
            }
            cum[s][ALPHABET_SIZE] = c;
        }
        initialized = true;
    }
};

static ScaleTableSet g_tables;

inline void write_zigzag_varint(std::vector<uint8_t>& buf, int32_t v) {
    uint32_t u = (static_cast<uint32_t>(v) << 1) ^ static_cast<uint32_t>(v >> 31);
    while (u >= 0x80u) {
        buf.push_back(static_cast<uint8_t>((u & 0x7Fu) | 0x80u));
        u >>= 7;
    }
    buf.push_back(static_cast<uint8_t>(u));
}

inline int32_t read_zigzag_varint(const uint8_t*& p, const uint8_t* end) {
    uint32_t u = 0;
    int shift = 0;
    while (p < end) {
        uint8_t b = *p++;
        u |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) break;
        shift += 7;
    }
    return static_cast<int32_t>((u >> 1) ^ (~(u & 1u) + 1u));
}

} // namespace

extern "C" {

void rv1_init_tables() {
    g_tables.ensure_init();
}

void rv1_get_scale_grid(double* out_scales_64) {
    g_tables.ensure_init();
    std::memcpy(out_scales_64, g_tables.scales, sizeof(double) * NUM_SCALES);
}

/*
 * Encode `count` signed int32 symbols with per-symbol Gaussian scale indices in [0..63].
 * Format: [4B esc_len] [esc_varints...] [4B rans_state_be] [rans_bytes...]
 * Returns number of bytes written to `out_buf`, or -1 if `out_capacity` is too small.
 */
int32_t rv1_rans_encode_gaussian(
    const int32_t* symbols,
    const uint8_t* scale_indices,
    int32_t count,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    g_tables.ensure_init();
    std::vector<uint8_t> esc_buf;
    std::vector<uint8_t> rans_rev;
    rans_rev.reserve(static_cast<size_t>(count) + 64);

    // Collect escapes in forward order so decoder pops them in forward order
    for (int32_t i = 0; i < count; ++i) {
        uint8_t s_idx = scale_indices[i];
        if (s_idx >= NUM_SCALES) s_idx = NUM_SCALES - 1;
        int32_t rad = g_tables.active_rad[s_idx];
        int32_t v = symbols[i];
        if (v < -rad || v > rad) {
            write_zigzag_varint(esc_buf, v);
        }
    }

    // rANS encodes symbols in REVERSE order (LIFO)
    uint32_t state = RANS_L;
    for (int32_t i = count - 1; i >= 0; --i) {
        uint8_t s_idx = scale_indices[i];
        if (s_idx >= NUM_SCALES) s_idx = NUM_SCALES - 1;
        int32_t rad = g_tables.active_rad[s_idx];
        int32_t v = symbols[i];
        uint16_t sym = (v >= -rad && v <= rad)
                           ? static_cast<uint16_t>(v + MAX_SYM_ABS)
                           : ESC_SYM;

        uint32_t f = g_tables.freq[s_idx][sym];
        uint32_t c = g_tables.cum[s_idx][sym];
        uint32_t max_state = ((RANS_L >> RANS_SCALE_BITS) << 8) * f;
        while (state >= max_state) {
            rans_rev.push_back(static_cast<uint8_t>(state & 0xFFu));
            state >>= 8;
        }
        state = ((state / f) << RANS_SCALE_BITS) + (state % f) + c;
    }

    int32_t total_len = 4 + static_cast<int32_t>(esc_buf.size()) + 4 + static_cast<int32_t>(rans_rev.size());
    if (total_len > out_capacity) return -1;

    uint8_t* p = out_buf;
    uint32_t esc_len = static_cast<uint32_t>(esc_buf.size());
    p[0] = static_cast<uint8_t>(esc_len & 0xFFu);
    p[1] = static_cast<uint8_t>((esc_len >> 8) & 0xFFu);
    p[2] = static_cast<uint8_t>((esc_len >> 16) & 0xFFu);
    p[3] = static_cast<uint8_t>((esc_len >> 24) & 0xFFu);
    p += 4;

    if (!esc_buf.empty()) {
        std::memcpy(p, esc_buf.data(), esc_buf.size());
        p += esc_buf.size();
    }

    // Write final 32-bit state big-endian
    p[0] = static_cast<uint8_t>((state >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((state >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((state >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(state & 0xFFu);
    p += 4;

    // Reverse rans_rev into forward decoding order
    for (int32_t i = static_cast<int32_t>(rans_rev.size()) - 1; i >= 0; --i) {
        *p++ = rans_rev[static_cast<size_t>(i)];
    }

    return total_len;
}

/*
 * O(1)-LUT 32-bit rANS decoder matching rv1_rans_encode_gaussian bit-for-bit.
 * Returns 0 on success, -1 on malformed input.
 */
int32_t rv1_rans_decode_gaussian(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* scale_indices,
    int32_t count,
    int32_t* out_symbols
) {
    g_tables.ensure_init();
    if (in_len < 8) return -1;

    uint32_t esc_len = static_cast<uint32_t>(in_buf[0]) |
                       (static_cast<uint32_t>(in_buf[1]) << 8) |
                       (static_cast<uint32_t>(in_buf[2]) << 16) |
                       (static_cast<uint32_t>(in_buf[3]) << 24);
    if (static_cast<int32_t>(8 + esc_len) > in_len) return -1;

    const uint8_t* esc_ptr = in_buf + 4;
    const uint8_t* esc_end = esc_ptr + esc_len;
    const uint8_t* ptr = esc_end;
    const uint8_t* buf_end = in_buf + in_len;

    uint32_t state = (static_cast<uint32_t>(ptr[0]) << 24) |
                     (static_cast<uint32_t>(ptr[1]) << 16) |
                     (static_cast<uint32_t>(ptr[2]) << 8) |
                     static_cast<uint32_t>(ptr[3]);
    ptr += 4;

    for (int32_t i = 0; i < count; ++i) {
        uint8_t s_idx = scale_indices[i];
        if (s_idx >= NUM_SCALES) s_idx = NUM_SCALES - 1;

        uint32_t cf = state & (RANS_M - 1u);
        uint8_t sym = g_tables.lut[s_idx][cf];
        uint32_t f = g_tables.freq[s_idx][sym];
        uint32_t c = g_tables.cum[s_idx][sym];
        state = f * (state >> RANS_SCALE_BITS) + (cf - c);

        while (state < RANS_L && ptr < buf_end) {
            state = (state << 8) | static_cast<uint32_t>(*ptr++);
        }

        if (sym == ESC_SYM) {
            out_symbols[i] = read_zigzag_varint(esc_ptr, esc_end);
        } else {
            out_symbols[i] = static_cast<int32_t>(sym) - MAX_SYM_ABS;
        }
    }
    return 0;
}

/*
 * Fast sparse zero-run + Gaussian rANS codec for Level-1 wavelet detail subbands.
 * Encodes runs of zeros compactly (symbol 0 = single 0, negative-indexed or run-length stream)
 * plus non-zero symbols via adaptive empirical-histogram rANS!
 */
int32_t rv1_rans_encode_sparse(
    const int32_t* symbols,
    int32_t count,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    // Tokenize into compact stream:
    //   tokens in [0..63]: zero run of length (tok + 1) (up to 64 zeros per token!)
    //   token 64: long zero run (varint length in esc_buf)
    //   tokens [65..254]: non-zero value mapped via zigzag (1..190 => +-1..+-95)
    //   token 255: escape non-zero value (varint in esc_buf)
    std::vector<uint8_t> tokens;
    std::vector<uint8_t> esc_buf;
    tokens.reserve(static_cast<size_t>(count / 4) + 64);

    int32_t i = 0;
    while (i < count) {
        if (symbols[i] == 0) {
            int32_t run = 0;
            while (i < count && symbols[i] == 0) {
                run++;
                i++;
            }
            while (run > 0) {
                if (run <= 64) {
                    tokens.push_back(static_cast<uint8_t>(run - 1));
                    run = 0;
                } else {
                    tokens.push_back(64);
                    write_zigzag_varint(esc_buf, run);
                    run = 0;
                }
            }
        } else {
            int32_t v = symbols[i++];
            uint32_t zz = (static_cast<uint32_t>(v) << 1) ^ static_cast<uint32_t>(v >> 31);
            // v != 0 => zz >= 1
            if (zz <= 190u) {
                tokens.push_back(static_cast<uint8_t>(64u + zz));
            } else {
                tokens.push_back(255u);
                write_zigzag_varint(esc_buf, v);
            }
        }
    }

    // Build empirical 12-bit rANS frequency table over the 256 tokens
    uint64_t hist[256] = {0};
    for (uint8_t t : tokens) hist[t]++;

    uint16_t freq[256];
    uint16_t cum[257];
    uint32_t used_syms = 0;
    for (int s = 0; s < 256; ++s) {
        if (hist[s] > 0) used_syms++;
    }
    if (used_syms == 0) used_syms = 1;

    uint32_t total = 0;
    int max_s = 0;
    double n_tok = std::max<double>(static_cast<double>(tokens.size()), 1.0);
    for (int s = 0; s < 256; ++s) {
        if (hist[s] == 0) {
            freq[s] = 0;
        } else {
            uint32_t f = static_cast<uint32_t>(
                std::llround((static_cast<double>(hist[s]) / n_tok) * (RANS_M - used_syms))
            ) + 1u;
            freq[s] = static_cast<uint16_t>(f);
            total += f;
            if (freq[s] > freq[max_s]) max_s = s;
        }
    }
    if (total == 0) {
        freq[0] = RANS_M;
        total = RANS_M;
    }
    while (total > RANS_M) {
        if (freq[max_s] > 1) { freq[max_s]--; total--; }
        else {
            for (int s = 0; s < 256 && total > RANS_M; ++s) {
                if (freq[s] > 1) { freq[s]--; total--; }
            }
        }
    }
    while (total < RANS_M) {
        freq[max_s]++;
        total++;
    }
    uint16_t c = 0;
    for (int s = 0; s < 256; ++s) {
        cum[s] = c;
        c += freq[s];
    }
    cum[256] = c;

    // Encode tokens in reverse
    std::vector<uint8_t> rans_rev;
    rans_rev.reserve(tokens.size() + 32);
    uint32_t state = RANS_L;
    for (int32_t k = static_cast<int32_t>(tokens.size()) - 1; k >= 0; --k) {
        uint8_t sym = tokens[static_cast<size_t>(k)];
        uint32_t f = freq[sym];
        uint32_t cf = cum[sym];
        uint32_t max_state = ((RANS_L >> RANS_SCALE_BITS) << 8) * f;
        while (state >= max_state) {
            rans_rev.push_back(static_cast<uint8_t>(state & 0xFFu));
            state >>= 8;
        }
        state = ((state / f) << RANS_SCALE_BITS) + (state % f) + cf;
    }

    // Serialize compactly:
    // [4B num_tokens] [2B num_nonzero_bins] [num_nonzero_bins * (1B sym + 2B freq)]
    // [4B esc_len] [esc_buf] [4B state_be] [rans_bytes]
    uint16_t nz_bins = 0;
    for (int s = 0; s < 256; ++s) if (freq[s] > 0) nz_bins++;

    int32_t total_len = 4 + 2 + nz_bins * 3 + 4 + static_cast<int32_t>(esc_buf.size()) + 4 +
                        static_cast<int32_t>(rans_rev.size());
    if (total_len > out_capacity) return -1;

    uint8_t* p = out_buf;
    uint32_t nt = static_cast<uint32_t>(tokens.size());
    std::memcpy(p, &nt, 4); p += 4;
    std::memcpy(p, &nz_bins, 2); p += 2;
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            *p++ = static_cast<uint8_t>(s);
            std::memcpy(p, &freq[s], 2); p += 2;
        }
    }
    uint32_t esc_len = static_cast<uint32_t>(esc_buf.size());
    std::memcpy(p, &esc_len, 4); p += 4;
    if (!esc_buf.empty()) {
        std::memcpy(p, esc_buf.data(), esc_buf.size());
        p += esc_buf.size();
    }
    p[0] = static_cast<uint8_t>((state >> 24) & 0xFFu);
    p[1] = static_cast<uint8_t>((state >> 16) & 0xFFu);
    p[2] = static_cast<uint8_t>((state >> 8) & 0xFFu);
    p[3] = static_cast<uint8_t>(state & 0xFFu);
    p += 4;
    for (int32_t k = static_cast<int32_t>(rans_rev.size()) - 1; k >= 0; --k) {
        *p++ = rans_rev[static_cast<size_t>(k)];
    }
    return total_len;
}

int32_t rv1_rans_decode_sparse(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t expected_count,
    int32_t* out_symbols
) {
    if (in_len < 14) return -1;
    const uint8_t* p = in_buf;
    const uint8_t* end = in_buf + in_len;

    uint32_t num_tokens = 0;
    uint16_t nz_bins = 0;
    std::memcpy(&num_tokens, p, 4); p += 4;
    std::memcpy(&nz_bins, p, 2); p += 2;
    if (p + nz_bins * 3 + 8 > end) return -1;

    uint16_t freq[256] = {0};
    uint16_t cum[257] = {0};
    uint8_t lut[RANS_M];
    for (uint16_t b = 0; b < nz_bins; ++b) {
        uint8_t s = *p++;
        uint16_t f = 0;
        std::memcpy(&f, p, 2); p += 2;
        freq[s] = f;
    }
    uint16_t c = 0;
    for (int s = 0; s < 256; ++s) {
        cum[s] = c;
        for (uint16_t k = 0; k < freq[s]; ++k) {
            if (c + k < RANS_M) lut[c + k] = static_cast<uint8_t>(s);
        }
        c += freq[s];
    }
    if (c != RANS_M) return -1;

    uint32_t esc_len = 0;
    std::memcpy(&esc_len, p, 4); p += 4;
    if (p + esc_len + 4 > end) return -1;
    const uint8_t* esc_ptr = p;
    const uint8_t* esc_end = p + esc_len;
    p += esc_len;

    uint32_t state = (static_cast<uint32_t>(p[0]) << 24) |
                     (static_cast<uint32_t>(p[1]) << 16) |
                     (static_cast<uint32_t>(p[2]) << 8) |
                     static_cast<uint32_t>(p[3]);
    p += 4;

    int32_t out_idx = 0;
    for (uint32_t t = 0; t < num_tokens; ++t) {
        uint32_t cf = state & (RANS_M - 1u);
        uint8_t sym = lut[cf];
        uint32_t f = freq[sym];
        uint32_t cs = cum[sym];
        state = f * (state >> RANS_SCALE_BITS) + (cf - cs);
        while (state < RANS_L && p < end) {
            state = (state << 8) | static_cast<uint32_t>(*p++);
        }

        if (sym < 64) {
            int32_t run = static_cast<int32_t>(sym) + 1;
            if (out_idx + run > expected_count) return -1;
            std::memset(out_symbols + out_idx, 0, static_cast<size_t>(run) * sizeof(int32_t));
            out_idx += run;
        } else if (sym == 64) {
            int32_t run = read_zigzag_varint(esc_ptr, esc_end);
            if (run < 0 || out_idx + run > expected_count) return -1;
            std::memset(out_symbols + out_idx, 0, static_cast<size_t>(run) * sizeof(int32_t));
            out_idx += run;
        } else if (sym < 255) {
            if (out_idx >= expected_count) return -1;
            uint32_t zz = static_cast<uint32_t>(sym) - 64u;
            out_symbols[out_idx++] = static_cast<int32_t>((zz >> 1) ^ (~(zz & 1u) + 1u));
        } else {
            if (out_idx >= expected_count) return -1;
            out_symbols[out_idx++] = read_zigzag_varint(esc_ptr, esc_end);
        }
    }
    return (out_idx == expected_count) ? 0 : -1;
}

// =====================================================================
// NIST FIPS-203 ML-KEM-768 & FIPS-204 ML-DSA-65 (OpenSSL 3.5+ / liboqs)
// =====================================================================
#ifdef RV1_USE_LIBOQS

int32_t rv1_mlkem768_keygen(uint8_t* pk_out, uint8_t* sk_out) {
    OQS_KEM* kem = OQS_KEM_new(OQS_KEM_alg_ml_kem_768);
    if (!kem) return -1;
    OQS_STATUS rc = OQS_KEM_keypair(kem, pk_out, sk_out);
    OQS_KEM_free(kem);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int32_t rv1_mlkem768_encaps(const uint8_t* pk, uint8_t* ct_out, uint8_t* ss_out) {
    OQS_KEM* kem = OQS_KEM_new(OQS_KEM_alg_ml_kem_768);
    if (!kem) return -1;
    OQS_STATUS rc = OQS_KEM_encaps(kem, ct_out, ss_out, pk);
    OQS_KEM_free(kem);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int32_t rv1_mlkem768_decaps(const uint8_t* sk, const uint8_t* ct, uint8_t* ss_out) {
    OQS_KEM* kem = OQS_KEM_new(OQS_KEM_alg_ml_kem_768);
    if (!kem) return -1;
    OQS_STATUS rc = OQS_KEM_decaps(kem, ss_out, ct, sk);
    OQS_KEM_free(kem);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int32_t rv1_mldsa65_keygen(uint8_t* pk_out, uint8_t* sk_out) {
    OQS_SIG* sig = OQS_SIG_new(OQS_SIG_alg_ml_dsa_65);
    if (!sig) return -1;
    OQS_STATUS rc = OQS_SIG_keypair(sig, pk_out, sk_out);
    OQS_SIG_free(sig);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int32_t rv1_mldsa65_sign(
    const uint8_t* sk, const uint8_t* msg, int32_t msg_len, uint8_t* sig_out, int32_t* sig_len_out
) {
    OQS_SIG* sig = OQS_SIG_new(OQS_SIG_alg_ml_dsa_65);
    if (!sig) return -1;
    size_t slen = 0;
    OQS_STATUS rc = OQS_SIG_sign(sig, sig_out, &slen, msg, static_cast<size_t>(msg_len), sk);
    OQS_SIG_free(sig);
    *sig_len_out = static_cast<int32_t>(slen);
    return rc == OQS_SUCCESS ? 0 : -1;
}

int32_t rv1_mldsa65_verify(
    const uint8_t* pk, const uint8_t* msg, int32_t msg_len, const uint8_t* sig_bytes, int32_t sig_len
) {
    OQS_SIG* sig = OQS_SIG_new(OQS_SIG_alg_ml_dsa_65);
    if (!sig) return 0;
    OQS_STATUS rc = OQS_SIG_verify(
        sig, msg, static_cast<size_t>(msg_len), sig_bytes, static_cast<size_t>(sig_len), pk
    );
    OQS_SIG_free(sig);
    return rc == OQS_SUCCESS ? 1 : 0;
}

#else // Native OpenSSL 3.5+ EVP implementation (FIPS-203 & FIPS-204)

int32_t rv1_mlkem768_keygen(uint8_t* pk_out, uint8_t* sk_out) {
    EVP_PKEY* pkey = EVP_PKEY_Q_keygen(nullptr, nullptr, "ML-KEM-768");
    if (!pkey) return -1;
    size_t pk_len = 1184, sk_len = 2400;
    int ok = EVP_PKEY_get_raw_public_key(pkey, pk_out, &pk_len) == 1 &&
             EVP_PKEY_get_raw_private_key(pkey, sk_out, &sk_len) == 1;
    EVP_PKEY_free(pkey);
    return (ok && pk_len == 1184 && sk_len == 2400) ? 0 : -1;
}

int32_t rv1_mlkem768_encaps(const uint8_t* pk, uint8_t* ct_out, uint8_t* ss_out) {
    EVP_PKEY* pkey = EVP_PKEY_new_raw_public_key_ex(nullptr, "ML-KEM-768", nullptr, pk, 1184);
    if (!pkey) return -1;
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new_from_pkey(nullptr, pkey, nullptr);
    if (!ctx) { EVP_PKEY_free(pkey); return -1; }
    size_t ct_len = 1088, ss_len = 32;
    int ok = EVP_PKEY_encapsulate_init(ctx, nullptr) == 1 &&
             EVP_PKEY_encapsulate(ctx, ct_out, &ct_len, ss_out, &ss_len) == 1;
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(pkey);
    return (ok && ct_len == 1088 && ss_len == 32) ? 0 : -1;
}

int32_t rv1_mlkem768_decaps(const uint8_t* sk, const uint8_t* ct, uint8_t* ss_out) {
    EVP_PKEY* pkey = EVP_PKEY_new_raw_private_key_ex(nullptr, "ML-KEM-768", nullptr, sk, 2400);
    if (!pkey) return -1;
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new_from_pkey(nullptr, pkey, nullptr);
    if (!ctx) { EVP_PKEY_free(pkey); return -1; }
    size_t ss_len = 32;
    int ok = EVP_PKEY_decapsulate_init(ctx, nullptr) == 1 &&
             EVP_PKEY_decapsulate(ctx, ss_out, &ss_len, ct, 1088) == 1;
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(pkey);
    return (ok && ss_len == 32) ? 0 : -1;
}

int32_t rv1_mldsa65_keygen(uint8_t* pk_out, uint8_t* sk_out) {
    EVP_PKEY* pkey = EVP_PKEY_Q_keygen(nullptr, nullptr, "ML-DSA-65");
    if (!pkey) return -1;
    size_t pk_len = 1952, sk_len = 4032;
    int ok = EVP_PKEY_get_raw_public_key(pkey, pk_out, &pk_len) == 1 &&
             EVP_PKEY_get_raw_private_key(pkey, sk_out, &sk_len) == 1;
    EVP_PKEY_free(pkey);
    return (ok && pk_len == 1952 && sk_len == 4032) ? 0 : -1;
}

int32_t rv1_mldsa65_sign(
    const uint8_t* sk, const uint8_t* msg, int32_t msg_len, uint8_t* sig_out, int32_t* sig_len_out
) {
    EVP_PKEY* pkey = EVP_PKEY_new_raw_private_key_ex(nullptr, "ML-DSA-65", nullptr, sk, 4032);
    if (!pkey) return -1;
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new_from_pkey(nullptr, pkey, nullptr);
    EVP_SIGNATURE* alg = EVP_SIGNATURE_fetch(nullptr, "ML-DSA-65", nullptr);
    if (!ctx || !alg) {
        if (ctx) EVP_PKEY_CTX_free(ctx);
        if (alg) EVP_SIGNATURE_free(alg);
        EVP_PKEY_free(pkey);
        return -1;
    }
    size_t slen = 3309;
    int ok = EVP_PKEY_sign_message_init(ctx, alg, nullptr) == 1 &&
             EVP_PKEY_sign(ctx, sig_out, &slen, msg, static_cast<size_t>(msg_len)) == 1;
    EVP_SIGNATURE_free(alg);
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(pkey);
    *sig_len_out = static_cast<int32_t>(slen);
    return (ok && slen == 3309) ? 0 : -1;
}

int32_t rv1_mldsa65_verify(
    const uint8_t* pk, const uint8_t* msg, int32_t msg_len, const uint8_t* sig_bytes, int32_t sig_len
) {
    EVP_PKEY* pkey = EVP_PKEY_new_raw_public_key_ex(nullptr, "ML-DSA-65", nullptr, pk, 1952);
    if (!pkey) return 0;
    EVP_PKEY_CTX* ctx = EVP_PKEY_CTX_new_from_pkey(nullptr, pkey, nullptr);
    EVP_SIGNATURE* alg = EVP_SIGNATURE_fetch(nullptr, "ML-DSA-65", nullptr);
    if (!ctx || !alg) {
        if (ctx) EVP_PKEY_CTX_free(ctx);
        if (alg) EVP_SIGNATURE_free(alg);
        EVP_PKEY_free(pkey);
        return 0;
    }
    int ok = EVP_PKEY_verify_message_init(ctx, alg, nullptr) == 1 &&
             EVP_PKEY_verify(ctx, sig_bytes, static_cast<size_t>(sig_len), msg, static_cast<size_t>(msg_len)) == 1;
    EVP_SIGNATURE_free(alg);
    EVP_PKEY_CTX_free(ctx);
    EVP_PKEY_free(pkey);
    return ok ? 1 : 0;
}

#endif

} // extern "C"
