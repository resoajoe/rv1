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
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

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
            // Note: v != 0 always since rad >= 1
            uint32_t mag = static_cast<uint32_t>(v < 0 ? -v : v);
            uint32_t u = ((mag - 1u) << 1) | (v < 0 ? 1u : 0u);
            while (u >= 0x80u) {
                esc_buf.push_back(static_cast<uint8_t>((u & 0x7Fu) | 0x80u));
                u >>= 7;
            }
            esc_buf.push_back(static_cast<uint8_t>(u));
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
            uint32_t u = 0;
            int shift = 0;
            while (esc_ptr < esc_end) {
                uint8_t b = *esc_ptr++;
                u |= static_cast<uint32_t>(b & 0x7Fu) << shift;
                if ((b & 0x80u) == 0) break;
                shift += 7;
            }
            int32_t mag = static_cast<int32_t>((u >> 1) + 1u);
            out_symbols[i] = (u & 1u) ? -mag : mag;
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
// PERSISTENT WORKER POOLS + MULTI-THREADED 14-BIT rANS + C++ CRYPTO/STC
// =====================================================================
namespace {

class PersistentPool {
public:
    explicit PersistentPool(int total_concurrency) : stop_(false), gen_(0) {
        n_workers_ = std::max(1, total_concurrency - 1); // Caller thread executes shard 0 directly!
        workers_.reserve(static_cast<size_t>(n_workers_));
        for (int i = 0; i < n_workers_; ++i) {
            workers_.emplace_back([this, i]() { this->worker_loop(i + 1); });
        }
    }

    ~PersistentPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
            gen_++;
        }
        cv_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
    }

    void run(int num_tasks, const std::function<void(int)>& fn) {
        if (num_tasks <= 1) {
            if (num_tasks == 1) fn(0);
            return;
        }
        std::lock_guard<std::mutex> call_lock(call_mtx_);
        int max_par = n_workers_ + 1;
        if (num_tasks <= max_par) {
            dispatch_exact(num_tasks, fn);
        } else {
            auto chunked = [&](int tid) {
                for (int t = tid; t < num_tasks; t += max_par) fn(t);
            };
            dispatch_exact(max_par, chunked);
        }
    }

private:
    void dispatch_exact(int num_tasks, const std::function<void(int)>& fn) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            fn_ = &fn;
            num_tasks_ = num_tasks;
            remaining_.store(num_tasks - 1, std::memory_order_release);
            gen_++;
        }
        cv_.notify_all();
        fn(0);
        if (remaining_.load(std::memory_order_acquire) > 0) {
            std::unique_lock<std::mutex> dlk(done_mtx_);
            done_cv_.wait(dlk, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
        }
    }

    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            const std::function<void(int)>* fn_ptr = nullptr;
            int nt = 0;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                cv_.wait(lk, [this, seen_gen]() { return stop_ || gen_ != seen_gen; });
                if (stop_) return;
                seen_gen = gen_;
                fn_ptr = fn_;
                nt = num_tasks_;
            }
            if (tid < nt && fn_ptr) {
                (*fn_ptr)(tid);
                if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                    std::lock_guard<std::mutex> dlk(done_mtx_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    int n_workers_;
    std::vector<std::thread> workers_;
    std::mutex call_mtx_;
    std::mutex mtx_;
    std::condition_variable cv_;
    std::mutex done_mtx_;
    std::condition_variable done_cv_;
    bool stop_;
    int num_tasks_ = 0;
    uint64_t gen_;
    std::atomic<int> remaining_{0};
    const std::function<void(int)>* fn_ = nullptr;
};

// Two non-overlapping persistent pools (8 main + 4 bg = 12 <= 14 M3 Max cores -> zero oversubscription!)
static PersistentPool& main_pool() {
    static PersistentPool pool(8);
    return pool;
}

static PersistentPool& bg_pool() {
    static PersistentPool pool(4);
    return pool;
}

inline uint64_t rotl64_kc(uint64_t x, uint32_t n) {
    return (x << n) | (x >> (64u - n));
}

inline uint64_t read_u64_le_kc(const uint8_t* p) {
    uint64_t v = 0;
    std::memcpy(&v, p, 8);
    return v;
}

inline void write_u64_le_kc(uint8_t* p, uint64_t v) {
    std::memcpy(p, &v, 8);
}

static void keccak_f1600_native(uint64_t st[25]) {
    static constexpr uint64_t RC[24] = {
        0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
        0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
        0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
        0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
        0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
        0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL
    };
    static constexpr uint8_t ROTC[24] = {
        1, 3, 6, 10, 15, 21, 28, 36, 45, 55, 2, 14,
        27, 41, 56, 8, 25, 43, 62, 18, 39, 61, 20, 44
    };
    static constexpr uint8_t PILN[24] = {
        10, 7, 11, 17, 18, 3, 5, 16, 8, 21, 24, 4,
        15, 23, 19, 13, 12, 2, 20, 14, 22, 9, 6, 1
    };
    uint64_t bc[5];
    for (int round = 0; round < 24; ++round) {
        bc[0] = st[0] ^ st[5] ^ st[10] ^ st[15] ^ st[20];
        bc[1] = st[1] ^ st[6] ^ st[11] ^ st[16] ^ st[21];
        bc[2] = st[2] ^ st[7] ^ st[12] ^ st[17] ^ st[22];
        bc[3] = st[3] ^ st[8] ^ st[13] ^ st[18] ^ st[23];
        bc[4] = st[4] ^ st[9] ^ st[14] ^ st[19] ^ st[24];
        for (int i = 0; i < 5; ++i) {
            uint64_t t = bc[(i + 4) % 5] ^ rotl64_kc(bc[(i + 1) % 5], 1);
            st[i] ^= t; st[i + 5] ^= t; st[i + 10] ^= t; st[i + 15] ^= t; st[i + 20] ^= t;
        }
        uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            int j = PILN[i];
            uint64_t tmp = st[j];
            st[j] = rotl64_kc(t, ROTC[i]);
            t = tmp;
        }
        for (int j = 0; j < 25; j += 5) {
            uint64_t b0 = st[j], b1 = st[j + 1], b2 = st[j + 2], b3 = st[j + 3], b4 = st[j + 4];
            st[j]     = b0 ^ ((~b1) & b2);
            st[j + 1] = b1 ^ ((~b2) & b3);
            st[j + 2] = b2 ^ ((~b3) & b4);
            st[j + 3] = b3 ^ ((~b4) & b0);
            st[j + 4] = b4 ^ ((~b0) & b1);
        }
        st[0] ^= RC[round];
    }
}

struct Shake256Sponge {
    uint64_t st[25];
    uint8_t  buf[136];
    size_t   pos;
    int      word_pos;

    void init_and_absorb_short(const uint8_t* in, size_t in_len) {
        std::memset(st, 0, sizeof(st));
        size_t off = 0;
        while (in_len - off >= 136) {
            for (int i = 0; i < 17; ++i) st[i] ^= read_u64_le_kc(in + off + i * 8);
            keccak_f1600_native(st);
            off += 136;
        }
        std::memset(buf, 0, sizeof(buf));
        if (in_len > off) std::memcpy(buf, in + off, in_len - off);
        buf[in_len - off] ^= 0x1Fu;
        buf[135] ^= 0x80u;
        for (int i = 0; i < 17; ++i) st[i] ^= read_u64_le_kc(buf + i * 8);
        keccak_f1600_native(st);
        for (int i = 0; i < 17; ++i) write_u64_le_kc(buf + i * 8, st[i]);
        pos = 0;
        word_pos = 0;
    }

    inline uint64_t next_u64() {
        if (word_pos == 17) {
            keccak_f1600_native(st);
            word_pos = 0;
        }
        return st[word_pos++];
    }

    void squeeze(uint8_t* out, size_t out_len) {
        size_t written = 0;
        while (written < out_len) {
            if (pos == 136) {
                keccak_f1600_native(st);
                for (int i = 0; i < 17; ++i) write_u64_le_kc(buf + i * 8, st[i]);
                pos = 0;
            }
            size_t avail = 136 - pos;
            size_t take = (out_len - written < avail) ? (out_len - written) : avail;
            std::memcpy(out + written, buf + pos, take);
            pos += take;
            written += take;
        }
    }
};

inline void shake256_xof(const uint8_t* in, size_t in_len, uint8_t* out, size_t out_len) {
    Shake256Sponge sp;
    sp.init_and_absorb_short(in, in_len);
    sp.squeeze(out, out_len);
}

inline uint8_t sigma_to_idx_fast(float sigma) {
    if (sigma <= 0.11f) return 0;
    if (sigma >= 40.0f) return 63;
    // log(0.11) = -2.207274913f, 63 / (log(40) - log(0.11)) = 10.6848905f
    int idx = static_cast<int>(std::lround((std::log(sigma) + 2.207274913f) * 10.6848905f));
    if (idx < 0) return 0;
    if (idx > 63) return 63;
    return static_cast<uint8_t>(idx);
}

// Symmetric magnitude-first varint: +v and -v have IDENTICAL byte lengths for every v != 0!
inline void write_sym_nonzero_varint(std::vector<uint8_t>& buf, int32_t v) {
    uint32_t mag = static_cast<uint32_t>(v < 0 ? -v : v);
    uint32_t u = ((mag - 1u) << 1) | (v < 0 ? 1u : 0u);
    while (u >= 0x80u) {
        buf.push_back(static_cast<uint8_t>((u & 0x7Fu) | 0x80u));
        u >>= 7;
    }
    buf.push_back(static_cast<uint8_t>(u));
}

inline int32_t read_sym_nonzero_varint(const uint8_t*& p, const uint8_t* end) {
    uint32_t u = 0;
    int shift = 0;
    while (p < end) {
        uint8_t b = *p++;
        u |= static_cast<uint32_t>(b & 0x7Fu) << shift;
        if ((b & 0x80u) == 0) break;
        shift += 7;
    }
    int32_t mag = static_cast<int32_t>((u >> 1) + 1u);
    return (u & 1u) ? -mag : mag;
}
// Pure FIPS-202 SHAKE-256 XOF + Branchless ARM NEON sign masking (zero non-cryptographic PRNG!)
inline void apply_stripe_sign_mask(int32_t* __restrict__ data, int32_t len, const uint8_t* __restrict__ key32, uint64_t nonce) {
    if (!key32 || len <= 0) return;
    uint8_t msg[54];
    std::memcpy(msg, key32, 32);
    std::memcpy(msg + 32, "|RV1_SIGN_V16|", 14);
    for (int b = 0; b < 8; ++b) msg[46 + b] = static_cast<uint8_t>((nonce >> (8 * b)) & 0xFFu);

    Shake256Sponge sp;
    sp.init_and_absorb_short(msg, sizeof(msg));

    int32_t i = 0;
#ifdef __ARM_NEON
    const int32x4_t bm0 = {1, 2, 4, 8};
    const int32x4_t bm1 = {16, 32, 64, 128};
    const int32x4_t bm2 = {256, 512, 1024, 2048};
    const int32x4_t bm3 = {4096, 8192, 16384, 32768};
    for (; i + 64 <= len; i += 64) {
        uint64_t bits = sp.next_u64();
        for (int k = 0; k < 4; ++k) {
            int32_t* p = data + i + k * 16;
            int32x4_t v0 = vld1q_s32(p);
            int32x4_t v1 = vld1q_s32(p + 4);
            int32x4_t v2 = vld1q_s32(p + 8);
            int32x4_t v3 = vld1q_s32(p + 12);
            uint32x4_t any = vreinterpretq_u32_s32(vorrq_s32(vorrq_s32(v0, v1), vorrq_s32(v2, v3)));
            if (vmaxvq_u32(any) == 0u) continue;
            int32x4_t vm = vdupq_n_s32(static_cast<int32_t>((bits >> (k * 16)) & 0xFFFFULL));
            int32x4_t s_0 = vreinterpretq_s32_u32(vtstq_s32(vm, bm0));
            int32x4_t s_1 = vreinterpretq_s32_u32(vtstq_s32(vm, bm1));
            int32x4_t s_2 = vreinterpretq_s32_u32(vtstq_s32(vm, bm2));
            int32x4_t s_3 = vreinterpretq_s32_u32(vtstq_s32(vm, bm3));
            vst1q_s32(p,      vsubq_s32(veorq_s32(v0, s_0), s_0));
            vst1q_s32(p + 4,  vsubq_s32(veorq_s32(v1, s_1), s_1));
            vst1q_s32(p + 8,  vsubq_s32(veorq_s32(v2, s_2), s_2));
            vst1q_s32(p + 12, vsubq_s32(veorq_s32(v3, s_3), s_3));
        }
    }
#else
    for (; i + 64 <= len; i += 64) {
        uint64_t bits = sp.next_u64();
        for (int b = 0; b < 64; ++b) {
            int32_t m = -static_cast<int32_t>((bits >> b) & 1ULL);
            int32_t v = data[i + b];
            data[i + b] = (v ^ m) - m;
        }
    }
#endif
    if (i < len) {
        uint64_t bits = sp.next_u64();
        for (int b = 0; i + b < len; ++b) {
            int32_t m = -static_cast<int32_t>((bits >> b) & 1ULL);
            int32_t v = data[i + b];
            data[i + b] = (v ^ m) - m;
        }
    }
}

} // namespace

/*
 * Multi-threaded 14-bit Gaussian rANS encoder taking raw float32 sigmas directly
 * (no Python log/clip overhead). Splits `count` across `num_stripes` (<= 16) parallel streams.
 * Wire format: [1B num_stripes] [num_stripes * 4B chunk_len] [chunk_0] ... [chunk_{k-1}]
 */
int32_t rv1_rans_encode_gaussian_mt(
    const int32_t* symbols,
    const float* sigmas,
    int32_t count,
    int32_t num_stripes,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    g_tables.ensure_init();
    if (num_stripes < 1) num_stripes = 1;
    if (num_stripes > 16) num_stripes = 16;
    if (count < 4096) num_stripes = 1;

    std::vector<std::vector<uint8_t>> chunks(static_cast<size_t>(num_stripes));
    std::vector<std::thread> threads;
    int32_t base_sz = count / num_stripes;

    auto worker = [&](int s) {
        int32_t start = s * base_sz;
        int32_t end = (s == num_stripes - 1) ? count : (start + base_sz);
        int32_t len = end - start;
        std::vector<uint8_t> sidx(static_cast<size_t>(len));
        for (int32_t i = 0; i < len; ++i) {
            sidx[static_cast<size_t>(i)] = sigma_to_idx_fast(sigmas[start + i]);
        }
        int32_t cap = std::max(4 * len + 1024, 4096);
        chunks[static_cast<size_t>(s)].resize(static_cast<size_t>(cap));
        int32_t w = rv1_rans_encode_gaussian(
            symbols + start, sidx.data(), len, chunks[static_cast<size_t>(s)].data(), cap
        );
        chunks[static_cast<size_t>(s)].resize(w > 0 ? static_cast<size_t>(w) : 0);
    };

    main_pool().run(num_stripes, worker);

    int32_t total = 1 + 4 * num_stripes;
    for (int s = 0; s < num_stripes; ++s) {
        if (chunks[static_cast<size_t>(s)].empty()) return -1;
        total += static_cast<int32_t>(chunks[static_cast<size_t>(s)].size());
    }
    if (total > out_capacity) return -1;

    uint8_t* p = out_buf;
    *p++ = static_cast<uint8_t>(num_stripes);
    for (int s = 0; s < num_stripes; ++s) {
        uint32_t clen = static_cast<uint32_t>(chunks[static_cast<size_t>(s)].size());
        std::memcpy(p, &clen, 4);
        p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(p, chunks[static_cast<size_t>(s)].data(), chunks[static_cast<size_t>(s)].size());
        p += chunks[static_cast<size_t>(s)].size();
    }
    return total;
}

int32_t rv1_rans_decode_gaussian_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const float* sigmas,
    int32_t count,
    int32_t* out_symbols
) {
    g_tables.ensure_init();
    if (in_len < 5) return -1;
    int32_t num_stripes = static_cast<int32_t>(in_buf[0]);
    if (num_stripes < 1 || num_stripes > 16 || in_len < 1 + 4 * num_stripes) return -1;

    std::vector<uint32_t> clens(static_cast<size_t>(num_stripes));
    std::vector<const uint8_t*> ptrs(static_cast<size_t>(num_stripes));
    const uint8_t* p = in_buf + 1;
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(&clens[static_cast<size_t>(s)], p, 4);
        p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        ptrs[static_cast<size_t>(s)] = p;
        p += clens[static_cast<size_t>(s)];
    }
    if (p > in_buf + in_len) return -1;

    int32_t base_sz = count / num_stripes;
    std::vector<int32_t> rcs(static_cast<size_t>(num_stripes), 0);

    auto worker = [&](int s) {
        int32_t start = s * base_sz;
        int32_t end = (s == num_stripes - 1) ? count : (start + base_sz);
        int32_t len = end - start;
        std::vector<uint8_t> sidx(static_cast<size_t>(len));
        for (int32_t i = 0; i < len; ++i) {
            sidx[static_cast<size_t>(i)] = sigma_to_idx_fast(sigmas[start + i]);
        }
        rcs[static_cast<size_t>(s)] = rv1_rans_decode_gaussian(
            ptrs[static_cast<size_t>(s)],
            static_cast<int32_t>(clens[static_cast<size_t>(s)]),
            sidx.data(),
            len,
            out_symbols + start
        );
    };

    main_pool().run(num_stripes, worker);

    for (int rc : rcs) if (rc != 0) return -1;
    return 0;
}

int32_t rv1_rans_encode_gaussian_idx_mt(
    const int32_t* symbols,
    const uint8_t* scale_indices,
    int32_t count,
    int32_t num_stripes,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    g_tables.ensure_init();
    if (num_stripes < 1) num_stripes = 1;
    if (num_stripes > 16) num_stripes = 16;
    if (count < 4096) num_stripes = 1;

    std::vector<std::vector<uint8_t>> chunks(static_cast<size_t>(num_stripes));
    int32_t base_sz = count / num_stripes;

    auto worker = [&](int s) {
        int32_t start = s * base_sz;
        int32_t end = (s == num_stripes - 1) ? count : (start + base_sz);
        int32_t len = end - start;
        int32_t cap = std::max(4 * len + 1024, 4096);
        chunks[static_cast<size_t>(s)].resize(static_cast<size_t>(cap));
        int32_t w = rv1_rans_encode_gaussian(
            symbols + start, scale_indices + start, len, chunks[static_cast<size_t>(s)].data(), cap
        );
        chunks[static_cast<size_t>(s)].resize(w > 0 ? static_cast<size_t>(w) : 0);
    };

    main_pool().run(num_stripes, worker);

    int32_t total = 1 + 4 * num_stripes;
    for (int s = 0; s < num_stripes; ++s) {
        if (chunks[static_cast<size_t>(s)].empty()) return -1;
        total += static_cast<int32_t>(chunks[static_cast<size_t>(s)].size());
    }
    if (total > out_capacity) return -1;

    uint8_t* p = out_buf;
    *p++ = static_cast<uint8_t>(num_stripes);
    for (int s = 0; s < num_stripes; ++s) {
        uint32_t clen = static_cast<uint32_t>(chunks[static_cast<size_t>(s)].size());
        std::memcpy(p, &clen, 4);
        p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(p, chunks[static_cast<size_t>(s)].data(), chunks[static_cast<size_t>(s)].size());
        p += chunks[static_cast<size_t>(s)].size();
    }
    return total;
}

int32_t rv1_rans_decode_gaussian_idx_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* scale_indices,
    int32_t count,
    int32_t* out_symbols
) {
    g_tables.ensure_init();
    if (in_len < 5) return -1;
    int32_t num_stripes = static_cast<int32_t>(in_buf[0]);
    if (num_stripes < 1 || num_stripes > 16 || in_len < 1 + 4 * num_stripes) return -1;

    std::vector<uint32_t> clens(static_cast<size_t>(num_stripes));
    std::vector<const uint8_t*> ptrs(static_cast<size_t>(num_stripes));
    const uint8_t* p = in_buf + 1;
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(&clens[static_cast<size_t>(s)], p, 4);
        p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        ptrs[static_cast<size_t>(s)] = p;
        p += clens[static_cast<size_t>(s)];
    }
    if (p > in_buf + in_len) return -1;

    int32_t base_sz = count / num_stripes;
    std::vector<int32_t> rcs(static_cast<size_t>(num_stripes), 0);

    auto worker = [&](int s) {
        int32_t start = s * base_sz;
        int32_t end = (s == num_stripes - 1) ? count : (start + base_sz);
        int32_t len = end - start;
        rcs[static_cast<size_t>(s)] = rv1_rans_decode_gaussian(
            ptrs[static_cast<size_t>(s)],
            static_cast<int32_t>(clens[static_cast<size_t>(s)]),
            scale_indices + start,
            len,
            out_symbols + start
        );
    };

    main_pool().run(num_stripes, worker);

    for (int rc : rcs) if (rc != 0) return -1;
    return 0;
}


/*
 * Multi-threaded Sparse Detail rANS with optional fused C++ sign masking
 * (eliminates 17ms Python SHAKE-256 + unpackbits pass over 18.8M 4K coefficients!).
 */
int32_t rv1_rans_encode_sparse_mt(
    const int32_t* symbols,
    int32_t count,
    int32_t num_stripes,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    if (num_stripes < 1) num_stripes = 1;
    if (num_stripes > 16) num_stripes = 16;
    if (count < 8192) num_stripes = 1;

    std::vector<std::vector<uint8_t>> chunks(static_cast<size_t>(num_stripes));
    int32_t base_sz = count / num_stripes;

    auto worker = [&](int s) {
        int32_t start = s * base_sz;
        int32_t end = (s == num_stripes - 1) ? count : (start + base_sz);
        int32_t len = end - start;
        std::vector<int32_t> tmp(symbols + start, symbols + end);
        if (sign_key32) {
            apply_stripe_sign_mask(tmp.data(), len, sign_key32, frame_nonce ^ (static_cast<uint64_t>(s) * 0x517cc1b727220a95ULL));
        }
        int32_t cap = std::max(4 * len + 4096, 8192);
        chunks[static_cast<size_t>(s)].resize(static_cast<size_t>(cap));
        int32_t w = rv1_rans_encode_sparse(tmp.data(), len, chunks[static_cast<size_t>(s)].data(), cap);
        chunks[static_cast<size_t>(s)].resize(w > 0 ? static_cast<size_t>(w) : 0);
    };

    bg_pool().run(num_stripes, worker);

    int32_t total = 1 + 4 * num_stripes;
    for (int s = 0; s < num_stripes; ++s) {
        if (chunks[static_cast<size_t>(s)].empty()) return -1;
        total += static_cast<int32_t>(chunks[static_cast<size_t>(s)].size());
    }
    if (total > out_capacity) return -1;

    uint8_t* p = out_buf;
    *p++ = static_cast<uint8_t>(num_stripes);
    for (int s = 0; s < num_stripes; ++s) {
        uint32_t clen = static_cast<uint32_t>(chunks[static_cast<size_t>(s)].size());
        std::memcpy(p, &clen, 4);
        p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(p, chunks[static_cast<size_t>(s)].data(), chunks[static_cast<size_t>(s)].size());
        p += chunks[static_cast<size_t>(s)].size();
    }
    return total;
}

int32_t rv1_rans_decode_sparse_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t expected_count,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    const int32_t* add_ref_or_null,
    int32_t* out_symbols
) {
    if (in_len < 5) return -1;
    int32_t num_stripes = static_cast<int32_t>(in_buf[0]);
    if (num_stripes < 1 || num_stripes > 16 || in_len < 1 + 4 * num_stripes) return -1;

    std::vector<uint32_t> clens(static_cast<size_t>(num_stripes));
    std::vector<const uint8_t*> ptrs(static_cast<size_t>(num_stripes));
    const uint8_t* p = in_buf + 1;
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(&clens[static_cast<size_t>(s)], p, 4);
        p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        ptrs[static_cast<size_t>(s)] = p;
        p += clens[static_cast<size_t>(s)];
    }
    if (p > in_buf + in_len) return -1;

    int32_t base_sz = expected_count / num_stripes;
    std::vector<int32_t> rcs(static_cast<size_t>(num_stripes), 0);

    auto worker = [&](int s) {
        int32_t start = s * base_sz;
        int32_t end = (s == num_stripes - 1) ? expected_count : (start + base_sz);
        int32_t len = end - start;
        int32_t* dst = out_symbols + start;
        int32_t rc = rv1_rans_decode_sparse(
            ptrs[static_cast<size_t>(s)], static_cast<int32_t>(clens[static_cast<size_t>(s)]), len, dst
        );
        if (rc == 0 && sign_key32) {
            apply_stripe_sign_mask(dst, len, sign_key32, frame_nonce ^ (static_cast<uint64_t>(s) * 0x517cc1b727220a95ULL));
        }
        if (rc == 0 && add_ref_or_null) {
            const int32_t* ref = add_ref_or_null + start;
            for (int32_t i = 0; i < len; ++i) dst[i] += ref[i];
        }
        rcs[static_cast<size_t>(s)] = rc;
    };

    bg_pool().run(num_stripes, worker);

    for (int rc : rcs) if (rc != 0) return -1;
    return 0;
}

/*
 * Fused Checkerboard Gather + 8-Stripe rANS Decode + Scatter directly into [C, H, W] int32!
 * Eliminates all NumPy boolean fancy-indexing copies (20ms -> ~2ms at 4K!).
 */
int32_t rv1_rans_decode_checkerboard_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const float* sigma_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t parity,      // 0 = anchors (y+x even), 1 = non-anchors (y+x odd)
    int32_t* out_chw
) {
    const int32_t half_w = W / 2;
    const int32_t half_count = C * H * half_w;
    static std::vector<float> flat_sig;
    static std::vector<int32_t> flat_out;
    if (static_cast<int32_t>(flat_sig.size()) < half_count) {
        flat_sig.resize(static_cast<size_t>(half_count));
        flat_out.resize(static_cast<size_t>(half_count));
    }

    const int nt = 8;
    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const float* sp = sigma_chw + c * H * W;
            float* dp = flat_sig.data() + c * H * half_w;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ parity;
                const float* srow = sp + y * W;
                float* drow = dp + y * half_w;
                for (int32_t j = 0; j < half_w; ++j) {
                    drow[j] = srow[2 * j + x_off];
                }
            }
        }
    });

    int32_t rc = rv1_rans_decode_gaussian_mt(in_buf, in_len, flat_sig.data(), half_count, flat_out.data());
    if (rc != 0) return rc;

    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t* sp = flat_out.data() + c * H * half_w;
            int32_t* dp = out_chw + c * H * W;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ parity;
                const int32_t* srow = sp + y * half_w;
                int32_t* drow = dp + y * W;
                for (int32_t j = 0; j < half_w; ++j) {
                    drow[2 * j + x_off] = srow[j];
                }
            }
        }
    });
    return 0;
}

/*
 * v1.3 Ultra-Fast Fused Checkerboard Encode & Decode taking GPU-quantized uint8 scale indices
 * directly (4x lower GPU->CPU bandwidth, ZERO std::log calls!) + Fused Full-Channel Sign Masking!
 */
int32_t rv1_rans_encode_checkerboard_idx_mt(
    const int32_t* sym_chw,
    const uint8_t* sidx_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t parity,
    int32_t num_stripes,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    const int32_t half_w = W / 2;
    const int32_t half_count = C * H * half_w;
    static std::vector<uint8_t> flat_idx;
    static std::vector<int32_t> flat_sym;
    if (static_cast<int32_t>(flat_idx.size()) < half_count) {
        flat_idx.resize(static_cast<size_t>(half_count));
        flat_sym.resize(static_cast<size_t>(half_count));
    }

    const int nt = 8;
    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t ch_par = (parity == 2) ? ((c < (C / 2)) ? 1 : 0) : (parity & 1);
            const uint8_t* ip = sidx_chw + c * H * W;
            const int32_t* vp = sym_chw + c * H * W;
            uint8_t* di = flat_idx.data() + c * H * half_w;
            int32_t* dv = flat_sym.data() + c * H * half_w;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ ch_par;
                const uint8_t* irow = ip + y * W;
                const int32_t* vrow = vp + y * W;
                uint8_t* dirow = di + y * half_w;
                int32_t* dvrow = dv + y * half_w;
                for (int32_t j = 0; j < half_w; ++j) {
                    int32_t x = 2 * j + x_off;
                    dirow[j] = irow[x];
                    dvrow[j] = vrow[x];
                }
            }
            if (sign_key32) {
                uint64_t ch_nonce = frame_nonce ^ (static_cast<uint64_t>(c) * 0x9e3779b97f4a7c15ULL) ^
                                    (static_cast<uint64_t>(ch_par) * 0xbf58476d1ce4e5b9ULL);
                apply_stripe_sign_mask(dv, H * half_w, sign_key32, ch_nonce);
            }
        }
    });

    return rv1_rans_encode_gaussian_idx_mt(
        flat_sym.data(), flat_idx.data(), half_count, num_stripes, out_buf, out_capacity
    );
}

int32_t rv1_rans_decode_checkerboard_idx_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* sidx_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t parity,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    int32_t* out_chw
) {
    const int32_t half_w = W / 2;
    const int32_t half_count = C * H * half_w;
    static std::vector<uint8_t> flat_idx;
    static std::vector<int32_t> flat_out;
    if (static_cast<int32_t>(flat_idx.size()) < half_count) {
        flat_idx.resize(static_cast<size_t>(half_count));
        flat_out.resize(static_cast<size_t>(half_count));
    }

    const int nt = 8;
    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t ch_par = (parity == 2) ? ((c < (C / 2)) ? 1 : 0) : (parity & 1);
            const uint8_t* ip = sidx_chw + c * H * W;
            uint8_t* di = flat_idx.data() + c * H * half_w;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ ch_par;
                const uint8_t* irow = ip + y * W;
                uint8_t* dirow = di + y * half_w;
                for (int32_t j = 0; j < half_w; ++j) {
                    dirow[j] = irow[2 * j + x_off];
                }
            }
        }
    });

    int32_t rc = rv1_rans_decode_gaussian_idx_mt(in_buf, in_len, flat_idx.data(), half_count, flat_out.data());
    if (rc != 0) return rc;

    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t ch_par = (parity == 2) ? ((c < (C / 2)) ? 1 : 0) : (parity & 1);
            int32_t* sp = flat_out.data() + c * H * half_w;
            if (sign_key32) {
                uint64_t ch_nonce = frame_nonce ^ (static_cast<uint64_t>(c) * 0x9e3779b97f4a7c15ULL) ^
                                    (static_cast<uint64_t>(ch_par) * 0xbf58476d1ce4e5b9ULL);
                apply_stripe_sign_mask(sp, H * half_w, sign_key32, ch_nonce);
            }
            int32_t* dp = out_chw + c * H * W;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ ch_par;
                const int32_t* srow = sp + y * half_w;
                int32_t* drow = dp + y * W;
                for (int32_t j = 0; j < half_w; ++j) {
                    drow[2 * j + x_off] = srow[j];
                }
            }
        }
    });
    return 0;
}

int32_t rv1_rans_decode_checkerboard_idx_f16_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    const uint8_t* sidx_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t parity,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    uint16_t* out_f16_chw
) {
    const int32_t half_w = W / 2;
    const int32_t half_count = C * H * half_w;
    static std::vector<uint8_t> flat_idx;
    static std::vector<int32_t> flat_out;
    if (static_cast<int32_t>(flat_idx.size()) < half_count) {
        flat_idx.resize(static_cast<size_t>(half_count));
        flat_out.resize(static_cast<size_t>(half_count));
    }

    const int nt = 8;
    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t ch_par = (parity == 2) ? ((c < (C / 2)) ? 1 : 0) : (parity & 1);
            const uint8_t* ip = sidx_chw + c * H * W;
            uint8_t* di = flat_idx.data() + c * H * half_w;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ ch_par;
                const uint8_t* irow = ip + y * W;
                uint8_t* dirow = di + y * half_w;
                for (int32_t j = 0; j < half_w; ++j) {
                    dirow[j] = irow[2 * j + x_off];
                }
            }
        }
    });

    int32_t rc = rv1_rans_decode_gaussian_idx_mt(in_buf, in_len, flat_idx.data(), half_count, flat_out.data());
    if (rc != 0) return rc;

    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        for (int32_t c = c0; c < c1; ++c) {
            const int32_t ch_par = (parity == 2) ? ((c < (C / 2)) ? 1 : 0) : (parity & 1);
            int32_t* sp = flat_out.data() + c * H * half_w;
            if (sign_key32) {
                uint64_t ch_nonce = frame_nonce ^ (static_cast<uint64_t>(c) * 0x9e3779b97f4a7c15ULL) ^
                                    (static_cast<uint64_t>(ch_par) * 0xbf58476d1ce4e5b9ULL);
                apply_stripe_sign_mask(sp, H * half_w, sign_key32, ch_nonce);
            }
#ifdef __ARM_NEON
            __fp16* dp = reinterpret_cast<__fp16*>(out_f16_chw) + c * H * W;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ ch_par;
                const int32_t* srow = sp + y * half_w;
                __fp16* drow = dp + y * W;
                for (int32_t j = 0; j < half_w; ++j) {
                    drow[2 * j + x_off] = static_cast<__fp16>(srow[j]);
                }
            }
#else
            uint16_t* dp = out_f16_chw + c * H * W;
            for (int32_t y = 0; y < H; ++y) {
                int32_t x_off = (y & 1) ^ ch_par;
                const int32_t* srow = sp + y * half_w;
                uint16_t* drow = dp + y * W;
                for (int32_t j = 0; j < half_w; ++j) {
                    float fv = static_cast<float>(srow[j]);
                    uint32_t fb;
                    std::memcpy(&fb, &fv, 4);
                    uint16_t sign = static_cast<uint16_t>((fb >> 16) & 0x8000u);
                    int32_t exp = static_cast<int32_t>((fb >> 23) & 0xFFu) - 127 + 15;
                    uint16_t mant = static_cast<uint16_t>((fb >> 13) & 0x03FFu);
                    drow[2 * j + x_off] = (exp <= 0) ? sign : static_cast<uint16_t>(sign | (exp << 10) | mant);
                }
            }
#endif
        }
    });
    return 0;
}

/*
 * v1.3 Cryptographic SHAKE-256 Fisher-Yates Hyperprior Measure-Preserving Bijection.
 * Parallelized across main_pool() with Lemire divisionless index mapping (< 0.2 ms at 4K!).
 */
namespace {

void run_hyperprior_fy_cipher(
    const int32_t* z_in,
    int32_t C,
    int32_t hw,
    const uint8_t* key32,
    uint64_t frame_id,
    bool encrypt,
    int32_t* z_out
) {
    const int nt = std::min<int>(8, std::max<int>(1, C));
    const size_t perm_bytes = static_cast<size_t>(hw > 1 ? (hw - 1) * 4 : 0);
    const size_t sign_bytes = static_cast<size_t>((hw + 7) >> 3);
    const size_t ks_bytes = perm_bytes + sign_bytes;

    main_pool().run(nt, [&](int tid) {
        int32_t c0 = (C * tid) / nt;
        int32_t c1 = (C * (tid + 1)) / nt;
        static thread_local std::vector<int32_t> p;
        static thread_local std::vector<uint8_t> ks;
        if (static_cast<int32_t>(p.size()) < hw) p.resize(static_cast<size_t>(hw));
        if (ks.size() < ks_bytes) ks.resize(ks_bytes);

        uint8_t msg[52];
        std::memcpy(msg, key32, 32);
        std::memcpy(msg + 32, "|RV1_Z_FY_V16|", 14);
        uint32_t fid32 = static_cast<uint32_t>(frame_id & 0xFFFFFFFFULL);
        for (int b = 0; b < 4; ++b) msg[46 + b] = static_cast<uint8_t>((fid32 >> (8 * b)) & 0xFFu);

        for (int32_t c = c0; c < c1; ++c) {
            msg[50] = static_cast<uint8_t>(c & 0xFF);
            msg[51] = static_cast<uint8_t>((c >> 8) & 0xFF);
            shake256_xof(msg, sizeof(msg), ks.data(), ks_bytes);

            for (int32_t i = 0; i < hw; ++i) p[static_cast<size_t>(i)] = i;
            size_t off = 0;
            for (int32_t i = hw - 1; i > 0; --i) {
                uint32_t r = static_cast<uint32_t>(ks[off]) |
                             (static_cast<uint32_t>(ks[off + 1]) << 8) |
                             (static_cast<uint32_t>(ks[off + 2]) << 16) |
                             (static_cast<uint32_t>(ks[off + 3]) << 24);
                off += 4;
                int32_t j = static_cast<int32_t>((static_cast<uint64_t>(r) * static_cast<uint64_t>(i + 1)) >> 32);
                std::swap(p[static_cast<size_t>(i)], p[static_cast<size_t>(j)]);
            }
            const uint8_t* sbytes = ks.data() + perm_bytes;
            const int32_t* in_c = z_in + c * hw;
            int32_t* out_c = z_out + c * hw;
            if (encrypt) {
                for (int32_t k = 0; k < hw; ++k) {
                    int32_t sg = ((sbytes[k >> 3] >> (k & 7)) & 1u) ? -1 : 1;
                    out_c[k] = in_c[p[static_cast<size_t>(k)]] * sg;
                }
            } else {
                for (int32_t k = 0; k < hw; ++k) {
                    int32_t sg = ((sbytes[k >> 3] >> (k & 7)) & 1u) ? -1 : 1;
                    out_c[p[static_cast<size_t>(k)]] = in_c[k] * sg;
                }
            }
        }
    });
}

} // namespace

int32_t rv1_hyperprior_encrypt(
    const int32_t* z_in,
    int32_t C,
    int32_t hw,
    const uint8_t* key32,
    uint64_t frame_id,
    int32_t* z_out
) {
    if (!key32 || C <= 0 || hw <= 0) return -1;
    run_hyperprior_fy_cipher(z_in, C, hw, key32, frame_id, true, z_out);
    return 0;
}

int32_t rv1_hyperprior_decrypt(
    const int32_t* z_enc,
    int32_t C,
    int32_t hw,
    const uint8_t* key32,
    uint64_t frame_id,
    int32_t* z_out
) {
    if (!key32 || C <= 0 || hw <= 0) return -1;
    run_hyperprior_fy_cipher(z_enc, C, hw, key32, frame_id, false, z_out);
    return 0;
}

/*
 * v1.3 Native C++17 Viterbi Wet-Paper Syndrome-Trellis Code (h=7) Encoder!
 * Packs 128 trellis decision bits into 2x uint64_t (16 bytes/col -> 4.2 MB L2-resident for ML-DSA-65),
 * cutting keyframe STC embedding from ~400 ms in Python to < 1.0 ms in C++17!
 */
int32_t rv1_stc_embed_viterbi_h7(
    const uint8_t* cover_bits,
    const float* costs,
    const uint8_t* msg_bits,
    int32_t num_msg_bits,
    int32_t w,
    const uint32_t* h_cols,
    uint8_t* out_stego_bits,
    double* out_total_cost
) {
    if (num_msg_bits <= 0 || w < 2 || w > 16) return -1;
    const int32_t N = num_msg_bits * w;
    constexpr int NUM_STATES = 128; // h = 7 => 2^7 = 128 states
    constexpr double INF = 1e18;

    double wght[NUM_STATES];
    double next_wght[NUM_STATES];
    for (int s = 0; s < NUM_STATES; ++s) wght[s] = INF;
    wght[0] = 0.0;

    // 2 x uint64_t per column = 128 packed decision bits!
    static thread_local std::vector<uint64_t> path_bits;
    if (path_bits.size() < static_cast<size_t>(N) * 2) {
        path_bits.resize(static_cast<size_t>(N) * 2);
    }

    int32_t col_idx = 0;
    for (int32_t block = 0; block < num_msg_bits; ++block) {
        for (int32_t j = 0; j < w; ++j) {
            const uint8_t c_bit = cover_bits[col_idx];
            const double rho = static_cast<double>(costs[col_idx]);
            const int col_vec = static_cast<int>(h_cols[j]) & 127;
            const double add0 = (c_bit == 1) ? rho : 0.0;
            const double add1 = (c_bit == 0) ? rho : 0.0;

            uint64_t p_lo = 0, p_hi = 0;
            for (int s = 0; s < 64; ++s) {
                double c0 = wght[s] + add0;
                double c1 = wght[s ^ col_vec] + add1;
                if (c1 < c0) {
                    next_wght[s] = c1;
                    p_lo |= (1ULL << s);
                } else {
                    next_wght[s] = c0;
                }
            }
            for (int s = 64; s < 128; ++s) {
                double c0 = wght[s] + add0;
                double c1 = wght[s ^ col_vec] + add1;
                if (c1 < c0) {
                    next_wght[s] = c1;
                    p_hi |= (1ULL << (s - 64));
                } else {
                    next_wght[s] = c0;
                }
            }
            path_bits[static_cast<size_t>(col_idx) * 2] = p_lo;
            path_bits[static_cast<size_t>(col_idx) * 2 + 1] = p_hi;
            std::memcpy(wght, next_wght, sizeof(wght));
            col_idx++;
        }

        // Prune states whose LSB != m_bit, and shift state right by 1
        const int m_bit = static_cast<int>(msg_bits[block]) & 1;
        for (int s = 0; s < 64; ++s) {
            wght[s] = next_wght[(s << 1) | m_bit];
        }
        for (int s = 64; s < 128; ++s) {
            wght[s] = INF;
        }
    }

    int best_state = 0;
    double best_cost = wght[0];
    for (int s = 1; s < 64; ++s) {
        if (wght[s] < best_cost) {
            best_cost = wght[s];
            best_state = s;
        }
    }
    if (out_total_cost) *out_total_cost = best_cost;

    int state = best_state;
    col_idx = N - 1;
    for (int32_t block = num_msg_bits - 1; block >= 0; --block) {
        state = ((state << 1) | (static_cast<int>(msg_bits[block]) & 1)) & 127;
        for (int32_t j = w - 1; j >= 0; --j) {
            uint64_t word = path_bits[static_cast<size_t>(col_idx) * 2 + (state >> 6)];
            uint8_t bit = static_cast<uint8_t>((word >> (state & 63)) & 1ULL);
            out_stego_bits[col_idx] = bit;
            if (bit) state ^= (static_cast<int>(h_cols[j]) & 127);
            col_idx--;
        }
    }
    return 0;
}


/*
 * Native C++ Wet-Paper Syndrome-Trellis Code (h=7) Extractor: m = H @ stego_bits (mod 2).
 * Extracts a full 3,309-byte ML-DSA-65 signature (26,488 bits * w=10 = 264,880 cover bits)
 * in < 0.3 ms (vs. ~199 ms in Python).
 */
int32_t rv1_stc_extract_h7(
    const uint8_t* stego_bits,
    int32_t num_msg_bits,
    int32_t w,
    const uint32_t* h_cols,
    uint8_t* out_msg_bits
) {
    uint32_t state = 0;
    int32_t col_idx = 0;
    for (int32_t block = 0; block < num_msg_bits; ++block) {
        for (int32_t j = 0; j < w; ++j) {
            if (stego_bits[col_idx++]) {
                state ^= h_cols[j];
            }
        }
        out_msg_bits[block] = static_cast<uint8_t>(state & 1u);
        state >>= 1;
    }
    return 0;
}


/*
 * Fast C++ keyed cover selector (Feistel / coprime-stride bijection over [0..total_n-1]).
 * Eliminates 150ms NumPy rng.permutation(12.5M) during 4K STC extraction!
 */
int32_t rv1_stc_gather_lsb_fast(
    const int32_t* coeffs,
    int32_t total_n,
    uint64_t r0,
    uint64_t r1,
    int32_t use_n,
    uint8_t* out_lsb
) {
    if (use_n > total_n || total_n <= 0) return -1;
    uint64_t start = r0 % static_cast<uint64_t>(total_n);
    // Find a SHAKE-256-derived stride coprime to total_n (guaranteed bijection over [0..total_n-1])
    uint64_t stride = (r1 % static_cast<uint64_t>(total_n)) | 1ULL;
    auto gcd_u64 = [](uint64_t a, uint64_t b) {
        while (b) { uint64_t t = a % b; a = b; b = t; }
        return a;
    };
    while (gcd_u64(stride, static_cast<uint64_t>(total_n)) != 1ULL) {
        stride = (stride + 1ULL) % static_cast<uint64_t>(total_n);
        if (stride == 0) stride = 1;
    }
    uint64_t pos = start;
    const uint64_t mod = static_cast<uint64_t>(total_n);
    for (int32_t i = 0; i < use_n; ++i) {
        int32_t v = coeffs[pos];
        int32_t av = v < 0 ? -v : v;
        out_lsb[i] = static_cast<uint8_t>(av & 1);
        pos += stride;
        if (pos >= mod) pos -= mod;
    }
    return 0;
}

/*
 * 8-Thread C++ Exact 2-Level Inverse LeGall 5/3 Lifting DWT + BT.709 YCbCr -> RGB.
 * Takes b_hat [12, H/4, W/4] float32 (LL2, LH2, HL2, HH2) and optional q_detail [9, H/2, W/2] int32
 * (already in CPU RAM from sparse rANS — eliminates 75MB 4K CPU->GPU upload!), producing
 * cropped RGB [3, orig_h, orig_w] float32 matching PyTorch LiftingDWT2D.inverse() to < 1e-6.
 */
namespace {

void inv_dwt_1level_plane_mt(
    const float* LL, const float* LH, const float* HL, const float* HH,
    int32_t h2, int32_t w2, float* out, float* s_w, float* d_w, int num_threads
) {
    const int32_t H = h2 * 2;
    const int32_t W = w2 * 2;

    auto run_v = [&](int tid) {
        int32_t x0 = (w2 * tid) / num_threads;
        int32_t x1 = (w2 * (tid + 1)) / num_threads;
        auto lift_band = [&](const float* s_in, const float* d_in, float* dst) {
            for (int32_t y = 0; y < h2; ++y) {
                int32_t yp = (y > 0) ? (y - 1) : 0;
                const float* s_row = s_in + y * w2;
                const float* d_row = d_in + y * w2;
                const float* dp_row = d_in + yp * w2;
                float* e_out = dst + (2 * y) * w2;
                for (int32_t x = x0; x < x1; ++x) {
                    e_out[x] = s_row[x] - 0.25f * (d_row[x] + dp_row[x]);
                }
            }
            for (int32_t y = 0; y < h2; ++y) {
                int32_t yn = (y + 1 < h2) ? (y + 1) : (h2 - 1);
                const float* d_row = d_in + y * w2;
                const float* e0 = dst + (2 * y) * w2;
                const float* e1 = dst + (2 * yn) * w2;
                float* o_out = dst + (2 * y + 1) * w2;
                for (int32_t x = x0; x < x1; ++x) {
                    o_out[x] = d_row[x] + 0.5f * (e0[x] + e1[x]);
                }
            }
        };
        lift_band(LL, LH, s_w);
        lift_band(HL, HH, d_w);
    };

    {
        std::vector<std::thread> ths;
        for (int t = 0; t < num_threads; ++t) ths.emplace_back(run_v, t);
        for (auto& th : ths) th.join();
    }

    auto run_h = [&](int tid) {
        int32_t y0 = (H * tid) / num_threads;
        int32_t y1 = (H * (tid + 1)) / num_threads;
        std::vector<float> even_row(static_cast<size_t>(w2));
        for (int32_t y = y0; y < y1; ++y) {
            const float* sr = s_w + y * w2;
            const float* dr = d_w + y * w2;
            float* orow = out + y * W;
            even_row[0] = sr[0] - 0.5f * dr[0];
            for (int32_t x = 1; x < w2; ++x) {
                even_row[x] = sr[x] - 0.25f * (dr[x] + dr[x - 1]);
            }
            for (int32_t x = 0; x < w2 - 1; ++x) {
                float e0 = even_row[x];
                orow[2 * x] = e0;
                orow[2 * x + 1] = dr[x] + 0.5f * (e0 + even_row[x + 1]);
            }
            float elast = even_row[w2 - 1];
            orow[2 * (w2 - 1)] = elast;
            orow[2 * (w2 - 1) + 1] = dr[w2 - 1] + elast;
        }
    };

    {
        std::vector<std::thread> ths;
        for (int t = 0; t < num_threads; ++t) ths.emplace_back(run_h, t);
        for (auto& th : ths) th.join();
    }
}

} // namespace

/*
 * v1.3 L1-Cached 3-Row Sliding-Window + ARM NEON 2-Level Inverse LeGall 5/3 Lifting DWT + BT.709 RGB.
 * Eliminates the entire 100 MB intermediate sw3/dw3 buffer (saving 300 MB/frame DRAM traffic at 4K!)
 * while supporting chroma detail step scaling, continuous warped detail prediction, and zero-overhead
 * LL1 / padded-YCbCr DPB extraction.
 */
int32_t rv1_inv_dwt_2level_v13_mt(
    const float* b_hat_12,
    int32_t* q_detail_9,
    const float* pred_detail_9,
    float detail_step,
    float chroma_step_scale,
    int32_t pad_h,
    int32_t pad_w,
    int32_t orig_h,
    int32_t orig_w,
    float* out_rgb_3,
    float* out_half_rgb_3,
    float* out_ll1_3,
    float* out_ycbcr_padded_3,
    uint16_t* out_ll1_f16_3,
    int32_t detail_channels
) {
    const int32_t h4 = pad_h / 4, w4 = pad_w / 4;
    const int32_t h2 = pad_h / 2, w2 = pad_w / 2;
    const int32_t plane4 = h4 * w4;
    const int32_t plane2 = h2 * w2;
    const int32_t plane1 = pad_h * pad_w;
    const int num_threads = 8;

    static std::vector<float> ll1_scratch;
    float* ll1_ptr = out_ll1_3;
    if (!ll1_ptr) {
        if (ll1_scratch.size() < static_cast<size_t>(3 * plane2)) {
            ll1_scratch.resize(static_cast<size_t>(3 * plane2));
        }
        ll1_ptr = ll1_scratch.data();
    }

    const int32_t hh = (orig_h + 1) / 2;
    const int32_t hw = (orig_w + 1) / 2;
    const int32_t hp = hh * hw;

    // 1. L1-Cached 8-Thread Level-2 Inverse DWT -> LL1 (+ fused L1-hot FP16 LL1 & Half-Res RGB!)
    main_pool().run(num_threads, [&](int tid) {
        const int32_t y4_0 = (h4 * tid) / num_threads;
        const int32_t y4_1 = (h4 * (tid + 1)) / num_threads;
        if (y4_0 >= y4_1) return;

        std::vector<float> l2_buf(static_cast<size_t>(19) * w4);
        float* se0[3] = {l2_buf.data() + 0 * w4, l2_buf.data() + 1 * w4, l2_buf.data() + 2 * w4};
        float* de0[3] = {l2_buf.data() + 3 * w4, l2_buf.data() + 4 * w4, l2_buf.data() + 5 * w4};
        float* se1[3] = {l2_buf.data() + 6 * w4, l2_buf.data() + 7 * w4, l2_buf.data() + 8 * w4};
        float* de1[3] = {l2_buf.data() + 9 * w4, l2_buf.data() + 10 * w4, l2_buf.data() + 11 * w4};
        float* so2[3] = {l2_buf.data() + 12 * w4, l2_buf.data() + 13 * w4, l2_buf.data() + 14 * w4};
        float* do2[3] = {l2_buf.data() + 15 * w4, l2_buf.data() + 16 * w4, l2_buf.data() + 17 * w4};
        float* er     = l2_buf.data() + 18 * w4;

        auto compute_l2_even = [&](int32_t y, float* se_dst[3], float* de_dst[3]) {
            const int32_t yp = (y > 0) ? (y - 1) : 0;
            for (int c = 0; c < 3; ++c) {
                const float* ll2 = b_hat_12 + (0 + c) * plane4;
                const float* lh2 = b_hat_12 + (3 + c) * plane4;
                const float* hl2 = b_hat_12 + (6 + c) * plane4;
                const float* hh2 = b_hat_12 + (9 + c) * plane4;
                const float* sr = ll2 + y * w4;
                const float* dr = lh2 + y * w4, *dpr = lh2 + yp * w4;
                const float* hr = hl2 + y * w4;
                const float* qr = hh2 + y * w4, *qpr = hh2 + yp * w4;
                float* se = se_dst[c];
                float* de = de_dst[c];
                for (int32_t x = 0; x < w4; ++x) {
                    se[x] = sr[x] - 0.25f * (dr[x] + dpr[x]);
                    de[x] = hr[x] - 0.25f * (qr[x] + qpr[x]);
                }
            }
        };

        auto finish_l2_row = [&](int32_t yh, float* s_in[3], float* d_in[3]) {
            for (int c = 0; c < 3; ++c) {
                const float* sr = s_in[c];
                const float* dr = d_in[c];
                float* orow = ll1_ptr + c * plane2 + yh * w2;
                er[0] = sr[0] - 0.5f * dr[0];
                for (int32_t x = 1; x < w4; ++x) er[x] = sr[x] - 0.25f * (dr[x] + dr[x - 1]);
                for (int32_t x = 0; x < w4 - 1; ++x) {
                    float e0 = er[x];
                    orow[2 * x] = e0;
                    orow[2 * x + 1] = dr[x] + 0.5f * (e0 + er[x + 1]);
                }
                float el = er[w4 - 1];
                orow[2 * (w4 - 1)] = el;
                orow[2 * (w4 - 1) + 1] = dr[w4 - 1] + el;

                if (out_ll1_f16_3) {
                    uint16_t* dst16 = out_ll1_f16_3 + c * plane2 + yh * w2;
                    int32_t x = 0;
#ifdef __ARM_NEON
                    for (; x + 4 <= w2; x += 4) {
                        float16x4_t h = vcvt_f16_f32(vld1q_f32(orow + x));
                        vst1_f16(reinterpret_cast<__fp16*>(dst16 + x), h);
                    }
#endif
                    for (; x < w2; ++x) {
#if defined(__ARM_NEON) || defined(__clang__)
                        __fp16 hv = static_cast<__fp16>(orow[x]);
                        std::memcpy(dst16 + x, &hv, sizeof(uint16_t));
#endif
                    }
                }
            }

            if (out_half_rgb_3 && yh < hh) {
                const float* py  = ll1_ptr + yh * w2;
                const float* pcb = ll1_ptr + plane2 + yh * w2;
                const float* pcr = ll1_ptr + 2 * plane2 + yh * w2;
                float* pr = out_half_rgb_3 + yh * hw;
                float* pg = out_half_rgb_3 + hp + yh * hw;
                float* pb = out_half_rgb_3 + 2 * hp + yh * hw;
                int32_t x = 0;
#ifdef __ARM_NEON
                const float32x4_t c_15748 = vdupq_n_f32(1.5748f);
                const float32x4_t c_18556 = vdupq_n_f32(1.8556f);
                const float32x4_t c_02126 = vdupq_n_f32(0.2126f);
                const float32x4_t c_00722 = vdupq_n_f32(0.0722f);
                const float32x4_t c_inv_g = vdupq_n_f32(1.0f / 0.7152f);
                const float32x4_t v_zero  = vdupq_n_f32(0.0f);
                const float32x4_t v_one   = vdupq_n_f32(1.0f);
                for (; x + 4 <= hw; x += 4) {
                    float32x4_t Y  = vld1q_f32(py + x);
                    float32x4_t Cb = vld1q_f32(pcb + x);
                    float32x4_t Cr = vld1q_f32(pcr + x);
                    float32x4_t rr = vmlaq_f32(Y, Cr, c_15748);
                    float32x4_t br = vmlaq_f32(Y, Cb, c_18556);
                    float32x4_t gr = vmulq_f32(vmlsq_f32(vmlsq_f32(Y, rr, c_02126), br, c_00722), c_inv_g);
                    vst1q_f32(pr + x, vminq_f32(vmaxq_f32(rr, v_zero), v_one));
                    vst1q_f32(pg + x, vminq_f32(vmaxq_f32(gr, v_zero), v_one));
                    vst1q_f32(pb + x, vminq_f32(vmaxq_f32(br, v_zero), v_one));
                }
#endif
                for (; x < hw; ++x) {
                    float Y = py[x], Cb = pcb[x], Cr = pcr[x];
                    float r_raw = Y + 1.5748f * Cr;
                    float b_raw = Y + 1.8556f * Cb;
                    float g_raw = (Y - 0.2126f * r_raw - 0.0722f * b_raw) / 0.7152f;
                    pr[x] = std::clamp(r_raw, 0.0f, 1.0f);
                    pg[x] = std::clamp(g_raw, 0.0f, 1.0f);
                    pb[x] = std::clamp(b_raw, 0.0f, 1.0f);
                }
            }
        };

        compute_l2_even(y4_0, se0, de0);
        for (int32_t y = y4_0; y < y4_1; ++y) {
            const int32_t yn = (y + 1 < h4) ? (y + 1) : (h4 - 1);
            compute_l2_even(yn, se1, de1);
            for (int c = 0; c < 3; ++c) {
                const float* lh2_y = b_hat_12 + (3 + c) * plane4 + y * w4;
                const float* hh2_y = b_hat_12 + (9 + c) * plane4 + y * w4;
                const float* e0 = se0[c], *e1 = se1[c];
                const float* d0 = de0[c], *d1 = de1[c];
                float* soc = so2[c], *doc = do2[c];
                for (int32_t x = 0; x < w4; ++x) {
                    soc[x] = lh2_y[x] + 0.5f * (e0[x] + e1[x]);
                    doc[x] = hh2_y[x] + 0.5f * (d0[x] + d1[x]);
                }
            }
            finish_l2_row(2 * y, se0, de0);
            finish_l2_row(2 * y + 1, so2, do2);
            for (int c = 0; c < 3; ++c) {
                std::swap(se0[c], se1[c]);
                std::swap(de0[c], de1[c]);
            }
        }
    });

    // 3. L1-Cached 3-Row Sliding-Window Vertical + Horizontal Inverse Lifting + NEON BT.709 RGB!
    const float c_steps[3] = {detail_step, detail_step * chroma_step_scale, detail_step * chroma_step_scale};
    const float hh_steps[3] = {c_steps[0] * 1.35f, c_steps[1] * 1.35f, c_steps[2] * 1.35f};
    const int32_t out_plane = orig_h * orig_w;
    const int32_t det_ch = (detail_channels == 3) ? 1 : 3;
    const bool has_det = (q_detail_9 != nullptr) || (pred_detail_9 != nullptr);

    main_pool().run(num_threads, [&](int tid) {
        const int32_t y0 = (h2 * tid) / num_threads;
        const int32_t y1 = (h2 * (tid + 1)) / num_threads;
        if (y0 >= y1) return;

        // Per-thread L1-resident rolling buffers (only 12 rows of w2=1920 floats = 92 KB total!)
        std::vector<float> buf(static_cast<size_t>(18) * w2);
        float* se0[3] = {buf.data() + 0 * w2, buf.data() + 1 * w2, buf.data() + 2 * w2};
        float* de0[3] = {buf.data() + 3 * w2, buf.data() + 4 * w2, buf.data() + 5 * w2};
        float* se1[3] = {buf.data() + 6 * w2, buf.data() + 7 * w2, buf.data() + 8 * w2};
        float* de1[3] = {buf.data() + 9 * w2, buf.data() + 10 * w2, buf.data() + 11 * w2};
        float* so[3]  = {buf.data() + 12 * w2, buf.data() + 13 * w2, buf.data() + 14 * w2};
        float* do_[3] = {buf.data() + 15 * w2, buf.data() + 16 * w2, buf.data() + 17 * w2};

        std::vector<float> e_h(static_cast<size_t>(3) * w2);
        float* ey = e_h.data(), *ecb = e_h.data() + w2, *ecr = e_h.data() + 2 * w2;
        std::vector<float> y_full(static_cast<size_t>(pad_w));
        std::vector<float> cb_full(static_cast<size_t>(pad_w));
        std::vector<float> cr_full(static_cast<size_t>(pad_w));

        auto compute_even_row = [&](int32_t y, float* se_dst[3], float* de_dst[3]) {
            const int32_t yp = (y > 0) ? (y - 1) : 0;
            for (int c = 0; c < 3; ++c) {
                const float* __restrict__ ll_r = ll1_ptr + c * plane2 + y * w2;
                float* __restrict__ se = se_dst[c];
                float* __restrict__ de = de_dst[c];
                if (!has_det || c >= det_ch) {
                    std::memcpy(se, ll_r, static_cast<size_t>(w2) * sizeof(float));
                    std::memset(de, 0, static_cast<size_t>(w2) * sizeof(float));
                } else {
                    const float st = c_steps[c];
                    const float hst = hh_steps[c];
                    const int32_t lh_off = (0 * det_ch + c) * plane2;
                    const int32_t hl_off = (1 * det_ch + c) * plane2;
                    const int32_t hh_off = (2 * det_ch + c) * plane2;
                    if (q_detail_9 && pred_detail_9) {
                        const int32_t* __restrict__ qlh_y  = q_detail_9 + lh_off + y * w2;
                        const int32_t* __restrict__ qlh_yp = q_detail_9 + lh_off + yp * w2;
                        const int32_t* __restrict__ qhl_y  = q_detail_9 + hl_off + y * w2;
                        const int32_t* __restrict__ qhh_y  = q_detail_9 + hh_off + y * w2;
                        const int32_t* __restrict__ qhh_yp = q_detail_9 + hh_off + yp * w2;
                        const float* __restrict__ plh_y  = pred_detail_9 + lh_off + y * w2;
                        const float* __restrict__ plh_yp = pred_detail_9 + lh_off + yp * w2;
                        const float* __restrict__ phl_y  = pred_detail_9 + hl_off + y * w2;
                        const float* __restrict__ phh_y  = pred_detail_9 + hh_off + y * w2;
                        const float* __restrict__ phh_yp = pred_detail_9 + hh_off + yp * w2;
                        for (int32_t x = 0; x < w2; ++x) {
                            float lh_v  = static_cast<float>(qlh_y[x])  * st  + plh_y[x];
                            float lhp_v = static_cast<float>(qlh_yp[x]) * st  + plh_yp[x];
                            float hl_v  = static_cast<float>(qhl_y[x])  * st  + phl_y[x];
                            float hh_v  = static_cast<float>(qhh_y[x])  * hst + phh_y[x];
                            float hhp_v = static_cast<float>(qhh_yp[x]) * hst + phh_yp[x];
                            se[x] = ll_r[x] - 0.25f * (lh_v + lhp_v);
                            de[x] = hl_v - 0.25f * (hh_v + hhp_v);
                        }
                    } else if (q_detail_9) {
                        const int32_t* __restrict__ qlh_y  = q_detail_9 + lh_off + y * w2;
                        const int32_t* __restrict__ qlh_yp = q_detail_9 + lh_off + yp * w2;
                        const int32_t* __restrict__ qhl_y  = q_detail_9 + hl_off + y * w2;
                        const int32_t* __restrict__ qhh_y  = q_detail_9 + hh_off + y * w2;
                        const int32_t* __restrict__ qhh_yp = q_detail_9 + hh_off + yp * w2;
                        for (int32_t x = 0; x < w2; ++x) {
                            float lh_v  = static_cast<float>(qlh_y[x])  * st;
                            float lhp_v = static_cast<float>(qlh_yp[x]) * st;
                            float hl_v  = static_cast<float>(qhl_y[x])  * st;
                            float hh_v  = static_cast<float>(qhh_y[x])  * hst;
                            float hhp_v = static_cast<float>(qhh_yp[x]) * hst;
                            se[x] = ll_r[x] - 0.25f * (lh_v + lhp_v);
                            de[x] = hl_v - 0.25f * (hh_v + hhp_v);
                        }
                    } else {
                        const float* __restrict__ plh_y  = pred_detail_9 + lh_off + y * w2;
                        const float* __restrict__ plh_yp = pred_detail_9 + lh_off + yp * w2;
                        const float* __restrict__ phl_y  = pred_detail_9 + hl_off + y * w2;
                        const float* __restrict__ phh_y  = pred_detail_9 + hh_off + y * w2;
                        const float* __restrict__ phh_yp = pred_detail_9 + hh_off + yp * w2;
                        for (int32_t x = 0; x < w2; ++x) {
                            se[x] = ll_r[x] - 0.25f * (plh_y[x] + plh_yp[x]);
                            de[x] = phl_y[x] - 0.25f * (phh_y[x] + phh_yp[x]);
                        }
                    }
                }
            }
        };

        auto finish_horiz_and_rgb = [&](int32_t full_y, float* s_in[3], float* d_in[3]) {
            if (full_y >= orig_h && !out_ycbcr_padded_3) return;
            const float* sy = s_in[0], *dy = d_in[0];
            const float* scb = s_in[1], *dcb = d_in[1];
            const float* scr = s_in[2], *dcr = d_in[2];

            ey[0]  = sy[0]  - 0.5f * dy[0];
            ecb[0] = scb[0] - 0.5f * dcb[0];
            ecr[0] = scr[0] - 0.5f * dcr[0];
            for (int32_t x = 1; x < w2; ++x) {
                ey[x]  = sy[x]  - 0.25f * (dy[x]  + dy[x - 1]);
                ecb[x] = scb[x] - 0.25f * (dcb[x] + dcb[x - 1]);
                ecr[x] = scr[x] - 0.25f * (dcr[x] + dcr[x - 1]);
            }
            for (int32_t x = 0; x < w2 - 1; ++x) {
                y_full[2 * x]      = ey[x];
                y_full[2 * x + 1]  = dy[x]  + 0.5f * (ey[x]  + ey[x + 1]);
                cb_full[2 * x]     = ecb[x];
                cb_full[2 * x + 1] = dcb[x] + 0.5f * (ecb[x] + ecb[x + 1]);
                cr_full[2 * x]     = ecr[x];
                cr_full[2 * x + 1] = dcr[x] + 0.5f * (ecr[x] + ecr[x + 1]);
            }
            int32_t xl = w2 - 1;
            y_full[2 * xl]      = ey[xl];  y_full[2 * xl + 1]  = dy[xl]  + ey[xl];
            cb_full[2 * xl]     = ecb[xl]; cb_full[2 * xl + 1] = dcb[xl] + ecb[xl];
            cr_full[2 * xl]     = ecr[xl]; cr_full[2 * xl + 1] = dcr[xl] + ecr[xl];

            if (out_ycbcr_padded_3 && full_y < pad_h) {
                std::memcpy(out_ycbcr_padded_3 + 0 * plane1 + full_y * pad_w, y_full.data(), static_cast<size_t>(pad_w) * sizeof(float));
                std::memcpy(out_ycbcr_padded_3 + 1 * plane1 + full_y * pad_w, cb_full.data(), static_cast<size_t>(pad_w) * sizeof(float));
                std::memcpy(out_ycbcr_padded_3 + 2 * plane1 + full_y * pad_w, cr_full.data(), static_cast<size_t>(pad_w) * sizeof(float));
            }
            if (full_y >= orig_h || !out_rgb_3) return;

            float* r_row = out_rgb_3 + full_y * orig_w;
            float* g_row = out_rgb_3 + out_plane + full_y * orig_w;
            float* b_row = out_rgb_3 + 2 * out_plane + full_y * orig_w;
            int32_t ox = 0;
#ifdef __ARM_NEON
            const float32x4_t c_15748 = vdupq_n_f32(1.5748f);
            const float32x4_t c_18556 = vdupq_n_f32(1.8556f);
            const float32x4_t c_02126 = vdupq_n_f32(0.2126f);
            const float32x4_t c_00722 = vdupq_n_f32(0.0722f);
            const float32x4_t c_inv_g = vdupq_n_f32(1.0f / 0.7152f);
            const float32x4_t v_zero  = vdupq_n_f32(0.0f);
            const float32x4_t v_one   = vdupq_n_f32(1.0f);
            for (; ox + 4 <= orig_w; ox += 4) {
                float32x4_t Y  = vld1q_f32(y_full.data() + ox);
                float32x4_t Cb = vld1q_f32(cb_full.data() + ox);
                float32x4_t Cr = vld1q_f32(cr_full.data() + ox);
                float32x4_t rr = vmlaq_f32(Y, Cr, c_15748);
                float32x4_t br = vmlaq_f32(Y, Cb, c_18556);
                float32x4_t gr = vmulq_f32(vmlsq_f32(vmlsq_f32(Y, rr, c_02126), br, c_00722), c_inv_g);
                vst1q_f32(r_row + ox, vminq_f32(vmaxq_f32(rr, v_zero), v_one));
                vst1q_f32(g_row + ox, vminq_f32(vmaxq_f32(gr, v_zero), v_one));
                vst1q_f32(b_row + ox, vminq_f32(vmaxq_f32(br, v_zero), v_one));
            }
#endif
            for (; ox < orig_w; ++ox) {
                float Y = y_full[ox], Cb = cb_full[ox], Cr = cr_full[ox];
                float r_raw = Y + 1.5748f * Cr;
                float b_raw = Y + 1.8556f * Cb;
                float g_raw = (Y - 0.2126f * r_raw - 0.0722f * b_raw) / 0.7152f;
                r_row[ox] = std::clamp(r_raw, 0.0f, 1.0f);
                g_row[ox] = std::clamp(g_raw, 0.0f, 1.0f);
                b_row[ox] = std::clamp(b_raw, 0.0f, 1.0f);
            }
        };

        // Prime sliding window at y0
        compute_even_row(y0, se0, de0);
        for (int32_t y = y0; y < y1; ++y) {
            const int32_t yn = (y + 1 < h2) ? (y + 1) : (h2 - 1);
            compute_even_row(yn, se1, de1);
            for (int c = 0; c < 3; ++c) {
                float* soc = so[c], *doc = do_[c];
                const float* e0 = se0[c], *e1 = se1[c];
                const float* d0 = de0[c], *d1 = de1[c];
                if (!has_det || c >= det_ch) {
                    for (int32_t x = 0; x < w2; ++x) {
                        soc[x] = 0.5f * (e0[x] + e1[x]);
                        doc[x] = 0.0f;
                    }
                } else {
                    const float st = c_steps[c];
                    const float hst = hh_steps[c];
                    const int32_t lh_off = (0 * det_ch + c) * plane2;
                    const int32_t hh_off = (2 * det_ch + c) * plane2;
                    float* __restrict__ soc_r = soc;
                    float* __restrict__ doc_r = doc;
                    if (q_detail_9 && pred_detail_9) {
                        const int32_t* __restrict__ qlh_y = q_detail_9 + lh_off + y * w2;
                        const int32_t* __restrict__ qhh_y = q_detail_9 + hh_off + y * w2;
                        const float* __restrict__ plh_y = pred_detail_9 + lh_off + y * w2;
                        const float* __restrict__ phh_y = pred_detail_9 + hh_off + y * w2;
                        for (int32_t x = 0; x < w2; ++x) {
                            soc_r[x] = (static_cast<float>(qlh_y[x]) * st  + plh_y[x]) + 0.5f * (e0[x] + e1[x]);
                            doc_r[x] = (static_cast<float>(qhh_y[x]) * hst + phh_y[x]) + 0.5f * (d0[x] + d1[x]);
                        }
                    } else if (q_detail_9) {
                        const int32_t* __restrict__ qlh_y = q_detail_9 + lh_off + y * w2;
                        const int32_t* __restrict__ qhh_y = q_detail_9 + hh_off + y * w2;
                        for (int32_t x = 0; x < w2; ++x) {
                            soc_r[x] = static_cast<float>(qlh_y[x]) * st  + 0.5f * (e0[x] + e1[x]);
                            doc_r[x] = static_cast<float>(qhh_y[x]) * hst + 0.5f * (d0[x] + d1[x]);
                        }
                    } else {
                        const float* __restrict__ plh_y = pred_detail_9 + lh_off + y * w2;
                        const float* __restrict__ phh_y = pred_detail_9 + hh_off + y * w2;
                        for (int32_t x = 0; x < w2; ++x) {
                            soc_r[x] = plh_y[x] + 0.5f * (e0[x] + e1[x]);
                            doc_r[x] = phh_y[x] + 0.5f * (d0[x] + d1[x]);
                        }
                    }
                }
            }
            finish_horiz_and_rgb(2 * y, se0, de0);
            finish_horiz_and_rgb(2 * y + 1, so, do_);
            for (int c = 0; c < 3; ++c) {
                std::swap(se0[c], se1[c]);
                std::swap(de0[c], de1[c]);
            }
        }
    });

    // Barrier-synchronized DPB q_detail update AFTER all 8 inverse-lifting threads finish reading stripe boundaries!
    // Eliminates the cross-stripe read/write data race on `q_detail_9[y1 - 1]` and `q_detail_9[y1]`!
    if (pred_detail_9 && q_detail_9 && out_ycbcr_padded_3) {
        main_pool().run(num_threads, [&](int tid) {
            const int32_t y0 = (h2 * tid) / num_threads;
            const int32_t y1 = (h2 * (tid + 1)) / num_threads;
            for (int c = 0; c < det_ch; ++c) {
                const float inv_st = 1.0f / c_steps[c];
                const float inv_hst = 1.0f / hh_steps[c];
                for (int32_t y = y0; y < y1; ++y) {
                    int32_t* qlh_y = q_detail_9 + (0 * det_ch + c) * plane2 + y * w2;
                    int32_t* qhl_y = q_detail_9 + (1 * det_ch + c) * plane2 + y * w2;
                    int32_t* qhh_y = q_detail_9 + (2 * det_ch + c) * plane2 + y * w2;
                    const float* plh_y = pred_detail_9 + (0 * det_ch + c) * plane2 + y * w2;
                    const float* phl_y = pred_detail_9 + (1 * det_ch + c) * plane2 + y * w2;
                    const float* phh_y = pred_detail_9 + (2 * det_ch + c) * plane2 + y * w2;
                    for (int32_t x = 0; x < w2; ++x) {
                        float vlh = plh_y[x] * inv_st;
                        float vhl = phl_y[x] * inv_st;
                        float vhh = phh_y[x] * inv_hst;
                        qlh_y[x] += static_cast<int32_t>(vlh + (vlh >= 0.0f ? 0.5f : -0.5f));
                        qhl_y[x] += static_cast<int32_t>(vhl + (vhl >= 0.0f ? 0.5f : -0.5f));
                        qhh_y[x] += static_cast<int32_t>(vhh + (vhh >= 0.0f ? 0.5f : -0.5f));
                    }
                }
            }
        });
    }

    return 0;
}

int32_t rv1_inv_dwt_2level_ycbcr_to_rgb_mt(
    const float* b_hat_12,
    const int32_t* q_detail_9,
    float detail_step,
    int32_t pad_h,
    int32_t pad_w,
    int32_t orig_h,
    int32_t orig_w,
    float* out_rgb_3,
    float* out_half_rgb_3
) {
    return rv1_inv_dwt_2level_v13_mt(
        b_hat_12, const_cast<int32_t*>(q_detail_9), nullptr, detail_step, 1.0f,
        pad_h, pad_w, orig_h, orig_w, out_rgb_3, out_half_rgb_3, nullptr, nullptr, nullptr, 9
    );
}

/*
 * v1.3 Phase-Coherent Full-Res YCbCr Bilinear Warp + 1-Level Forward LeGall 5/3 DWT Detail Predictor.
 * Runs on bg_pool() (4 threads) in L1-cached row strips (ZERO 100 MB warped frame buffer!),
 * eliminating decimated wavelet high-pass phase inversion on panning scenes!
 */
int32_t rv1_predict_detail_from_ycbcr_ref_mt(
    const float* ycbcr_ref_3,
    const float* flow_half_2,
    const uint16_t* flow_half_f16_2,
    int32_t pad_h,
    int32_t pad_w,
    int32_t detail_channels,
    float* out_pred_detail_9
) {
    if (!ycbcr_ref_3 || (!flow_half_2 && !flow_half_f16_2) || !out_pred_detail_9) return -1;
    const int32_t h2 = pad_h / 2;
    const int32_t w2 = pad_w / 2;
    const int32_t plane1 = pad_h * pad_w;
    const int32_t plane2 = h2 * w2;
    const int ch_cnt = (detail_channels == 3) ? 1 : 3;
    const float max_x = static_cast<float>(pad_w - 1);
    const float max_y = static_cast<float>(pad_h - 1);
    const float* fx_half = flow_half_2;
    const float* fy_half = flow_half_2 ? (flow_half_2 + plane2) : nullptr;
    const uint16_t* fx_half16 = flow_half_f16_2;
    const uint16_t* fy_half16 = flow_half_f16_2 ? (flow_half_f16_2 + plane2) : nullptr;
    const int num_threads = 4;

    bg_pool().run(num_threads, [&](int tid) {
        const int32_t yh0 = (h2 * tid) / num_threads;
        const int32_t yh1 = (h2 * (tid + 1)) / num_threads;
        if (yh0 >= yh1) return;

        std::vector<float> row_buf(static_cast<size_t>(ch_cnt) * pad_w);
        std::vector<float> sw0(static_cast<size_t>(ch_cnt) * w2), dw0(static_cast<size_t>(ch_cnt) * w2);
        std::vector<float> sw1(static_cast<size_t>(ch_cnt) * w2), dw1(static_cast<size_t>(ch_cnt) * w2);
        std::vector<float> sw2(static_cast<size_t>(ch_cnt) * w2), dw2(static_cast<size_t>(ch_cnt) * w2);
        std::vector<float> prev_hh(static_cast<size_t>(ch_cnt) * w2, 0.0f);
        std::vector<float> cur_hh(static_cast<size_t>(ch_cnt) * w2);

        const float* ref0 = ycbcr_ref_3;
        const float* ref1 = (ch_cnt == 3) ? (ycbcr_ref_3 + plane1) : nullptr;
        const float* ref2 = (ch_cnt == 3) ? (ycbcr_ref_3 + 2 * plane1) : nullptr;

        auto warp_and_horiz_lift = [&](int32_t y_full, float* s_dst3, float* d_dst3) {
            const int32_t yh = std::min(y_full >> 1, h2 - 1);
            const float* fx_r = fx_half ? (fx_half + yh * w2) : nullptr;
            const float* fy_r = fy_half ? (fy_half + yh * w2) : nullptr;
            const uint16_t* fx_r16 = fx_half16 ? (fx_half16 + yh * w2) : nullptr;
            const uint16_t* fy_r16 = fy_half16 ? (fy_half16 + yh * w2) : nullptr;
            float* rb0 = row_buf.data();
            float* rb1 = (ch_cnt == 3) ? (row_buf.data() + pad_w) : nullptr;
            float* rb2 = (ch_cnt == 3) ? (row_buf.data() + 2 * pad_w) : nullptr;

            const float y_base = static_cast<float>(y_full);
            for (int32_t xh = 0; xh < w2; ++xh) {
                float fvx = fx_r ? fx_r[xh] : 0.0f;
                float fvy = fy_r ? fy_r[xh] : 0.0f;
#if defined(__ARM_NEON) || defined(__clang__)
                if (fx_r16) {
                    __fp16 hx, hy;
                    std::memcpy(&hx, fx_r16 + xh, sizeof(uint16_t));
                    std::memcpy(&hy, fy_r16 + xh, sizeof(uint16_t));
                    fvx = static_cast<float>(hx);
                    fvy = static_cast<float>(hy);
                }
#endif
                const float dfx = 2.0f * fvx;
                const float gy = std::clamp(y_base + 2.0f * fvy, 0.0f, max_y);
                const int32_t y0 = static_cast<int32_t>(gy);
                const int32_t y1 = std::min(y0 + 1, pad_h - 1);
                const float wy = gy - static_cast<float>(y0);
                const float iwy = 1.0f - wy;
                const int32_t r0_off = y0 * pad_w;
                const int32_t r1_off = y1 * pad_w;

                const int32_t xe = 2 * xh;
                {
                    const float gx = std::clamp(static_cast<float>(xe) + dfx, 0.0f, max_x);
                    const int32_t x0 = static_cast<int32_t>(gx);
                    const int32_t x1 = std::min(x0 + 1, pad_w - 1);
                    const float wx = gx - static_cast<float>(x0);
                    const float iwx = 1.0f - wx;
                    const float w00 = iwx * iwy, w01 = wx * iwy, w10 = iwx * wy, w11 = wx * wy;
                    const int32_t o00 = r0_off + x0, o01 = r0_off + x1;
                    const int32_t o10 = r1_off + x0, o11 = r1_off + x1;
                    rb0[xe] = ref0[o00] * w00 + ref0[o01] * w01 + ref0[o10] * w10 + ref0[o11] * w11;
                    if (ch_cnt == 3) {
                        rb1[xe] = ref1[o00] * w00 + ref1[o01] * w01 + ref1[o10] * w10 + ref1[o11] * w11;
                        rb2[xe] = ref2[o00] * w00 + ref2[o01] * w01 + ref2[o10] * w10 + ref2[o11] * w11;
                    }
                }
                const int32_t xo = xe + 1;
                {
                    const float gx = std::clamp(static_cast<float>(xo) + dfx, 0.0f, max_x);
                    const int32_t x0 = static_cast<int32_t>(gx);
                    const int32_t x1 = std::min(x0 + 1, pad_w - 1);
                    const float wx = gx - static_cast<float>(x0);
                    const float iwx = 1.0f - wx;
                    const float w00 = iwx * iwy, w01 = wx * iwy, w10 = iwx * wy, w11 = wx * wy;
                    const int32_t o00 = r0_off + x0, o01 = r0_off + x1;
                    const int32_t o10 = r1_off + x0, o11 = r1_off + x1;
                    rb0[xo] = ref0[o00] * w00 + ref0[o01] * w01 + ref0[o10] * w10 + ref0[o11] * w11;
                    if (ch_cnt == 3) {
                        rb1[xo] = ref1[o00] * w00 + ref1[o01] * w01 + ref1[o10] * w10 + ref1[o11] * w11;
                        rb2[xo] = ref2[o00] * w00 + ref2[o01] * w01 + ref2[o10] * w10 + ref2[o11] * w11;
                    }
                }
            }
            for (int c = 0; c < ch_cnt; ++c) {
                const float* __restrict__ rb = row_buf.data() + c * pad_w;
                float* __restrict__ s_dst = s_dst3 + c * w2;
                float* __restrict__ d_dst = d_dst3 + c * w2;
                for (int32_t x = 0; x < w2 - 1; ++x) {
                    d_dst[x] = rb[2 * x + 1] - 0.5f * (rb[2 * x] + rb[2 * (x + 1)]);
                }
                d_dst[w2 - 1] = rb[2 * (w2 - 1) + 1] - rb[2 * (w2 - 1)];
                s_dst[0] = rb[0] + 0.5f * d_dst[0];
                for (int32_t x = 1; x < w2; ++x) {
                    s_dst[x] = rb[2 * x] + 0.25f * (d_dst[x] + d_dst[x - 1]);
                }
            }
        };

        int32_t yh_start = (yh0 > 0) ? (yh0 - 1) : 0;
        warp_and_horiz_lift(2 * yh_start, sw0.data(), dw0.data());

        for (int32_t yh = yh_start; yh < yh1; ++yh) {
            warp_and_horiz_lift(2 * yh + 1, sw1.data(), dw1.data());
            int32_t yhn = (yh + 1 < h2) ? (yh + 1) : (h2 - 1);
            warp_and_horiz_lift(2 * yhn, sw2.data(), dw2.data());

            for (int c = 0; c < ch_cnt; ++c) {
                float* __restrict__ chh = cur_hh.data() + c * w2;
                const float* __restrict__ d0 = dw0.data() + c * w2;
                const float* __restrict__ d1 = dw1.data() + c * w2;
                const float* __restrict__ d2 = dw2.data() + c * w2;
                for (int32_t x = 0; x < w2; ++x) {
                    chh[x] = d1[x] - 0.5f * (d0[x] + d2[x]);
                }
            }
            if (yh == 0) {
                std::memcpy(prev_hh.data(), cur_hh.data(), static_cast<size_t>(ch_cnt * w2) * sizeof(float));
            }
            if (yh >= yh0) {
                for (int c = 0; c < ch_cnt; ++c) {
                    float* __restrict__ lh_r = out_pred_detail_9 + (0 * ch_cnt + c) * plane2 + yh * w2;
                    float* __restrict__ hl_r = out_pred_detail_9 + (1 * ch_cnt + c) * plane2 + yh * w2;
                    float* __restrict__ hh_r = out_pred_detail_9 + (2 * ch_cnt + c) * plane2 + yh * w2;
                    const float* __restrict__ s0 = sw0.data() + c * w2;
                    const float* __restrict__ s1 = sw1.data() + c * w2;
                    const float* __restrict__ s2 = sw2.data() + c * w2;
                    const float* __restrict__ d0 = dw0.data() + c * w2;
                    const float* __restrict__ chh = cur_hh.data() + c * w2;
                    const float* __restrict__ phh = prev_hh.data() + c * w2;
                    for (int32_t x = 0; x < w2; ++x) {
                        lh_r[x] = s1[x] - 0.5f * (s0[x] + s2[x]);
                        hh_r[x] = chh[x];
                        hl_r[x] = d0[x] + 0.25f * (chh[x] + phh[x]);
                    }
                }
            }
            prev_hh.swap(cur_hh);
            sw0.swap(sw2);
            dw0.swap(dw2);
        }
    });
    return 0;
}

// =====================================================================
// v1.4 8x8 ZERO-TILE BITMAP + ORIENTATION-AWARE 4-CONTEXT 14-BIT rANS
// =====================================================================
namespace {

inline uint64_t tile_sign_mask64(const uint8_t* key32, uint64_t frame_nonce, int32_t c, int32_t ty0, int32_t tx0) {
    uint8_t msg[66];
    std::memcpy(msg, key32, 32);
    std::memcpy(msg + 32, "|RV1_TILE_V16|", 14);
    for (int b = 0; b < 8; ++b) msg[46 + b] = static_cast<uint8_t>((frame_nonce >> (8 * b)) & 0xFFu);
    uint32_t uc = static_cast<uint32_t>(c);
    uint32_t uty = static_cast<uint32_t>(ty0);
    uint32_t utx = static_cast<uint32_t>(tx0);
    for (int b = 0; b < 4; ++b) {
        msg[54 + b] = static_cast<uint8_t>((uc >> (8 * b)) & 0xFFu);
        msg[58 + b] = static_cast<uint8_t>((uty >> (8 * b)) & 0xFFu);
        msg[62 + b] = static_cast<uint8_t>((utx >> (8 * b)) & 0xFFu);
    }
    Shake256Sponge sp;
    sp.init_and_absorb_short(msg, sizeof(msg));
    return sp.next_u64();
}

static void encode_empirical_14bit_stream(
    const int32_t* syms,
    int32_t count,
    bool is_binary,
    bool sign_symmetric,
    std::vector<uint8_t>& out
) {
    uint32_t n_u32 = static_cast<uint32_t>(count);
    auto append_bytes = [&](const void* ptr, size_t sz) {
        const uint8_t* b = static_cast<const uint8_t*>(ptr);
        out.insert(out.end(), b, b + sz);
    };
    append_bytes(&n_u32, 4);
    if (count <= 0) return;

    std::vector<uint8_t> tokens(static_cast<size_t>(count));
    std::vector<uint8_t> esc_buf;
    uint32_t hist[256] = {0};

    if (is_binary) {
        for (int32_t i = 0; i < count; ++i) {
            uint8_t t = (syms[i] != 0) ? 1u : 0u;
            tokens[static_cast<size_t>(i)] = t;
            hist[t]++;
        }
    } else {
        for (int32_t i = 0; i < count; ++i) {
            int32_t v = syms[i];
            if (v >= -126 && v <= 126) {
                uint8_t t = static_cast<uint8_t>(v + 127);
                tokens[static_cast<size_t>(i)] = t;
                hist[t]++;
            } else {
                tokens[static_cast<size_t>(i)] = 254u;
                hist[254u]++;
                write_sym_nonzero_varint(esc_buf, v);
            }
        }
    }

    double weights[256] = {0.0};
    double sum_w = 0.0;
    uint32_t used_syms = 0;
    if (!is_binary && sign_symmetric) {
        if (hist[127] > 0) { weights[127] = static_cast<double>(hist[127]); sum_w += weights[127]; used_syms++; }
        if (hist[254] > 0) { weights[254] = static_cast<double>(hist[254]); sum_w += weights[254]; used_syms++; }
        for (int m = 1; m <= 126; ++m) {
            uint32_t hm = hist[127 - m] + hist[127 + m];
            if (hm > 0) {
                double half_h = 0.5 * static_cast<double>(hm);
                weights[127 - m] = half_h;
                weights[127 + m] = half_h;
                sum_w += static_cast<double>(hm);
                used_syms += 2;
            }
        }
    } else {
        for (int s = 0; s < 256; ++s) {
            if (hist[s] > 0) {
                weights[s] = static_cast<double>(hist[s]);
                sum_w += weights[s];
                used_syms++;
            }
        }
    }

    uint16_t freq[256] = {0};
    uint16_t cum[257] = {0};
    uint32_t total = 0;
    int max_s = is_binary ? 0 : 127;

    if (!is_binary && sign_symmetric) {
        for (int s : {127, 254}) {
            if (weights[s] > 0.0) {
                uint32_t f = static_cast<uint32_t>(std::llround((weights[s] / sum_w) * (RANS_M - used_syms))) + 1u;
                freq[s] = static_cast<uint16_t>(f);
                total += f;
                if (freq[s] > freq[max_s]) max_s = s;
            }
        }
        for (int m = 1; m <= 126; ++m) {
            if (weights[127 + m] > 0.0) {
                uint32_t f = static_cast<uint32_t>(std::llround((weights[127 + m] / sum_w) * (RANS_M - used_syms))) + 1u;
                freq[127 - m] = static_cast<uint16_t>(f);
                freq[127 + m] = static_cast<uint16_t>(f);
                total += 2u * f;
                if (freq[127 + m] > freq[max_s]) max_s = 127 + m;
            }
        }
        // Adjust total to RANS_M while preserving exact freq[127 - m] == freq[127 + m]!
        while (total > RANS_M) {
            uint32_t diff = total - RANS_M;
            if ((diff & 1u) && freq[127] > 1) { freq[127]--; total--; continue; }
            if ((diff & 1u) && freq[254] > 1) { freq[254]--; total--; continue; }
            bool changed = false;
            if (diff >= 2) {
                int best_m = 0;
                for (int m = 1; m <= 126; ++m) {
                    if (freq[127 + m] > 1 && (best_m == 0 || freq[127 + m] > freq[127 + best_m])) best_m = m;
                }
                if (best_m > 0) {
                    freq[127 - best_m]--; freq[127 + best_m]--; total -= 2; changed = true;
                }
            }
            if (!changed) {
                if (freq[127] > 1) { freq[127]--; total--; }
                else if (freq[254] > 1) { freq[254]--; total--; }
                else break;
            }
        }
        while (total < RANS_M) {
            uint32_t diff = RANS_M - total;
            if (freq[127] > 0) { freq[127] += static_cast<uint16_t>(diff); total += diff; }
            else if ((diff & 1u) && freq[254] > 0) { freq[254]++; total++; }
            else if (diff >= 2) {
                for (int m = 1; m <= 126; ++m) {
                    if (freq[127 + m] > 0) { freq[127 - m]++; freq[127 + m]++; total += 2; break; }
                }
            } else {
                freq[127]++; total++;
            }
        }
    } else {
        for (int s = 0; s < 256; ++s) {
            if (weights[s] > 0.0) {
                uint32_t f = static_cast<uint32_t>(std::llround((weights[s] / sum_w) * (RANS_M - used_syms))) + 1u;
                freq[s] = static_cast<uint16_t>(f);
                total += f;
                if (freq[s] > freq[max_s]) max_s = s;
            }
        }
        while (total > RANS_M) {
            if (freq[max_s] > 1) { freq[max_s]--; total--; }
            else {
                for (int s = 0; s < 256 && total > RANS_M; ++s) if (freq[s] > 1) { freq[s]--; total--; }
            }
        }
        while (total < RANS_M) { freq[max_s]++; total++; }
    }

    uint16_t c = 0;
    uint16_t nz_bins = 0;
    for (int s = 0; s < 256; ++s) {
        cum[s] = c;
        c += freq[s];
        if (freq[s] > 0) nz_bins++;
    }
    cum[256] = c;

    std::vector<uint8_t> rans_rev;
    rans_rev.reserve(tokens.size() + 16);
    uint32_t state = RANS_L;
    for (int32_t k = count - 1; k >= 0; --k) {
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

    append_bytes(&nz_bins, 2);
    for (int s = 0; s < 256; ++s) {
        if (freq[s] > 0) {
            out.push_back(static_cast<uint8_t>(s));
            append_bytes(&freq[s], 2);
        }
    }
    uint32_t esc_len = static_cast<uint32_t>(esc_buf.size());
    append_bytes(&esc_len, 4);
    if (!esc_buf.empty()) append_bytes(esc_buf.data(), esc_buf.size());

    uint8_t st_be[4] = {
        static_cast<uint8_t>((state >> 24) & 0xFFu),
        static_cast<uint8_t>((state >> 16) & 0xFFu),
        static_cast<uint8_t>((state >> 8) & 0xFFu),
        static_cast<uint8_t>(state & 0xFFu),
    };
    append_bytes(st_be, 4);
    uint32_t rlen = static_cast<uint32_t>(rans_rev.size());
    append_bytes(&rlen, 4);
    for (int32_t k = static_cast<int32_t>(rans_rev.size()) - 1; k >= 0; --k) {
        out.push_back(rans_rev[static_cast<size_t>(k)]);
    }
}

static int32_t decode_empirical_14bit_stream(
    const uint8_t*& p,
    const uint8_t* end,
    bool is_binary,
    std::vector<int32_t>& out_syms
) {
    if (p + 4 > end) return -1;
    uint32_t count = 0;
    std::memcpy(&count, p, 4); p += 4;
    out_syms.resize(count);
    if (count == 0) return 0;

    if (p + 2 > end) return -1;
    uint16_t nz_bins = 0;
    std::memcpy(&nz_bins, p, 2); p += 2;
    if (p + nz_bins * 3 + 12 > end) return -1;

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
    if (p + esc_len + 8 > end) return -1;
    const uint8_t* esc_ptr = p;
    const uint8_t* esc_end = p + esc_len;
    p += esc_len;

    uint32_t state = (static_cast<uint32_t>(p[0]) << 24) |
                     (static_cast<uint32_t>(p[1]) << 16) |
                     (static_cast<uint32_t>(p[2]) << 8) |
                     static_cast<uint32_t>(p[3]);
    p += 4;
    uint32_t rlen = 0;
    std::memcpy(&rlen, p, 4); p += 4;
    if (p + rlen > end) return -1;
    const uint8_t* rp = p;
    const uint8_t* rend = p + rlen;
    p += rlen;

    for (uint32_t i = 0; i < count; ++i) {
        uint32_t cf = state & (RANS_M - 1u);
        uint8_t sym = lut[cf];
        uint32_t f = freq[sym];
        uint32_t cs = cum[sym];
        state = f * (state >> RANS_SCALE_BITS) + (cf - cs);
        while (state < RANS_L && rp < rend) {
            state = (state << 8) | static_cast<uint32_t>(*rp++);
        }
        if (is_binary) {
            out_syms[i] = (sym != 0) ? 1 : 0;
        } else if (sym < 254u) {
            out_syms[i] = static_cast<int32_t>(sym) - 127;
        } else {
            out_syms[i] = (esc_ptr < esc_end) ? read_sym_nonzero_varint(esc_ptr, esc_end) : 1;
        }
    }
    return 0;
}

} // namespace

int32_t rv1_rans_encode_detail_2d_mt(
    const int32_t* symbols_chw,
    int32_t C,
    int32_t H,
    int32_t W,
    int32_t num_stripes,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    uint8_t* out_buf,
    int32_t out_capacity
) {
    if ((H & 7) != 0 || (W & 7) != 0 || C < 1 || C > 16) return -1;
    const int32_t th = H / 8;
    const int32_t tw = W / 8;
    const int32_t total_trows = C * th;
    if (num_stripes < 1) num_stripes = 1;
    if (num_stripes > 8) num_stripes = 8;
    if (num_stripes > total_trows) num_stripes = total_trows;

    std::vector<std::vector<uint8_t>> chunks(static_cast<size_t>(num_stripes));
    const int32_t plane = H * W;

    bg_pool().run(num_stripes, [&](int s) {
        const int32_t tr0 = (total_trows * s) / num_stripes;
        const int32_t tr1 = (total_trows * (s + 1)) / num_stripes;
        std::vector<int32_t> tflags(static_cast<size_t>((tr1 - tr0) * tw), 0);
        std::vector<int32_t> buckets[4];
        for (int k = 0; k < 4; ++k) buckets[k].reserve(static_cast<size_t>((tr1 - tr0) * W * 2));

        for (int32_t tr = tr0; tr < tr1; ++tr) {
            const int32_t c = tr / th;
            const int32_t ty0 = (tr % th) * 8;
            const int32_t band_tr_first = std::max(tr0, c * th);
            const int32_t band_y_min = (band_tr_first - c * th) * 8;
            const int32_t* band = symbols_chw + c * plane;
            const int32_t wl = (c % 3 == 0) ? 2 : 1;
            const int32_t wt = (c % 3 == 1) ? 2 : 1;

            for (int32_t tx = 0; tx < tw; ++tx) {
                const int32_t tx0 = tx * 8;
                bool any_nz = false;
                for (int dy = 0; dy < 8 && !any_nz; ++dy) {
                    const int32_t* rptr = band + (ty0 + dy) * W + tx0;
                    for (int dx = 0; dx < 8; ++dx) {
                        if (rptr[dx] != 0) { any_nz = true; break; }
                    }
                }
                const int32_t tidx = (tr - tr0) * tw + tx;
                if (!any_nz) {
                    tflags[static_cast<size_t>(tidx)] = 0;
                    continue;
                }
                tflags[static_cast<size_t>(tidx)] = 1;
                const uint64_t tmask = sign_key32 ? tile_sign_mask64(sign_key32, frame_nonce, c, ty0, tx0) : 0ULL;

                for (int dy = 0; dy < 8; ++dy) {
                    const int32_t y = ty0 + dy;
                    for (int dx = 0; dx < 8; ++dx) {
                        const int32_t x = tx0 + dx;
                        const int32_t l  = (x > 0) ? std::abs(band[y * W + (x - 1)]) : 0;
                        const int32_t t  = (y > band_y_min) ? std::abs(band[(y - 1) * W + x]) : 0;
                        const int32_t tl = (x > 0 && y > band_y_min) ? std::abs(band[(y - 1) * W + (x - 1)]) : 0;
                        const int32_t e = wl * l + wt * t + tl;
                        const int ctx = (e == 0) ? 0 : (e <= 2 ? 1 : (e <= 5 ? 2 : 3));
                        int32_t v = band[y * W + x];
                        int32_t m = -static_cast<int32_t>((tmask >> (dy * 8 + dx)) & 1ULL);
                        v = (v ^ m) - m;
                        buckets[ctx].push_back(v);
                    }
                }
            }
        }

        std::vector<uint8_t>& out_s = chunks[static_cast<size_t>(s)];
        out_s.reserve(4096);
        encode_empirical_14bit_stream(tflags.data(), static_cast<int32_t>(tflags.size()), true, false, out_s);
        for (int k = 0; k < 4; ++k) {
            encode_empirical_14bit_stream(buckets[k].data(), static_cast<int32_t>(buckets[k].size()), false, true, out_s);
        }
    });

    int32_t total = 3 + 4 * num_stripes;
    for (int s = 0; s < num_stripes; ++s) {
        total += static_cast<int32_t>(chunks[static_cast<size_t>(s)].size());
    }
    if (total > out_capacity) return -1;

    uint8_t* p = out_buf;
    *p++ = 0xD2u;
    *p++ = static_cast<uint8_t>(C);
    *p++ = static_cast<uint8_t>(num_stripes);
    for (int s = 0; s < num_stripes; ++s) {
        uint32_t clen = static_cast<uint32_t>(chunks[static_cast<size_t>(s)].size());
        std::memcpy(p, &clen, 4); p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        if (!chunks[static_cast<size_t>(s)].empty()) {
            std::memcpy(p, chunks[static_cast<size_t>(s)].data(), chunks[static_cast<size_t>(s)].size());
            p += chunks[static_cast<size_t>(s)].size();
        }
    }
    return total;
}

int32_t rv1_rans_decode_detail_2d_mt(
    const uint8_t* in_buf,
    int32_t in_len,
    int32_t C,
    int32_t H,
    int32_t W,
    const uint8_t* sign_key32,
    uint64_t frame_nonce,
    const int32_t* add_ref_or_null,
    int32_t* out_symbols_chw
) {
    if (in_len < 7 || in_buf[0] != 0xD2u) return -1;
    int32_t wire_C = static_cast<int32_t>(in_buf[1]);
    int32_t num_stripes = static_cast<int32_t>(in_buf[2]);
    if (wire_C != C || (H & 7) != 0 || (W & 7) != 0 || num_stripes < 1 || num_stripes > 8) return -1;
    if (in_len < 3 + 4 * num_stripes) return -1;

    std::vector<uint32_t> clens(static_cast<size_t>(num_stripes));
    std::vector<const uint8_t*> ptrs(static_cast<size_t>(num_stripes));
    const uint8_t* p = in_buf + 3;
    for (int s = 0; s < num_stripes; ++s) {
        std::memcpy(&clens[static_cast<size_t>(s)], p, 4); p += 4;
    }
    for (int s = 0; s < num_stripes; ++s) {
        ptrs[static_cast<size_t>(s)] = p;
        p += clens[static_cast<size_t>(s)];
    }
    if (p > in_buf + in_len) return -1;

    const int32_t th = H / 8;
    const int32_t tw = W / 8;
    const int32_t total_trows = C * th;
    const int32_t plane = H * W;
    std::vector<int32_t> rcs(static_cast<size_t>(num_stripes), 0);

    bg_pool().run(num_stripes, [&](int s) {
        const int32_t tr0 = (total_trows * s) / num_stripes;
        const int32_t tr1 = (total_trows * (s + 1)) / num_stripes;
        const uint8_t* sp = ptrs[static_cast<size_t>(s)];
        const uint8_t* send = sp + clens[static_cast<size_t>(s)];

        std::vector<int32_t> tflags;
        std::vector<int32_t> buckets[4];
        if (decode_empirical_14bit_stream(sp, send, true, tflags) != 0) { rcs[static_cast<size_t>(s)] = -1; return; }
        if (static_cast<int32_t>(tflags.size()) != (tr1 - tr0) * tw) { rcs[static_cast<size_t>(s)] = -1; return; }
        for (int k = 0; k < 4; ++k) {
            if (decode_empirical_14bit_stream(sp, send, false, buckets[k]) != 0) { rcs[static_cast<size_t>(s)] = -1; return; }
        }

        size_t bpos[4] = {0, 0, 0, 0};
        for (int32_t tr = tr0; tr < tr1; ++tr) {
            const int32_t c = tr / th;
            const int32_t ty0 = (tr % th) * 8;
            const int32_t band_tr_first = std::max(tr0, c * th);
            const int32_t band_y_min = (band_tr_first - c * th) * 8;
            int32_t* band = out_symbols_chw + c * plane;
            const int32_t* ref_band = add_ref_or_null ? (add_ref_or_null + c * plane) : nullptr;
            const int32_t wl = (c % 3 == 0) ? 2 : 1;
            const int32_t wt = (c % 3 == 1) ? 2 : 1;

            // Note: when add_ref_or_null != nullptr, causal context was computed on the RESIDUAL (before adding ref!),
            // so we keep an 8-row local residual buffer `res_rows[8 * W]` for causal neighbor lookups!
            std::vector<int32_t> prev_res_row;
            int32_t* cur_band = band;
            for (int32_t tx = 0; tx < tw; ++tx) {
                const int32_t tx0 = tx * 8;
                const int32_t tidx = (tr - tr0) * tw + tx;
                if (tflags[static_cast<size_t>(tidx)] == 0) {
                    for (int dy = 0; dy < 8; ++dy) {
                        std::memset(cur_band + (ty0 + dy) * W + tx0, 0, 8 * sizeof(int32_t));
                    }
                    continue;
                }
                const uint64_t tmask = sign_key32 ? tile_sign_mask64(sign_key32, frame_nonce, c, ty0, tx0) : 0ULL;
                for (int dy = 0; dy < 8; ++dy) {
                    const int32_t y = ty0 + dy;
                    for (int dx = 0; dx < 8; ++dx) {
                        const int32_t x = tx0 + dx;
                        const int32_t l  = (x > 0) ? std::abs(cur_band[y * W + (x - 1)]) : 0;
                        const int32_t t  = (y > band_y_min) ? std::abs(cur_band[(y - 1) * W + x]) : 0;
                        const int32_t tl = (x > 0 && y > band_y_min) ? std::abs(cur_band[(y - 1) * W + (x - 1)]) : 0;
                        const int32_t e = wl * l + wt * t + tl;
                        const int ctx = (e == 0) ? 0 : (e <= 2 ? 1 : (e <= 5 ? 2 : 3));
                        if (bpos[ctx] >= buckets[ctx].size()) { rcs[static_cast<size_t>(s)] = -1; return; }
                        int32_t v = buckets[ctx][bpos[ctx]++];
                        int32_t m = -static_cast<int32_t>((tmask >> (dy * 8 + dx)) & 1ULL);
                        v = (v ^ m) - m;
                        cur_band[y * W + x] = v;
                    }
                }
            }
            // Add reference row-strip AFTER all tiles in tile-row `tr` have finished residual causal context!
            // Wait: tile-row `tr + 1` reads `y - 1` (row `ty0 + 7` of `tr`), so we add `ref_band` AFTER the entire stripe `tr0..tr1` finishes!
            (void)ref_band;
        }

        if (add_ref_or_null) {
            for (int32_t tr = tr0; tr < tr1; ++tr) {
                const int32_t c = tr / th;
                const int32_t ty0 = (tr % th) * 8;
                int32_t* dst_r = out_symbols_chw + c * plane + ty0 * W;
                const int32_t* ref_r = add_ref_or_null + c * plane + ty0 * W;
                for (int32_t i = 0; i < 8 * W; ++i) dst_r[i] += ref_r[i];
            }
        }
    });

    for (int32_t rc : rcs) if (rc != 0) return -1;
    return 0;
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
