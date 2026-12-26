// Accuracy and lane-coverage unit test for L2Space and x86 SIMD L2Sqr kernels
// across dimensions 1..=1536, remainder lengths 0..63, and edge cases.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "hnswlib/hnswlib.h"

namespace {

static uint64_t splitmix64(uint64_t &state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t &state) {
    uint32_t r = static_cast<uint32_t>(splitmix64(state) >> 40);
    return (static_cast<float>(r) * (1.0f / 16777216.0f)) * 2.0f - 1.0f;
}

static double exact_l2sqr_f64(const float *a, const float *b, size_t n) {
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        sum += d * d;
    }
    return sum;
}

static bool is_finite_f32(float x) {
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    return (bits & 0x7f800000U) != 0x7f800000U;
}

static void check_close(const char *tag, size_t dim, float got, double ref, double tol_rel) {
    if (!is_finite_f32(got)) {
        std::fprintf(stderr, "FAIL [%s] dim=%zu: non-finite result %g (ref=%g)\n", tag, dim, got, ref);
        std::abort();
    }
    double diff = std::fabs(static_cast<double>(got) - ref);
    double bound = tol_rel * std::fabs(ref) + 1e-6;
    if (diff > bound) {
        std::fprintf(stderr, "FAIL [%s] dim=%zu: got=%.9g ref=%.9g diff=%.3e bound=%.3e\n",
                     tag, dim, got, ref, diff, bound);
        std::abort();
    }
}

static void check_all_simd16_kernels(const float *a, const float *b, size_t dim, double ref, double tol_rel) {
    size_t qty16 = (dim >> 4) << 4;
    if (qty16 != dim) {
        return;
    }
    check_close("L2Sqr", dim, hnswlib::L2Sqr(a, b, &dim), ref, tol_rel);
#if defined(USE_SSE)
    check_close("L2SqrSIMD16ExtSSE", dim, hnswlib::L2SqrSIMD16ExtSSE(a, b, &dim), ref, tol_rel);
#endif
#if defined(HNSWLIB_AVX_FUNCS)
    if (AVXCapable()) {
        check_close("L2SqrSIMD16ExtAVX", dim, hnswlib::L2SqrSIMD16ExtAVX(a, b, &dim), ref, tol_rel);
    }
#endif
#if defined(HNSWLIB_AVX512_FUNCS)
    if (AVX512Capable()) {
        check_close("L2SqrSIMD16ExtAVX512", dim, hnswlib::L2SqrSIMD16ExtAVX512(a, b, &dim), ref, tol_rel);
    }
#endif
}

static void test_all_dimensions() {
    uint64_t rng = 0xa5a55a5a01234567ULL;
    // Exhaustively test every dimension 1..=1536 (covers every remainder 0..63
    // and every L2Space dispatch branch), using unaligned +1..+3 offsets.
    for (size_t dim = 1; dim <= 1536; ++dim) {
        size_t offset = (dim % 3) + 1;
        std::vector<float> a_buf(dim + 4, 0.0f);
        std::vector<float> b_buf(dim + 4, 0.0f);
        float *a = a_buf.data() + offset;
        float *b = b_buf.data() + offset;
        for (size_t i = 0; i < dim; ++i) {
            a[i] = rand_f32(rng);
            b[i] = rand_f32(rng);
        }

        double ref = exact_l2sqr_f64(a, b, dim);
        hnswlib::L2Space space(dim);
        hnswlib::DISTFUNC<float> fn = space.get_dist_func();
        float got = fn(a, b, space.get_dist_func_param());
        check_close("L2Space", dim, got, ref, 2e-6);

        if (dim % 16 == 0) {
            check_all_simd16_kernels(a, b, dim, ref, 2e-6);
        }
    }
}

static void test_single_lane_impulses() {
    // Verify every single lane and accumulator offset (0..dim-1) contributes
    // with exact weight 1.0^2 = 1.0 and 2.5^2 = 6.25 across 16/32/48/64/80/128.
    const size_t dims[] = {16, 32, 48, 64, 80, 128};
    for (size_t k = 0; k < sizeof(dims) / sizeof(dims[0]); ++k) {
        size_t dim = dims[k];
        std::vector<float> a(dim, 0.0f);
        std::vector<float> b(dim, 0.0f);
        hnswlib::L2Space space(dim);
        hnswlib::DISTFUNC<float> fn = space.get_dist_func();

        for (size_t idx = 0; idx < dim; ++idx) {
            a[idx] = 2.5f;
            b[idx] = 0.0f;
            const double expected = 6.25;
            check_close("impulse-L2Space", dim, fn(a.data(), b.data(), space.get_dist_func_param()), expected, 0.0);
            check_all_simd16_kernels(a.data(), b.data(), dim, expected, 0.0);
            a[idx] = 0.0f;
        }
    }
}

static void test_edge_cases() {
    const size_t dims[] = {1, 3, 4, 7, 15, 16, 17, 31, 32, 48, 63, 64, 65, 127, 128, 384, 768, 1536};
    for (size_t k = 0; k < sizeof(dims) / sizeof(dims[0]); ++k) {
        size_t dim = dims[k];
        hnswlib::L2Space space(dim);
        hnswlib::DISTFUNC<float> fn = space.get_dist_func();

        // Zero vectors
        std::vector<float> z(dim, 0.0f);
        check_close("zero", dim, fn(z.data(), z.data(), space.get_dist_func_param()), 0.0, 0.0);
        if (dim % 16 == 0) check_all_simd16_kernels(z.data(), z.data(), dim, 0.0, 0.0);

        // Identical non-zero vectors (exact cancellation in diff)
        std::vector<float> v(dim);
        std::vector<float> neg_v(dim);
        for (size_t i = 0; i < dim; ++i) {
            v[i] = (i & 1) ? -3.25f : 3.25f;
            neg_v[i] = -v[i];
        }
        check_close("identical", dim, fn(v.data(), v.data(), space.get_dist_func_param()), 0.0, 0.0);
        if (dim % 16 == 0) check_all_simd16_kernels(v.data(), v.data(), dim, 0.0, 0.0);

        // Opposite sign vectors: (6.5)^2 * dim = 42.25 * dim (exact in binary32)
        double opp_ref = 42.25 * static_cast<double>(dim);
        check_close("opposite", dim, fn(v.data(), neg_v.data(), space.get_dist_func_param()), opp_ref, 0.0);
        if (dim % 16 == 0) check_all_simd16_kernels(v.data(), neg_v.data(), dim, opp_ref, 0.0);

        // Near-cancellation: a = base + eps, b = base
        std::vector<float> c1(dim, 1024.0f);
        std::vector<float> c2(dim, 1024.0f);
        for (size_t i = 0; i < dim; ++i) {
            c1[i] += ((i & 1) ? 0.125f : -0.125f);
        }
        double cancel_ref = 0.015625 * static_cast<double>(dim);
        check_close("near-cancel", dim, fn(c1.data(), c2.data(), space.get_dist_func_param()), cancel_ref, 0.0);
        if (dim % 16 == 0) check_all_simd16_kernels(c1.data(), c2.data(), dim, cancel_ref, 0.0);
    }
}

}  // namespace

int main() {
    test_all_dimensions();
    test_single_lane_impulses();
    test_edge_cases();
    std::printf("l2_space_simd_test: PASS (dims 1..1536, impulses, zero/identical/cancellation)\n");
    return 0;
}
