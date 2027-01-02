#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "../../hnswlib/hnswlib.h"

namespace {

struct SplitMix32 {
    uint64_t state;
    explicit SplitMix32(uint64_t seed) : state(seed) {}
    uint32_t next_u32() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return static_cast<uint32_t>((z ^ (z >> 31)) & 0xffffffffULL);
    }
    float next_f32() {
        return static_cast<float>(next_u32() & 0x00ffffffU) * (2.0f / 16777216.0f) - 1.0f;
    }
};

double reference_l2sqr_double(const float *a, const float *b, size_t dim) {
    double acc = 0.0;
    for (size_t i = 0; i < dim; ++i) {
        double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        acc += d * d;
    }
    return acc;
}

bool is_finite_f32(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return (bits & 0x7f800000u) != 0x7f800000u;
}

void check_true(bool cond, const char *msg, size_t dim) {
    if (!cond) {
        std::fprintf(stderr, "FAIL (dim=%zu, simd=%s): %s\n", dim, hnswlib::simd_name(), msg);
        std::exit(1);
    }
}

void test_all_dims_and_alignment() {
    const size_t max_dim = 1536;
    SplitMix32 rng(0x20270102abcdef01ULL);
    std::vector<float> a(max_dim + 4), b(max_dim + 4);
    for (size_t i = 0; i < a.size(); ++i) {
        a[i] = rng.next_f32();
        b[i] = rng.next_f32();
    }

    for (size_t d = 1; d <= max_dim; ++d) {
        hnswlib::L2Space space(d);
        hnswlib::DISTFUNC<float> fn = space.get_dist_func();
        void *param = space.get_dist_func_param();

        size_t off = d & 3u;
        const float *pa = a.data() + off;
        const float *pb = b.data() + off;

        float got = fn(pa, pb, param);
        float sym = fn(pb, pa, param);
        float self = fn(pa, pa, param);
        double ref = reference_l2sqr_double(pa, pb, d);

        check_true(is_finite_f32(got) && got >= 0.0f, "non-finite or negative distance", d);
        check_true(self == 0.0f, "non-zero self distance", d);
        check_true(got == sym, "asymmetric L2 distance", d);

        double tol = 2.0e-5 * (1.0 + ref);
        check_true(std::fabs(static_cast<double>(got) - ref) <= tol,
                   "distance deviates from double reference", d);

        // Also check MultiVectorL2Space dispatch on representative sizes
        if (d <= 68 || d == 100 || d == 128 || d == 300 || d == 301 || d == 768) {
            hnswlib::MultiVectorL2Space<uint64_t> mv_space(d);
            float mv_got = mv_space.get_dist_func()(pa, pb, mv_space.get_dist_func_param());
            check_true(mv_got == got, "MultiVectorL2Space mismatch vs L2Space", d);
        }
    }
}

void test_single_lane_impulses() {
    // Exercises every accumulator, unroll boundary, 16-float tail, 4-float tail, and scalar tail.
    const size_t dims[] = {1, 2, 3, 4, 5, 7, 8, 12, 15, 16, 17, 19, 20, 24, 31, 32, 33,
                           48, 63, 64, 65, 80, 95, 100, 127, 128, 129, 300, 301};
    for (size_t idx = 0; idx < sizeof(dims) / sizeof(dims[0]); ++idx) {
        size_t d = dims[idx];
        hnswlib::L2Space space(d);
        hnswlib::DISTFUNC<float> fn = space.get_dist_func();
        void *param = space.get_dist_func_param();

        std::vector<float> a(d, 0.0f), b(d, 0.0f);
        check_true(fn(a.data(), b.data(), param) == 0.0f, "zero vectors not 0", d);

        for (size_t lane = 0; lane < d; ++lane) {
            a[lane] = 3.0f;
            b[lane] = -1.0f;
            float got = fn(a.data(), b.data(), param);
            check_true(got == 16.0f, "single-lane impulse failed", d);
            a[lane] = 0.0f;
            b[lane] = 0.0f;
        }
    }
}

void test_near_cancellation_and_zero_dim() {
    // Near-cancellation values where (a - b) is exact power-of-two fraction
    const size_t dims[] = {16, 32, 64, 100, 128, 300, 768};
    for (size_t idx = 0; idx < sizeof(dims) / sizeof(dims[0]); ++idx) {
        size_t d = dims[idx];
        std::vector<float> a(d, 1024.0f);
        std::vector<float> b(d, 1024.0f + 0.125f);
        hnswlib::L2Space space(d);
        float got = space.get_dist_func()(a.data(), b.data(), space.get_dist_func_param());
        double expected = static_cast<double>(d) * (0.125 * 0.125);
        check_true(std::fabs(static_cast<double>(got) - expected) <= 1e-5 * expected,
                   "near-cancellation check failed", d);
    }

    // Zero-dimension edge case (qty == 0)
    size_t zero = 0;
    float dummy = 1.0f;
    hnswlib::L2Space space0(0);
    check_true(space0.get_dist_func()(&dummy, &dummy, &zero) == 0.0f, "zero-dim non-zero", 0);
}

#if defined(__linux__)
void test_page_boundary_reads() {
    long ps = sysconf(_SC_PAGESIZE);
    if (ps <= 0) return;
    size_t page_size = static_cast<size_t>(ps);
    char *m1 = static_cast<char *>(mmap(nullptr, 2 * page_size, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    char *m2 = static_cast<char *>(mmap(nullptr, 2 * page_size, PROT_READ | PROT_WRITE,
                                        MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    check_true(m1 != MAP_FAILED && m2 != MAP_FAILED, "mmap failed", 0);
    check_true(mprotect(m1 + page_size, page_size, PROT_NONE) == 0 &&
               mprotect(m2 + page_size, page_size, PROT_NONE) == 0, "mprotect failed", 0);

    const size_t dims[] = {1, 3, 4, 5, 12, 15, 16, 17, 19, 20, 24, 31, 32, 33,
                           63, 64, 65, 100, 128, 300, 301};
    for (size_t idx = 0; idx < sizeof(dims) / sizeof(dims[0]); ++idx) {
        size_t d = dims[idx];
        float *a = reinterpret_cast<float *>(m1 + page_size - d * sizeof(float));
        float *b = reinterpret_cast<float *>(m2 + page_size - d * sizeof(float));
        for (size_t i = 0; i < d; ++i) {
            a[i] = static_cast<float>(static_cast<int>(i % 7) - 3) * 0.5f;
            b[i] = static_cast<float>(static_cast<int>(i % 5) - 2) * 0.25f;
        }
        double ref = reference_l2sqr_double(a, b, d);
        hnswlib::L2Space space(d);
        float got = space.get_dist_func()(a, b, space.get_dist_func_param());
        check_true(std::fabs(static_cast<double>(got) - ref) <= 1e-4 * (1.0 + ref),
                   "page boundary read mismatch", d);
    }

    munmap(m1, 2 * page_size);
    munmap(m2, 2 * page_size);
}
#endif

void test_index_search_smoke() {
    const size_t dims[] = {16, 31, 128, 300};
    for (size_t idx = 0; idx < sizeof(dims) / sizeof(dims[0]); ++idx) {
        size_t d = dims[idx];
        const size_t n = 128;
        SplitMix32 rng(0x99990000ULL + d);
        std::vector<float> data(n * d);
        for (size_t i = 0; i < data.size(); ++i) data[i] = rng.next_f32();

        hnswlib::L2Space space(d);
        hnswlib::HierarchicalNSW<float> hnsw(&space, n, 12, 60, 42);
        hnswlib::BruteforceSearch<float> bf(&space, n);
        for (size_t i = 0; i < n; ++i) {
            check_true(hnsw.addPointNoExceptions(data.data() + i * d, i).ok(), "hnsw addPoint failed", d);
            check_true(bf.addPointNoExceptions(data.data() + i * d, i).ok(), "bf addPoint failed", d);
        }
        hnsw.setEf(32);

        for (size_t i = 0; i < 16; ++i) {
            auto r_hnsw = hnsw.searchKnnNoExceptions(data.data() + i * d, 1);
            auto r_bf = bf.searchKnnNoExceptions(data.data() + i * d, 1);
            check_true(r_hnsw.ok() && r_bf.ok(), "searchKnn failed", d);
            check_true(r_hnsw.value().top().second == i, "hnsw self-query label mismatch", d);
            check_true(r_bf.value().top().second == i, "bf self-query label mismatch", d);
            check_true(r_hnsw.value().top().first == 0.0f, "hnsw self-query distance non-zero", d);
        }
    }
}

}  // namespace

int main() {
    test_all_dims_and_alignment();
    test_single_lane_impulses();
    test_near_cancellation_and_zero_dim();
#if defined(__linux__)
    test_page_boundary_reads();
#endif
    test_index_search_smoke();
    std::printf("l2_space_simd_test passed (simd=%s)\n", hnswlib::simd_name());
    return 0;
}
