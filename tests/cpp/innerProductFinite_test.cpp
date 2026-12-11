#include "../../hnswlib/hnswlib.h"

#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <vector>

int main() {
    int checks = 0;
    for (size_t dim : {1, 4, 6, 8, 16, 17, 33}) {
        hnswlib::InnerProductSpace space(dim);
        auto distance = space.get_dist_func();
        auto param = space.get_dist_func_param();
        std::vector<float> a(dim, 1e20f), b(dim, 1e20f);
        assert(distance(a.data(), b.data(), param) == -std::numeric_limits<float>::max());
        ++checks;
        std::fill(b.begin(), b.end(), -1e20f);
        assert(distance(a.data(), b.data(), param) == std::numeric_limits<float>::max());
        ++checks;
        if (dim > 1) {
            std::fill(a.begin(), a.end(), 0);
            std::fill(b.begin(), b.end(), 0);
            a[0] = a[1] = 1e20f;
            b[0] = 1e20f;
            b[1] = -1e20f;
            assert(distance(a.data(), b.data(), param) == 1);
            ++checks;
        }
    }
    size_t dim = 1;
    float a = 2, b = 3;
    assert(hnswlib::InnerProductDistance(&a, &b, &dim) == -5);
    ++checks;

    // Non-finite inputs retain their previous result under ordinary FP rules.
    // Finite-math builds explicitly assume inputs are finite.
#if !defined(__FINITE_MATH_ONLY__) || __FINITE_MATH_ONLY__ == 0
    // Construct and inspect the value without floating-point classification:
    // this test also runs with -ffast-math and warnings-as-errors.
    uint32_t infinity_bits = UINT32_C(0x7f800000);
    float infinity;
    std::memcpy(&infinity, &infinity_bits, sizeof(infinity));
    float result = hnswlib::FiniteInnerProductDistance(infinity, &infinity, &b, &dim);
    uint32_t result_bits;
    std::memcpy(&result_bits, &result, sizeof(result_bits));
    assert(result_bits == infinity_bits);
    ++checks;
#endif
    std::cout << checks << " inner-product checks passed\n";
}
