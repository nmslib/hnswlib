#pragma once
#include "hnswlib.h"

namespace hnswlib {

static float
L2Sqr(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    float *pVect1 = (float *) pVect1v;
    float *pVect2 = (float *) pVect2v;
    size_t qty = *((size_t *) qty_ptr);

    float res = 0;
    for (size_t i = 0; i < qty; i++) {
        float t = *pVect1 - *pVect2;
        pVect1++;
        pVect2++;
        res += t * t;
    }
    return (res);
}

#if defined(USE_SSE)
static inline float
L2SqrHorizontalSumSSE(__m128 v) {
    __m128 shuf = _mm_movehl_ps(v, v);
    __m128 sums = _mm_add_ps(v, shuf);
    shuf = _mm_shuffle_ps(sums, sums, 0x55);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

static inline float
L2SqrTailScalar(const float *pVect1, const float *pVect2, size_t qty_left) {
    float res = 0.0f;
    for (size_t i = 0; i < qty_left; i++) {
        float t = pVect1[i] - pVect2[i];
        res += t * t;
    }
    return res;
}
#endif

#if defined(HNSWLIB_AVX512_FUNCS)

HNSWLIB_TARGET_AVX512
static inline __m512
L2SqrSIMD16ExtAVX512Core(const float *pVect1, const float *pVect2, size_t qty16) {
    if (qty16 == 0) {
        return _mm512_setzero_ps();
    }

    const float *pEnd1 = pVect1 + (qty16 << 4);
    __m512 sum0;

    if (qty16 >= 4) {
        const float *pEnd64 = pVect1 + ((qty16 >> 2) << 6);
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
        __m512 d1 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 16), _mm512_loadu_ps(pVect2 + 16));
        __m512 d2 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 32), _mm512_loadu_ps(pVect2 + 32));
        __m512 d3 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 48), _mm512_loadu_ps(pVect2 + 48));
        sum0 = _mm512_mul_ps(d0, d0);
        __m512 sum1 = _mm512_mul_ps(d1, d1);
        __m512 sum2 = _mm512_mul_ps(d2, d2);
        __m512 sum3 = _mm512_mul_ps(d3, d3);
        pVect1 += 64;
        pVect2 += 64;

        while (pVect1 < pEnd64) {
            d0 = _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
            d1 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 16), _mm512_loadu_ps(pVect2 + 16));
            d2 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 32), _mm512_loadu_ps(pVect2 + 32));
            d3 = _mm512_sub_ps(_mm512_loadu_ps(pVect1 + 48), _mm512_loadu_ps(pVect2 + 48));
            sum0 = _mm512_fmadd_ps(d0, d0, sum0);
            sum1 = _mm512_fmadd_ps(d1, d1, sum1);
            sum2 = _mm512_fmadd_ps(d2, d2, sum2);
            sum3 = _mm512_fmadd_ps(d3, d3, sum3);
            pVect1 += 64;
            pVect2 += 64;
        }
        sum0 = _mm512_add_ps(_mm512_add_ps(sum0, sum1), _mm512_add_ps(sum2, sum3));
    } else {
        __m512 d0 = _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
        sum0 = _mm512_mul_ps(d0, d0);
        pVect1 += 16;
        pVect2 += 16;
    }

    while (pVect1 < pEnd1) {
        __m512 diff = _mm512_sub_ps(_mm512_loadu_ps(pVect1), _mm512_loadu_ps(pVect2));
        sum0 = _mm512_fmadd_ps(diff, diff, sum0);
        pVect1 += 16;
        pVect2 += 16;
    }
    return sum0;
}

// Favor using AVX512 if available.
HNSWLIB_TARGET_AVX512
static float
L2SqrSIMD16ExtAVX512(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty16 = (*((const size_t *) qty_ptr)) >> 4;
    return _mm512_reduce_add_ps(L2SqrSIMD16ExtAVX512Core(pVect1, pVect2, qty16));
}

HNSWLIB_TARGET_AVX512
static float
L2SqrSIMD16ExtAVX512Residuals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty = *((const size_t *) qty_ptr);
    size_t qty16 = qty >> 4;
    __m512 sum = L2SqrSIMD16ExtAVX512Core(pVect1, pVect2, qty16);

    size_t tail = qty & 15;
    if (tail != 0) {
        size_t off = qty16 << 4;
        __mmask16 mask = static_cast<__mmask16>((1u << tail) - 1u);
        __m512 v1 = _mm512_maskz_loadu_ps(mask, pVect1 + off);
        __m512 v2 = _mm512_maskz_loadu_ps(mask, pVect2 + off);
        __m512 diff = _mm512_sub_ps(v1, v2);
        sum = _mm512_fmadd_ps(diff, diff, sum);
    }

    return _mm512_reduce_add_ps(sum);
}
#endif

#if defined(HNSWLIB_AVX_FUNCS)

HNSWLIB_TARGET_AVX
static inline __m128
L2SqrSIMD16ExtAVXCore(const float *pVect1, const float *pVect2, size_t qty16) {
    if (qty16 == 0) {
        return _mm_setzero_ps();
    }

    const float *pEnd1 = pVect1 + (qty16 << 4);
    __m256 sum0;

    if (qty16 >= 2) {
        const float *pEnd32 = pVect1 + ((qty16 >> 1) << 5);
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
        __m256 d2 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 16), _mm256_loadu_ps(pVect2 + 16));
        __m256 d3 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 24), _mm256_loadu_ps(pVect2 + 24));
        sum0 = _mm256_mul_ps(d0, d0);
        __m256 sum1 = _mm256_mul_ps(d1, d1);
        __m256 sum2 = _mm256_mul_ps(d2, d2);
        __m256 sum3 = _mm256_mul_ps(d3, d3);
        pVect1 += 32;
        pVect2 += 32;

        while (pVect1 < pEnd32) {
            d0 = _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
            d1 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
            d2 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 16), _mm256_loadu_ps(pVect2 + 16));
            d3 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 24), _mm256_loadu_ps(pVect2 + 24));
#ifdef __FMA__
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);
            sum1 = _mm256_fmadd_ps(d1, d1, sum1);
            sum2 = _mm256_fmadd_ps(d2, d2, sum2);
            sum3 = _mm256_fmadd_ps(d3, d3, sum3);
#else
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, d0));
            sum1 = _mm256_add_ps(sum1, _mm256_mul_ps(d1, d1));
            sum2 = _mm256_add_ps(sum2, _mm256_mul_ps(d2, d2));
            sum3 = _mm256_add_ps(sum3, _mm256_mul_ps(d3, d3));
#endif
            pVect1 += 32;
            pVect2 += 32;
        }
        sum0 = _mm256_add_ps(_mm256_add_ps(sum0, sum1), _mm256_add_ps(sum2, sum3));
        if (pVect1 < pEnd1) {
            d0 = _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
            d1 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
#ifdef __FMA__
            sum0 = _mm256_fmadd_ps(d0, d0, sum0);
            sum0 = _mm256_fmadd_ps(d1, d1, sum0);
#else
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d0, d0));
            sum0 = _mm256_add_ps(sum0, _mm256_mul_ps(d1, d1));
#endif
        }
    } else {
        __m256 d0 = _mm256_sub_ps(_mm256_loadu_ps(pVect1), _mm256_loadu_ps(pVect2));
        __m256 d1 = _mm256_sub_ps(_mm256_loadu_ps(pVect1 + 8), _mm256_loadu_ps(pVect2 + 8));
        sum0 = _mm256_add_ps(_mm256_mul_ps(d0, d0), _mm256_mul_ps(d1, d1));
    }

    __m128 low = _mm256_castps256_ps128(sum0);
    __m128 high = _mm256_extractf128_ps(sum0, 1);
    return _mm_add_ps(low, high);
}

// Favor using AVX if available.
HNSWLIB_TARGET_AVX
static float
L2SqrSIMD16ExtAVX(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty16 = (*((const size_t *) qty_ptr)) >> 4;
    return L2SqrHorizontalSumSSE(L2SqrSIMD16ExtAVXCore(pVect1, pVect2, qty16));
}

HNSWLIB_TARGET_AVX
static float
L2SqrSIMD16ExtAVXResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty = *((const size_t *) qty_ptr);
    size_t qty16 = qty >> 4;
    __m128 sum = L2SqrSIMD16ExtAVXCore(pVect1, pVect2, qty16);

    size_t off = qty16 << 4;
    size_t qty_left = qty - off;
    pVect1 += off;
    pVect2 += off;

    while (qty_left >= 4) {
        __m128 diff = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
        pVect1 += 4;
        pVect2 += 4;
        qty_left -= 4;
    }

    float res = L2SqrHorizontalSumSSE(sum);
    if (qty_left != 0) {
        res += L2SqrTailScalar(pVect1, pVect2, qty_left);
    }
    return res;
}

#endif

#if defined(USE_SSE)

static inline __m128
L2SqrSIMD16ExtSSECore(const float *pVect1, const float *pVect2, size_t qty16) {
    if (qty16 == 0) {
        return _mm_setzero_ps();
    }

    const float *pEnd1 = pVect1 + (qty16 << 4);

    __m128 d0 = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
    __m128 d1 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 4), _mm_loadu_ps(pVect2 + 4));
    __m128 d2 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 8), _mm_loadu_ps(pVect2 + 8));
    __m128 d3 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 12), _mm_loadu_ps(pVect2 + 12));
    __m128 sum0 = _mm_mul_ps(d0, d0);
    __m128 sum1 = _mm_mul_ps(d1, d1);
    __m128 sum2 = _mm_mul_ps(d2, d2);
    __m128 sum3 = _mm_mul_ps(d3, d3);
    pVect1 += 16;
    pVect2 += 16;

    while (pVect1 < pEnd1) {
        d0 = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        d1 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 4), _mm_loadu_ps(pVect2 + 4));
        d2 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 8), _mm_loadu_ps(pVect2 + 8));
        d3 = _mm_sub_ps(_mm_loadu_ps(pVect1 + 12), _mm_loadu_ps(pVect2 + 12));
        sum0 = _mm_add_ps(sum0, _mm_mul_ps(d0, d0));
        sum1 = _mm_add_ps(sum1, _mm_mul_ps(d1, d1));
        sum2 = _mm_add_ps(sum2, _mm_mul_ps(d2, d2));
        sum3 = _mm_add_ps(sum3, _mm_mul_ps(d3, d3));
        pVect1 += 16;
        pVect2 += 16;
    }

    return _mm_add_ps(_mm_add_ps(sum0, sum1), _mm_add_ps(sum2, sum3));
}

static float
L2SqrSIMD16ExtSSE(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty16 = (*((const size_t *) qty_ptr)) >> 4;
    return L2SqrHorizontalSumSSE(L2SqrSIMD16ExtSSECore(pVect1, pVect2, qty16));
}

static float
L2SqrSIMD16ExtSSEResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty = *((const size_t *) qty_ptr);
    size_t qty16 = qty >> 4;
    __m128 sum = L2SqrSIMD16ExtSSECore(pVect1, pVect2, qty16);

    size_t off = qty16 << 4;
    size_t qty_left = qty - off;
    pVect1 += off;
    pVect2 += off;

    while (qty_left >= 4) {
        __m128 diff = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
        pVect1 += 4;
        pVect2 += 4;
        qty_left -= 4;
    }

    float res = L2SqrHorizontalSumSSE(sum);
    if (qty_left != 0) {
        res += L2SqrTailScalar(pVect1, pVect2, qty_left);
    }
    return res;
}
#endif

#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
static DISTFUNC<float> L2SqrSIMD16Ext = L2SqrSIMD16ExtSSE;
static DISTFUNC<float> L2SqrSIMD16ExtResiduals = L2SqrSIMD16ExtSSEResiduals;
#endif


#if defined(USE_SSE)
static float
L2SqrSIMD4Ext(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    const float *pVect1 = (const float *) pVect1v;
    const float *pVect2 = (const float *) pVect2v;
    size_t qty = *((const size_t *) qty_ptr);

    size_t qty4 = qty >> 2;
    if (qty4 == 0) {
        return 0.0f;
    }

    const float *pEnd1 = pVect1 + (qty4 << 2);

    __m128 diff = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
    __m128 sum = _mm_mul_ps(diff, diff);
    pVect1 += 4;
    pVect2 += 4;

    while (pVect1 < pEnd1) {
        diff = _mm_sub_ps(_mm_loadu_ps(pVect1), _mm_loadu_ps(pVect2));
        sum = _mm_add_ps(sum, _mm_mul_ps(diff, diff));
        pVect1 += 4;
        pVect2 += 4;
    }
    return L2SqrHorizontalSumSSE(sum);
}

static float
L2SqrSIMD4ExtResiduals(const void *pVect1v, const void *pVect2v, const void *qty_ptr) {
    size_t qty = *((const size_t *) qty_ptr);
    size_t qty4 = qty >> 2 << 2;

    float res = L2SqrSIMD4Ext(pVect1v, pVect2v, &qty4);
    size_t qty_left = qty - qty4;

    const float *pVect1 = (const float *) pVect1v + qty4;
    const float *pVect2 = (const float *) pVect2v + qty4;
    float res_tail = L2SqrTailScalar(pVect1, pVect2, qty_left);

    return (res + res_tail);
}
#endif

inline void select_l2_wide_kernel() {
#if defined(USE_SSE)
    const SimdKind kind = simd_kind();
#if defined(HNSWLIB_AVX512_FUNCS)
    if (kind == SIMD_AVX512) {
        L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX512;
        L2SqrSIMD16ExtResiduals = L2SqrSIMD16ExtAVX512Residuals;
        return;
    }
#endif
#if defined(HNSWLIB_AVX_FUNCS)
    if (kind == SIMD_AVX) {
        L2SqrSIMD16Ext = L2SqrSIMD16ExtAVX;
        L2SqrSIMD16ExtResiduals = L2SqrSIMD16ExtAVXResiduals;
        return;
    }
#endif
    L2SqrSIMD16Ext = L2SqrSIMD16ExtSSE;
    L2SqrSIMD16ExtResiduals = L2SqrSIMD16ExtSSEResiduals;
#endif
}

class L2Space : public SpaceInterface<float> {
    DISTFUNC<float> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

 public:
    L2Space(size_t dim) {
        fstdistfunc_ = L2Sqr;
#if defined(USE_SSE) || defined(USE_AVX) || defined(USE_AVX512)
        select_l2_wide_kernel();
        if (dim % 16 == 0)
            fstdistfunc_ = L2SqrSIMD16Ext;
        else if (dim > 16)
            fstdistfunc_ = L2SqrSIMD16ExtResiduals;
        else if (dim % 4 == 0)
            fstdistfunc_ = L2SqrSIMD4Ext;
        else if (dim > 4)
            fstdistfunc_ = L2SqrSIMD4ExtResiduals;
#endif
        dim_ = dim;
        data_size_ = dim * sizeof(float);
    }

    size_t get_data_size() {
        return data_size_;
    }

    DISTFUNC<float> get_dist_func() {
        return fstdistfunc_;
    }

    void *get_dist_func_param() {
        return &dim_;
    }

    ~L2Space() {}
};

static int
L2SqrI4x(const void *__restrict pVect1, const void *__restrict pVect2, const void *__restrict qty_ptr) {
    size_t qty = *((size_t *) qty_ptr);
    int res = 0;
    unsigned char *a = (unsigned char *) pVect1;
    unsigned char *b = (unsigned char *) pVect2;

    qty = qty >> 2;
    for (size_t i = 0; i < qty; i++) {
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
    }
    return (res);
}

static int L2SqrI(const void* __restrict pVect1, const void* __restrict pVect2, const void* __restrict qty_ptr) {
    size_t qty = *((size_t*)qty_ptr);
    int res = 0;
    unsigned char* a = (unsigned char*)pVect1;
    unsigned char* b = (unsigned char*)pVect2;

    for (size_t i = 0; i < qty; i++) {
        res += ((*a) - (*b)) * ((*a) - (*b));
        a++;
        b++;
    }
    return (res);
}

class L2SpaceI : public SpaceInterface<int> {
    DISTFUNC<int> fstdistfunc_;
    size_t data_size_;
    size_t dim_;

 public:
    L2SpaceI(size_t dim) {
        if (dim % 4 == 0) {
            fstdistfunc_ = L2SqrI4x;
        } else {
            fstdistfunc_ = L2SqrI;
        }
        dim_ = dim;
        data_size_ = dim * sizeof(unsigned char);
    }

    size_t get_data_size() {
        return data_size_;
    }

    DISTFUNC<int> get_dist_func() {
        return fstdistfunc_;
    }

    void *get_dist_func_param() {
        return &dim_;
    }

    ~L2SpaceI() {}
};
}  // namespace hnswlib
