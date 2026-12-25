#include <cassert>
#include <cstdio>
#include <fstream>
#include <ios>
#include <ostream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <vector>

#include "hnswlib/hnswlib.h"

namespace {

void testAddPointReportsCapacityErrorWhenReplaceHasNoVacancy() {
    const int dim = 4;
    const size_t max_elements = 2;
    std::vector<float> a(dim, 1.0f);
    std::vector<float> b(dim, 2.0f);
    std::vector<float> c(dim, 3.0f);

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, max_elements, /*M=*/16,
                                          /*ef_construction=*/16, /*random_seed=*/100,
                                          /*allow_replace_deleted=*/true);

    assert(index.addPointNoExceptions(a.data(), 1).ok());
    assert(index.addPointNoExceptions(b.data(), 2).ok());

    hnswlib::Status status = index.addPointNoExceptions(c.data(), 3, /*replace_deleted=*/true);
    assert(!status.ok());
    assert(std::string(status.message()) ==
           "The number of elements exceeds the specified limit");
    assert(index.getCurrentElementCount() == max_elements);
}

void testBruteforceSaveIndexNoExceptionsDoesNotThrow() {
    const int dim = 4;
    const char *path = "no_exceptions_api_test.bin";
    std::vector<float> a(dim, 1.0f);

    hnswlib::L2Space space(dim);
    hnswlib::BruteforceSearch<float> index(&space, 8);
    assert(index.addPointNoExceptions(a.data(), 10).ok());

    std::remove(path);
    hnswlib::Status status = index.saveIndexNoExceptions(path);
    assert(status.ok());
    std::remove(path);
}

void testLoadIndexNoExceptionsDoesNotClearOnUnopenedStream() {
    const int dim = 4;
    std::vector<float> a(dim, 1.0f);

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, 8);
    assert(index.addPointNoExceptions(a.data(), 1).ok());
    assert(index.getCurrentElementCount() == 1);

    std::ifstream missing("hnswlib_rc_review_missing_index.bin", std::ios::binary);
    assert(!missing.is_open());
    hnswlib::Status status = index.loadIndexNoExceptions(missing, &space);
    assert(!status.ok());
    assert(index.getCurrentElementCount() == 1);

    // Default-constructed streams are often still good() on libc++; the loader
    // must not treat "never opened" as an empty successful index.
    std::ifstream never_opened;
    hnswlib::Status status_unopened = index.loadIndexNoExceptions(never_opened, &space);
    assert(!status_unopened.ok());
    assert(index.getCurrentElementCount() == 1);

    std::vector<float> restored = index.getDataByLabel<float>(1);
    assert(restored.size() == static_cast<size_t>(dim));
    assert(restored[0] == 1.0f);
}

class FailingBuf : public std::streambuf {
 protected:
    int overflow(int) override { return traits_type::eof(); }
    std::streamsize xsputn(const char*, std::streamsize) override { return 0; }
};

void testSaveIndexNoExceptionsDoesNotThrowOnWriteFailure() {
    const int dim = 4;
    std::vector<float> a(dim, 1.0f);

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, 8);
    assert(index.addPointNoExceptions(a.data(), 1).ok());

    FailingBuf buf;
    std::ostream out(&buf);
#if defined(__EXCEPTIONS) || _HAS_EXCEPTIONS == 1
    // The review case: write failure with iostream exceptions enabled must
    // still return Status, not throw. Skipped when the TU is built with
    // -fno-exceptions because enabling the mask would abort instead.
    out.exceptions(std::ios::failbit | std::ios::badbit);
#endif

    hnswlib::Status status = index.saveIndexNoExceptions(out);
    assert(!status.ok());
}

// Accepts every write, like a buffer with free space, and fails when flushed.
class FailingSyncBuf : public std::streambuf {
 protected:
    int overflow(int c) override { return traits_type::not_eof(c); }
    std::streamsize xsputn(const char*, std::streamsize n) override { return n; }
    int sync() override { return -1; }
};

template <typename Index>
void testSaveIndexNoExceptionsReportsFlushFailure() {
    const int dim = 4;
    std::vector<float> a(dim, 1.0f);

    hnswlib::L2Space space(dim);
    Index index(&space, 8);
    assert(index.addPointNoExceptions(a.data(), 1).ok());

    FailingSyncBuf buf;
    std::ostream out(&buf);
    hnswlib::Status status = index.saveIndexNoExceptions(out);
    assert(!status.ok());
}

#if defined(__linux__)
// Writing to /dev/full always fails with "no space left on device". The index
// is small enough to stay in the stream buffer until the file is flushed.
template <typename Index>
void testSaveIndexReportsFullDisk() {
    const int dim = 4;
    std::vector<float> a(dim, 1.0f);

    hnswlib::L2Space space(dim);
    Index index(&space, 8);
    assert(index.addPointNoExceptions(a.data(), 1).ok());

    hnswlib::Status status = index.saveIndexNoExceptions("/dev/full");
    assert(!status.ok());

#if defined(__EXCEPTIONS)
    bool thrown = false;
    try {
        index.saveIndex("/dev/full");
    } catch (const std::runtime_error&) {
        thrown = true;
    }
    assert(thrown);
#endif
}
#endif

void testAddPointIntegerLevelIsNotReplaceDeleted() {
    const int dim = 4;
    std::vector<float> a(dim, 1.0f);
    std::vector<float> b(dim, 2.0f);

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(
        &space, /*max_elements=*/8, /*M=*/16, /*ef_construction=*/16,
        /*random_seed=*/100, /*allow_replace_deleted=*/false);
    index.addPoint(a.data(), 1);
    // Integer 3 is a graph level. Binding it to bool replace_deleted would
    // throw because replacement is disabled.
    index.addPoint(b.data(), 2, 3);
    assert(index.getCurrentElementCount() == 2);
}

void testSearchKnnCloserFirstIsConst() {
    const int dim = 4;
    std::vector<float> a(dim, 1.0f);

    hnswlib::L2Space space(dim);
    hnswlib::HierarchicalNSW<float> index(&space, 8);
    index.addPoint(a.data(), 1);
    const hnswlib::HierarchicalNSW<float>& cref = index;
    auto res = cref.searchKnnCloserFirst(a.data(), 1);
    assert(res.size() == 1);
    assert(res[0].second == 1);
}

}  // namespace

int main() {
    testAddPointReportsCapacityErrorWhenReplaceHasNoVacancy();
    testBruteforceSaveIndexNoExceptionsDoesNotThrow();
    testLoadIndexNoExceptionsDoesNotClearOnUnopenedStream();
    testSaveIndexNoExceptionsDoesNotThrowOnWriteFailure();
    testSaveIndexNoExceptionsReportsFlushFailure<hnswlib::HierarchicalNSW<float>>();
    testSaveIndexNoExceptionsReportsFlushFailure<hnswlib::BruteforceSearch<float>>();
#if defined(__linux__)
    testSaveIndexReportsFullDisk<hnswlib::HierarchicalNSW<float>>();
    testSaveIndexReportsFullDisk<hnswlib::BruteforceSearch<float>>();
#endif
    testAddPointIntegerLevelIsNotReplaceDeleted();
    testSearchKnnCloserFirstIsConst();
    return 0;
}
