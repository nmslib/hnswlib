// Concurrent addPoint calls: some threads insert new labels while others update
// existing ones. Every point must end up in the index and find itself.
// Build with -DENABLE_TSAN=ON to check the locking in addPoint and updatePoint.

#include "../../hnswlib/hnswlib.h"

#include <iostream>
#include <random>
#include <thread>
#include <vector>

int main() {
    std::cout << "Running multithread insert test" << std::endl;
    const size_t d = 9;
    const size_t num_initial = 1000;
    const size_t num_elements = 4000;
    const size_t num_threads = 4;  // of each kind

    std::mt19937 rng(47);
    std::uniform_real_distribution<float> distrib_real;
    std::vector<float> data(d * num_elements);
    for (float& value : data) {
        value = distrib_real(rng);
    }

    // A small M gives many levels, so the entry point changes more often.
    hnswlib::L2Space space(d);
    hnswlib::HierarchicalNSW<float> index(&space, num_elements, 4, 40);
    index.setEf(60);

    // Adds the points begin, begin + num_threads, ... below end.
    auto add_points = [&](size_t begin, size_t end) {
        for (size_t i = begin; i < end; i += num_threads) {
            index.addPoint(data.data() + i * d, i);
        }
    };

    std::vector<std::thread> threads;
    for (size_t t = 0; t < num_threads; t++) {
        threads.emplace_back(add_points, t, num_initial);
    }
    for (auto& thread : threads) {
        thread.join();
    }
    threads.clear();

    for (size_t t = 0; t < num_threads; t++) {
        threads.emplace_back(add_points, num_initial + t, num_elements);
        threads.emplace_back(add_points, t, num_initial);
    }
    for (auto& thread : threads) {
        thread.join();
    }

    if (index.getCurrentElementCount() != num_elements) {
        std::cout << "Unexpected number of elements: " << index.getCurrentElementCount() << std::endl;
        return 1;
    }

    size_t num_found = 0;
    for (size_t i = 0; i < num_elements; i++) {
        auto result = index.searchKnn(data.data() + i * d, 1);
        if (!result.empty() && result.top().second == i) {
            num_found++;
        }
    }
    // The search is approximate, so a few points may be missed.
    std::cout << num_found << " of " << num_elements << " points found themselves" << std::endl;
    if (num_found < num_elements * 95 / 100) {
        return 1;
    }

    std::cout << "Finish" << std::endl;
    return 0;
}
