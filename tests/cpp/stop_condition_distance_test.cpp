#include <cassert>

#include "../../hnswlib/hnswlib.h"

class CheckRemovalDistance : public hnswlib::EpsilonSearchStopCondition<float> {
    float query_;

 public:
    size_t removals = 0;

    explicit CheckRemovalDistance(float query)
        : EpsilonSearchStopCondition(10.0f, 4, 4), query_(query) {}

    void remove_point_from_result(hnswlib::labeltype label, const void* point, float distance) override {
        const float coordinate = *static_cast<const float*>(point);
        const float expected_distance = 1.0f - query_ * coordinate;
        assert(distance == expected_distance);
        ++removals;
        EpsilonSearchStopCondition::remove_point_from_result(label, point, distance);
    }
};

int main() {
    hnswlib::InnerProductSpace space(1);
    hnswlib::HierarchicalNSW<float> index(&space, 8, 8, 100, 17);
    for (hnswlib::labeltype label = 0; label < 8; ++label) {
        float point = static_cast<float>(label + 1);
        index.addPoint(&point, label);
    }

    size_t removals = 0;
    for (float query : {1.0f, -1.0f}) {
        CheckRemovalDistance condition(query);
        const auto results = index.searchStopConditionClosest(&query, condition);
        assert(results.size() == 4);
        for (size_t i = 0; i < results.size(); ++i) {
            assert(results[i].second == (query > 0 ? 7 - i : i));
        }
        removals += condition.removals;
    }
    assert(removals > 0);
}
