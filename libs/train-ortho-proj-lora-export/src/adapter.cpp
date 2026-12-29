#include "detail.hpp"

#include <algorithm>
#include <map>
#include <set>
#include <utility>

namespace ortho_lora {

void detail::check_adapter(const Adapter& adapter) {
    require(!adapter.architecture.empty() && !adapter.layers.empty(), "empty adapter or architecture");
    require(std::isfinite(adapter.alpha), "nonfinite adapter alpha");
    std::set<std::string_view> names;
    for (const auto& layer : adapter.layers) {
        require(!layer.name.empty() && names.insert(layer.name).second, "empty or duplicate layer name");
        check_layer(layer);
        for (float value : layer.a) require(std::isfinite(value), "nonfinite A");
        for (float value : layer.b) require(std::isfinite(value), "nonfinite B");
    }
}

namespace {
struct Parts {
    const Layer* left = nullptr;
    const Layer* right = nullptr;

    Shape shape() const {
        if (!left) return right->shape;
        if (!right) return left->shape;
        const auto x = left->shape;
        const auto y = right->shape;
        detail::require(x.in == y.in && x.out == y.out, "layer dimensions disagree");
        return {x.in, x.out, detail::add(x.rank, y.rank)};
    }
};

Adapter combine(const Adapter& left, const Adapter& right, double sign) {
    detail::check_adapter(left);
    detail::check_adapter(right);
    detail::require(left.architecture == right.architecture, "architecture mismatch");

    std::map<std::string_view, Parts> by_name;
    for (const auto& layer : left.layers) by_name[layer.name].left = &layer;
    for (const auto& layer : right.layers) by_name[layer.name].right = &layer;
    std::size_t max_rank = 0;
    for (const auto& entry : by_name)
        max_rank = std::max(max_rank, entry.second.shape().rank);

    Adapter result{left.architecture, static_cast<float>(max_rank), {}};
    result.layers.reserve(by_name.size());
    for (const auto& [name, parts] : by_name) {
        const auto s = parts.shape();
        Layer joined{std::string(name), s, {}, std::vector<float>(detail::multiply(s.out, s.rank))};
        joined.a.reserve(detail::multiply(s.in, s.rank));
        std::size_t offset = 0;
        // Vertical A and horizontal B concatenation adds the two products.
        // Compensate for the single global alpha even on unmatched layers.
        auto append = [&](const Layer* source, double alpha) {
            if (!source) return;
            const auto rank = source->shape.rank;
            const double factor = (alpha * static_cast<double>(s.rank)) /
                                  (static_cast<double>(result.alpha) * static_cast<double>(rank));
            joined.a.insert(joined.a.end(), source->a.begin(), source->a.end());
            for (std::size_t i = 0; i < s.out; ++i)
                for (std::size_t r = 0; r < rank; ++r)
                    joined.b[i * s.rank + offset + r] = detail::narrow(factor * source->b[i * rank + r]);
            offset += rank;
        };
        append(parts.left, left.alpha);
        append(parts.right, sign * right.alpha);
        result.layers.push_back(std::move(joined));
    }
    return result;
}
} // namespace

Adapter merge(const Adapter& left, const Adapter& right) { return combine(left, right, 1); }
Adapter diff(const Adapter& left, const Adapter& right) { return combine(left, right, -1); }

} // namespace ortho_lora
