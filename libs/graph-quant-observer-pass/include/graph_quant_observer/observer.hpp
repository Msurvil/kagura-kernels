#pragma once

#include "graph_quant_observer/types.hpp"

#include <cstddef>
#include <memory>
#include <span>

namespace graph_quant_observer {

class Observer {
public:
    virtual ~Observer() = default;
    virtual void reset() noexcept = 0;
    virtual void observe(std::span<const float> values) noexcept = 0;
    [[nodiscard]] virtual QuantizationParams finalize() = 0;
    [[nodiscard]] virtual std::uint64_t sample_count() const noexcept = 0;
    [[nodiscard]] virtual float observed_min() const noexcept = 0;
    [[nodiscard]] virtual float observed_max() const noexcept = 0;
};

[[nodiscard]] std::unique_ptr<Observer> make_observer(const ObserverConfig& config);

}  // namespace graph_quant_observer
