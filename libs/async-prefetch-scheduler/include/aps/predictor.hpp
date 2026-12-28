// SPDX-License-Identifier: MIT
#pragma once

#include "aps/types.hpp"

#include <vector>

namespace aps {

// Observe each actual route once, then request a ranking for layer + 1.
// Implementations write at most output.size() IDs and return the count written.
class Predictor {
public:
    explicit Predictor(Shape shape) : shape_(shape) { shape.validate(); }
    virtual ~Predictor() = default;
    Shape shape() const noexcept { return shape_; }
    virtual void reset() noexcept = 0;
    virtual void observe(Layer layer, Route actual) = 0;
    virtual std::size_t predict(Layer layer, Route current, std::span<Expert> output,
                                Route lookahead = {}) const = 0;
    virtual bool needs_lookahead() const noexcept { return false; }

protected:
    Shape shape_;
};

class MarkovTransitionPredictor final : public Predictor {
public:
    explicit MarkovTransitionPredictor(Shape shape, Expert fanout = 16);
    void reset() noexcept override;
    void observe(Layer layer, Route actual) override;
    std::size_t predict(Layer layer, Route current, std::span<Expert> output,
                        Route lookahead = {}) const override;

    // Number of reserved (source, target) counter entries across all layers.
    std::size_t table_entries() const noexcept { return table_.size(); }

private:
    struct Entry {
        Expert target{};
        std::uint16_t count{};
    };
    void update(std::size_t row, Route targets);

    Expert fanout_;
    std::vector<std::uint16_t> samples_;
    std::vector<Entry> table_;
    std::vector<Expert> previous_;
    Layer previous_layer_;
    mutable std::vector<std::uint64_t> scores_;
};

class WindowMomentumPredictor final : public Predictor {
public:
    explicit WindowMomentumPredictor(Shape shape);
    void reset() noexcept override;
    void observe(Layer layer, Route actual) override;
    std::size_t predict(Layer layer, Route current, std::span<Expert> output,
                        Route lookahead = {}) const override;
    std::size_t table_entries() const noexcept { return heat_.size(); }

private:
    std::vector<std::uint32_t> heat_;
};

class OracleLookaheadPredictor final : public Predictor {
public:
    using Predictor::Predictor;
    void reset() noexcept override {}
    void observe(Layer layer, Route actual) override { shape_.validate_route(layer, actual); }
    std::size_t predict(Layer layer, Route current, std::span<Expert> output,
                        Route lookahead = {}) const override;
    bool needs_lookahead() const noexcept override { return true; }
};

} // namespace aps
