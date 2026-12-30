#pragma once

#include "opt8bit/optimizer.hpp"

#include <vector>

namespace opt8bit {

class Reference {
public:
    Reference(std::size_t size, Algorithm algorithm, Parameters params = {});
    void step(std::span<float> weights, std::span<const float> gradients, float learning_rate);

    std::uint64_t steps() const noexcept { return steps_; }
    std::span<const float> momentum() const noexcept { return m_; }
    std::span<const float> variance() const noexcept { return v_; }
    std::size_t state_bytes() const noexcept { return (m_.size() + v_.size()) * sizeof(float); }

private:
    Algorithm algorithm_;
    Parameters params_;
    std::uint64_t steps_ = 0;
    std::vector<float> m_;
    std::vector<float> v_;
};

} // namespace opt8bit
