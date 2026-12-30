#include "opt8bit/reference.hpp"
#include "detail.hpp"

namespace opt8bit {

Reference::Reference(std::size_t size, Algorithm algorithm, Parameters params)
    : algorithm_(detail::validate(algorithm, params)), params_(params),
      m_(size), v_(algorithm == Algorithm::adamw ? size : 0) {}

void Reference::step(std::span<float> weights, std::span<const float> gradients, float lr) {
    const auto f = detail::prepare(m_.size(), weights, gradients, lr, algorithm_, params_, steps_);
    const float b1 = params_.beta1, b2 = params_.beta2;
    for (std::size_t i = 0; i < m_.size(); ++i) {
        const float g = gradients[i] * f.clip;
        const float blend = std::fma(b1, m_[i], (1 - b1) * g);
        float direction;
        if (algorithm_ == Algorithm::adamw) {
            m_[i] = blend;
            v_[i] = std::fma(b2, v_[i], (1 - b2) * (g * g));
            direction = (m_[i] * f.correction1) /
                        (std::sqrt(v_[i] * f.correction2) + params_.epsilon);
        } else {
            direction = static_cast<float>((blend > 0) - (blend < 0));
            m_[i] = std::fma(b2, m_[i], (1 - b2) * g);
        }
        weights[i] = std::fma(-lr, direction, weights[i] * f.decay);
    }
    ++steps_;
}

} // namespace opt8bit
