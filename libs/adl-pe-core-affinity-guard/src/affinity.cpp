// SPDX-License-Identifier: MIT
#include "native.hpp"

namespace adl {

cpu_mask current_affinity() {
    cpu_mask cpus;
    if (auto ec = detail::read_affinity(cpus))
        throw std::system_error(ec, "read thread affinity");
    return cpus;
}

affinity_guard::affinity_guard(const cpu_mask& requested) noexcept {
    error_ = detail::read_affinity(previous_);
    if (error_) return;

    const auto target = previous_ & requested;
    if (target.empty()) {
        error_ = std::make_error_code(std::errc::invalid_argument);
        return;
    }
    changed_ = target != previous_;
    if (changed_) error_ = detail::write_affinity(target);
    active_ = !error_;
}

std::error_code affinity_guard::restore() noexcept {
    if (!active_) return error_;
    if (changed_) error_ = detail::write_affinity(previous_);
    if (!error_) active_ = false;
    return error_;
}

affinity_guard::~affinity_guard() noexcept {
    (void)restore();
}

} // namespace adl
