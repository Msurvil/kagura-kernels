#pragma once

#include "entropy_probe/analysis.hpp"

#include <string>

namespace entropy_probe {

[[nodiscard]] std::string markdown_dashboard(const Probe& probe, Phase phase = Phase::all,
                                             Thresholds thresholds = {});

} // namespace entropy_probe
