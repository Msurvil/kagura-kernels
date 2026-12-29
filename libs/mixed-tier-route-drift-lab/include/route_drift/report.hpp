#pragma once

#include "route_drift/tracker.hpp"

#include <iosfwd>
#include <span>

namespace route_drift {

// One header and one row per recorded layer, in the supplied order.
void write_csv(std::ostream& out, std::span<const LayerSummary> layers);
void write_markdown(std::ostream& out, std::span<const LayerSummary> layers);

} // namespace route_drift
