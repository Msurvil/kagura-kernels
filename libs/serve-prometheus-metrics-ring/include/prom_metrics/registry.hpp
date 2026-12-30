#pragma once

#include "prom_metrics/atomic.hpp"

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace prom_metrics {

using Labels = std::vector<std::pair<std::string, std::string>>;
enum class Scale : unsigned { units = 0, milli = 3, micro = 6, nano = 9 };
enum class Format { prometheus, open_metrics };

// Register on one thread before publishing handles. Handles stay valid for
// the registry's lifetime. Concurrent scrapes must use separate buffers.
class Registry {
public:
    Registry();
    ~Registry();
    Registry(const Registry&) = delete;
    Registry& operator=(const Registry&) = delete;

    AtomicCounter& add_counter(std::string name, std::string help, Labels labels = {});
    AtomicGauge& add_gauge(std::string name, std::string help, Labels labels = {});
    AtomicHistogram& add_histogram(std::string name, std::string help,
                                   std::vector<std::uint64_t> bounds, Labels labels = {},
                                   Scale scale = Scale::units);

    void render_prometheus(std::string& out_buf, Format format = Format::prometheus) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace prom_metrics
