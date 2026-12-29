// SPDX-License-Identifier: MIT
#include "telemetry/sink.hpp"
#include "telemetry/diff.hpp"
#include "files.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

namespace telemetry {

AsyncSink::AsyncSink(SinkOptions options)
    : ring_(options.capacity), options_(std::move(options)) {
    if (options_.output.empty() || options_.interval.count() <= 0) {
        throw std::invalid_argument("sink requires a path and a positive snapshot interval");
    }
    if (!std::isfinite(options_.threshold_pct) || options_.threshold_pct < 0) {
        throw std::invalid_argument("threshold must be a finite nonnegative percentage");
    }
    if (!options_.baseline.empty()) {
        markdown_path_ = options_.output;
        markdown_path_ += ".diff.md";
        json_path_ = options_.output;
        json_path_ += ".diff.json";
        detail::require_distinct(options_.output, options_.baseline);
        detail::require_distinct(markdown_path_, options_.baseline);
        detail::require_distinct(json_path_, options_.baseline);
        baseline_ = load_snapshot(options_.baseline);
    }
    worker_ = std::thread(&AsyncSink::run, this);
}

AsyncSink::~AsyncSink() {
    join();
}

void AsyncSink::join() {
    if (worker_.joinable()) {
        stopping_.store(true, std::memory_order_release);
        worker_.join();
    }
}

const Snapshot& AsyncSink::stop() {
    join();
    if (error_) {
        std::rethrow_exception(error_);
    }
    return snapshot_;
}

void AsyncSink::publish() {
    snapshot_.dropped = ring_.dropped();
    save_snapshot(options_.output, snapshot_);
}

void AsyncSink::run() noexcept {
    using namespace std::chrono_literals;
    using Clock = std::chrono::steady_clock;
    try {
        auto last = Clock::now();
        Event event{};
        while (!stopping_.load(std::memory_order_acquire)) {
            // Bound the batch so a busy ring cannot starve periodic output.
            constexpr unsigned batch = 4096;
            unsigned consumed = 0;
            while (consumed < batch && ring_.try_pop(event)) {
                snapshot_.record(event.stage, event.latency_ns);
                ++consumed;
            }
            if (std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - last)
                >= options_.interval) {
                publish();
                last = Clock::now();
            }
            if (consumed == 0) {
                std::this_thread::sleep_for(100us);
            }
        }

        // The acquire above observes the producer's final publication.
        while (ring_.try_pop(event)) {
            snapshot_.record(event.stage, event.latency_ns);
        }
        publish();
        if (baseline_) {
            const auto diff = compare(*baseline_, snapshot_, options_.threshold_pct);
            detail::publish(markdown_path_, to_markdown(diff));
            detail::publish(json_path_, to_json(diff));
        }
    } catch (...) {
        error_ = std::current_exception();
        stopping_.store(true, std::memory_order_relaxed);
    }
}

} // namespace telemetry
