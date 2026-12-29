// SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include <atomic>
#include <barrier>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace mpram {
namespace {
constexpr auto max_size = std::numeric_limits<std::size_t>::max();

std::size_t checked(std::size_t a, std::size_t b) {
    if (b && a > max_size / b) throw std::length_error("pool size overflow");
    return a * b;
}

struct Route {
    const detail::Byte *gate, *up, *down;
    const detail::Q8* input;
    std::size_t gate_stride, down_stride;
    detail::Dot dot;
};

constexpr std::size_t tile = 32;
} // namespace

std::size_t row_bytes(Format f, std::size_t n) noexcept {
    std::size_t width, bytes;
    switch (f) {
        case Format::MXFP4: width = 32; bytes = sizeof(MXFP4); break;
        case Format::IQ2_XXS: width = 256; bytes = sizeof(IQ2_XXS); break;
        case Format::IQ1_S: width = 256; bytes = sizeof(IQ1_S); break;
        default: return 0;
    }
    return n % width || n / width > max_size / bytes ? 0 : n / width * bytes;
}

struct Pool::Impl {
    const Config config;
    const detail::Kernels& kernels;
    const std::vector<Core> cores;
    const bool waitpkg = has_waitpkg();
    std::vector<Route> routes;
    std::vector<detail::Q8> inputs, middle;
    struct alignas(64) Counts { WorkerTiles tiles; };
    std::vector<Counts> counts;
    std::vector<std::thread> threads;
    std::mutex submit;

    std::barrier<> gate_done;
    float* output{};
    std::size_t slot_count{};

    // The high bits identify work. Parking only clears the warm flag, so a
    // concurrent request can neither cancel a job nor publish an extra job.
    static constexpr unsigned warm = 1, stop = 2, step = 4;
    alignas(64) std::atomic<unsigned> epoch{};
    alignas(64) std::atomic<unsigned> remaining{};
    alignas(64) std::atomic<std::size_t> next_gate{};
    alignas(64) std::atomic<std::size_t> next_down{};
    alignas(64) std::atomic<unsigned> parked{}, pinned{};

    explicit Impl(Config c)
        : config(c), kernels(detail::resolve(c.backend)),
          cores(select_cores(discover_cores(), c.reserve_e_cores, c.workers)),
          gate_done(static_cast<std::ptrdiff_t>(cores.size())) {
        if (!c.hidden || !c.intermediate || c.hidden % tile || c.intermediate % tile ||
            !c.max_slots || !c.max_tokens || cores.empty())
            throw std::invalid_argument("invalid pool dimensions or no available cores");
        checked(checked(c.hidden, c.intermediate), 2);
        checked(c.max_slots, c.hidden);
        checked(c.max_slots, c.intermediate);
        checked(c.max_tokens, c.hidden);
        routes.resize(c.max_slots);
        inputs.resize(c.max_tokens * (c.hidden / tile));
        middle.resize(c.max_slots * (c.intermediate / tile));
        counts.resize(cores.size());
        threads.reserve(cores.size());
        remaining.store(static_cast<unsigned>(cores.size()));
        try {
            for (std::size_t id = 0; id < cores.size(); ++id)
                threads.emplace_back([this, id] { worker(id); });
        } catch (...) {
            shutdown();
            throw;
        }
        wait_all();
    }

    ~Impl() { shutdown(); }

    void shutdown() noexcept {
        epoch.fetch_or(stop, std::memory_order_release);
        epoch.notify_all();
        for (auto& thread : threads) thread.join();
    }

    void complete() noexcept {
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1)
            remaining.notify_one();
    }

    void wait_all() noexcept {
        auto count = remaining.load(std::memory_order_acquire);
        while (count) {
            remaining.wait(count, std::memory_order_acquire);
            count = remaining.load(std::memory_order_acquire);
        }
    }

    void broadcast(std::size_t slots) noexcept {
        slot_count = slots;
        next_gate.store(cores.size(), std::memory_order_relaxed);
        next_down.store(cores.size(), std::memory_order_relaxed);
        remaining.store(static_cast<unsigned>(cores.size()), std::memory_order_relaxed);
        epoch.fetch_add(step, std::memory_order_release);
        epoch.notify_all();
        wait_all();
    }

    void worker(std::size_t id) noexcept {
        if (config.pin && detail::pin_thread(cores[id])) pinned.fetch_add(1);
        unsigned generation = 0;
        complete(); // Startup, including affinity
        for (;;) {
            const auto state = epoch.load(std::memory_order_acquire);
            if (state & stop) return;
            if (state / step != generation) {
                generation = state / step;
                if (slot_count) {
                    // Keep both phases in one dispatch. No caller wakeup between
                    // writing the Q8 groups and reading them in the down rows.
                    counts[id].tiles.gate_up = drain<true>(id, next_gate);
                    gate_done.arrive_and_wait();
                    counts[id].tiles.down = drain<false>(id, next_down);
                }
                complete();
                continue;
            }
            if (state & warm) {
                for (int i = 0; i < (waitpkg ? 256 : 2048); ++i) {
                    if (epoch.load(std::memory_order_relaxed) != state) break;
                    detail::warm_pause(waitpkg);
                }
                if (epoch.load(std::memory_order_relaxed) != state) continue;
            }
            parked.fetch_add(1, std::memory_order_relaxed);
            epoch.wait(state, std::memory_order_acquire);
            parked.fetch_sub(1, std::memory_order_relaxed);
        }
    }

    template<bool gate_up>
    std::size_t drain(std::size_t id, std::atomic<std::size_t>& next) noexcept {
        const auto per_slot = (gate_up ? config.intermediate : config.hidden) / tile;
        const auto tasks = slot_count * per_slot;
        // Reserve one initial tile per worker, then balance P/E cores dynamically.
        std::size_t completed = 0;
        for (auto t = id; t < tasks; t = next.fetch_add(1, std::memory_order_relaxed)) {
            execute<gate_up>(t, per_slot);
            ++completed;
        }
        return completed;
    }

    template<bool gate_up>
    void execute(std::size_t t, std::size_t tiles_per_slot) noexcept {
        const auto slot = t / tiles_per_slot;
        const auto start = (t % tiles_per_slot) * tile;
        const auto& r = routes[slot];
        const auto h = config.hidden, i = config.intermediate;
        if constexpr (gate_up) {
            alignas(32) float values[tile];
            for (std::size_t j = 0; j < tile; ++j) {
                const auto offset = (start + j) * r.gate_stride;
                const float gate = r.dot(r.gate + offset, r.input, h);
                const float up = r.dot(r.up + offset, r.input, h);
                values[j] = (gate / (1.0f + std::exp(-gate))) * up;
            }
            // The tile is also one Q8 group. No full-size float staging buffer.
            kernels.quantize(values, &middle[t]);
        } else {
            const auto* x = middle.data() + slot * (i / tile);
            auto* out = output + slot * h + start;
            for (std::size_t j = 0; j < tile; ++j)
                out[j] = r.dot(r.down + (start + j) * r.down_stride, x, i);
        }
    }

    bool run(std::span<const ExpertSlotView> slots, std::span<const float> in, std::span<float> out) {
        const auto h = config.hidden, i = config.intermediate;
        const auto tokens = in.size() / h;
        if (!tokens || tokens > config.max_tokens || in.size() % h || slots.empty() ||
            slots.size() > routes.size() || out.size() != slots.size() * h) return false;
        for (std::size_t s = 0; s < slots.size(); ++s) {
            const auto& view = slots[s];
            const auto gate_stride = row_bytes(view.format, h);
            const auto down_stride = row_bytes(view.format, i);
            if (!gate_stride || !down_stride || !view.w13 || !view.w2 || view.token >= tokens)
                return false;
            const auto* gate = static_cast<const detail::Byte*>(view.w13);
            routes[s] = {gate, view.up ? static_cast<const detail::Byte*>(view.up) : gate + i * gate_stride,
                         static_cast<const detail::Byte*>(view.w2), inputs.data() + view.token * (h / tile),
                         gate_stride, down_stride, kernels.dot[static_cast<unsigned>(view.format)]};
        }
        for (std::size_t b = 0; b < in.size() / tile; ++b)
            kernels.quantize(in.data() + b * tile, &inputs[b]);
        output = out.data();
        broadcast(slots.size());
        return true;
    }
};

Pool::Pool(Config config) : impl_(std::make_unique<Impl>(config)) {}
Pool::~Pool() = default;
Backend Pool::backend() const noexcept { return impl_->kernels.backend; }
std::size_t Pool::workers() const noexcept { return impl_->cores.size(); }
std::size_t Pool::pinned_workers() const noexcept { return impl_->pinned.load(); }
std::size_t Pool::parked_workers() const noexcept { return impl_->parked.load(); }
WorkerTiles Pool::worker_tiles(std::size_t worker) const {
    std::lock_guard lock(impl_->submit);
    return impl_->counts.at(worker).tiles;
}

void Pool::begin_round() {
    std::lock_guard lock(impl_->submit);
    impl_->epoch.fetch_or(Impl::warm, std::memory_order_release);
    impl_->broadcast(0);
}

void Pool::end_round() noexcept { park_idle(); }

void Pool::park_idle() noexcept {
    impl_->epoch.fetch_and(~Impl::warm, std::memory_order_release);
    impl_->epoch.notify_all();
}

bool Pool::run_layer_mixed(std::span<const ExpertSlotView> slots, std::span<const float> input,
                           std::span<float> output) {
    std::lock_guard lock(impl_->submit);
    return impl_->run(slots, input, output);
}
} // namespace mpram
