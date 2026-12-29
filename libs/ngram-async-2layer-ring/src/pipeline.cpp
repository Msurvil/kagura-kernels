#include <ngram/pipeline.hpp>

#include <array>
#include <exception>
#include <limits>
#include <stdexcept>
#include <thread>

namespace ngram {

RingMetrics run_pipeline(TwoLayerPrefetchRing& ring, Pipeline& pipeline,
                         Layer first, std::uint64_t count, unsigned lookahead) {
    if (lookahead > 2 || (count && count - 1 > std::numeric_limits<Layer>::max() - first)) {
        throw std::invalid_argument("invalid lookahead or layer range");
    }
    ring.reset_metrics();

    std::optional<Event> reading, staging, computing;
    std::uint64_t issued = 0, staged = 0, retired = 0;
    while (retired < count) {
        if (reading && reading->ready()) {
            reading.reset();
        }
        if (staging && staging->ready()) {
            staging.reset();
        }
        if (computing && computing->ready()) {
            computing.reset();
            ++retired;
            if (retired == count) {
                break;
            }
        }

        // The oldest unretired layer anchors the window. Each engine can
        // start as soon as its own predecessor and its input are finished.
        if (!reading && issued < count && issued - retired <= lookahead) {
            auto work = ring.try_read(first + issued);
            if (!work) {
                throw std::logic_error("pipeline lost its reserved window");
            }
            ++issued;
            reading = work->done;
            pipeline.read(*work);
        }
        if (!staging && staged < issued) {
            if (auto work = ring.try_stage(first + staged)) {
                ++staged;
                staging = work->done;
                pipeline.stage(*work);
            }
        }
        if (!computing && retired < issued) {
            if (auto work = ring.try_consume(first + retired)) {
                computing = work->done;
                pipeline.compute(*work);
            }
        }

        std::array<Event, 3> pending;
        std::size_t n = 0;
        for (auto* active : {&reading, &staging, &computing}) {
            if (*active) {
                pending[n++] = **active;
            }
        }
        if (!ring.backend().wait_any({pending.data(), n})) {
            throw std::logic_error("no scheduled pipeline completion");
        }
    }
    return ring.metrics();
}

namespace {

// One mailbox per engine. A new post follows the acquire of the previous
// job's completion. The worker takes its copy before publishing that event.
template<class Work>
class Worker {
public:
    using Execute = void (*)(CpuOperations&, const Work&) noexcept;

    Worker(CpuOperations& ops, Execute execute)
        : ops_(ops), execute_(execute), thread_([this] { run(); }) {}

    ~Worker() {
        // Preserve an outstanding post if the coordinator unwinds early.
        command_.fetch_or(stopping, std::memory_order_release);
        command_.notify_one();
        thread_.join();
    }

    void post(Work work) noexcept {
        job_ = work;
        command_.store(posted, std::memory_order_release);
        command_.notify_one();
    }

private:
    static constexpr unsigned idle = 0, posted = 1, stopping = 2;

    void run() noexcept {
        for (;;) {
            command_.wait(idle, std::memory_order_relaxed);
            const auto flags = command_.exchange(idle, std::memory_order_acquire);
            if (flags & posted) {
                auto work = job_;
                execute_(ops_, work);
                if (!work.done.signal()) {
                    std::terminate();
                }
            }
            if (flags & stopping) {
                return;
            }
        }
    }

    CpuOperations& ops_;
    Execute execute_;
    Work job_{};
    std::atomic<unsigned> command_{idle};
    std::thread thread_;
};

class ThreadedPipeline final : public Pipeline {
public:
    explicit ThreadedPipeline(CpuOperations& ops)
        : reader_(ops, [](CpuOperations& o, const ReadWork& w) noexcept {
              o.read(w.layer, w.host);
          }),
          stager_(ops, [](CpuOperations& o, const StageWork& w) noexcept {
              o.stage(w.layer, w.host, w.device);
          }),
          consumer_(ops, [](CpuOperations& o, const ComputeWork& w) noexcept {
              o.compute(w.layer, w.device);
          }) {}

    void read(ReadWork work) noexcept override { reader_.post(work); }
    void stage(StageWork work) noexcept override { stager_.post(work); }
    void compute(ComputeWork work) noexcept override { consumer_.post(work); }

private:
    Worker<ReadWork> reader_;
    Worker<StageWork> stager_;
    Worker<ComputeWork> consumer_;
};

} // namespace

RingMetrics run_threaded(TwoLayerPrefetchRing& ring, CpuOperations& operations,
                         Layer first, std::uint64_t count, unsigned lookahead) {
    if (!dynamic_cast<CpuBackend*>(&ring.backend())) {
        throw std::invalid_argument("threaded execution requires CpuBackend");
    }
    ThreadedPipeline pipeline(operations);
    return run_pipeline(ring, pipeline, first, count, lookahead);
}

} // namespace ngram
