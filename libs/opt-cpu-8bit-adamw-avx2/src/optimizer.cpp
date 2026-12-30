#include "opt8bit/optimizer.hpp"
#include "detail.hpp"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <type_traits>
#include <vector>

namespace opt8bit {
namespace {

struct MomentStorage {
    std::vector<std::uint8_t> codes;
    std::vector<float> scales;

    MomentStorage(std::size_t n, Moment kind)
        : codes(n, codebook(kind).zero()), scales(block_count(n)) {}

    detail::State state() noexcept { return {codes.data(), scales.data()}; }
    MomentView view(Moment kind) const noexcept { return {codes, scales, kind}; }
};

std::size_t chunk_count(std::size_t blocks, const Execution& exec) {
    if (exec.threads == 0 || exec.chunk_blocks == 0 ||
        (exec.rounding != Rounding::nearest_even && exec.rounding != Rounding::stochastic)) {
        throw std::invalid_argument("invalid execution settings");
    }
    return blocks / exec.chunk_blocks + (blocks % exec.chunk_blocks != 0);
}

struct Work {
    detail::Job job;
    detail::Kernel kernel;
    void* weights;
};

// The caller owns the immutable descriptor until every worker has checked in.
class Workers {
public:
    Workers(std::size_t blocks, const Execution& exec)
        : blocks_(blocks), chunk_(exec.chunk_blocks), chunks_(chunk_count(blocks, exec)),
          count_(std::max<std::size_t>(1, std::min(exec.threads, chunks_))) {
        threads_.reserve(count_ - 1);
        try {
            for (std::size_t id = 1; id < count_; ++id) {
                threads_.emplace_back([this, id] { listen(id); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }

    ~Workers() { stop(); }

    void run(const Work& work) {
        if (count_ == 1) {
            work.kernel(work.job, work.weights, 0, blocks_);
            return;
        }
        {
            std::lock_guard lock(mutex_);
            work_ = &work;
            pending_ = count_ - 1;
            ++epoch_;
        }
        start_.notify_all();
        process(work, 0);
        std::unique_lock lock(mutex_);
        done_.wait(lock, [this] { return pending_ == 0; });
        work_ = nullptr;
    }

private:
    void process(const Work& work, std::size_t id) const noexcept {
        for (auto c = id; c < chunks_; c += count_) {
            const auto first = c * chunk_;
            const auto last = first + std::min(chunk_, blocks_ - first);
            work.kernel(work.job, work.weights, first, last);
        }
    }

    void listen(std::size_t id) {
        std::uint64_t seen = 0;
        std::unique_lock lock(mutex_);
        while (true) {
            start_.wait(lock, [&] { return stopping_ || epoch_ != seen; });
            if (stopping_) {
                return;
            }
            seen = epoch_;
            const Work& work = *work_;
            lock.unlock();
            process(work, id);
            lock.lock();
            if (--pending_ == 0) {
                done_.notify_one();
            }
        }
    }

    void stop() {
        {
            std::lock_guard lock(mutex_);
            stopping_ = true;
        }
        start_.notify_all();
        for (auto& thread : threads_) {
            thread.join();
        }
    }

    const std::size_t blocks_, chunk_, chunks_, count_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable start_, done_;
    const Work* work_ = nullptr;
    std::uint64_t epoch_ = 0;
    std::size_t pending_ = 0;
    bool stopping_ = false;
};

} // namespace

struct Optimizer::Impl {
    Algorithm algorithm;
    Parameters params;
    Execution exec;
    std::uint64_t steps = 0;
    MomentStorage m, v;
    Workers workers;

    Impl(std::size_t n, Algorithm a, Parameters p, Execution e)
        : algorithm(detail::validate(a, p)), params(p), exec(e),
          m(n, Moment::momentum), v(a == Algorithm::adamw ? n : 0, Moment::variance),
          workers(block_count(n), e) {}

    template<class Weight>
    void update(std::span<Weight> weights, std::span<const float> gradients, float lr) {
        const auto n = m.codes.size();
        const auto factors = detail::prepare(n, weights, gradients, lr, algorithm, params, steps);
        const auto key = exec.seed + (steps + 1) * 0x9e3779b97f4a7c15ull;
        const detail::Job job{params, factors, gradients.data(), n, m.state(), v.state(),
                              exec.rounding, key};
        workers.run({job, detail::kernel(algorithm, std::is_same_v<Weight, BFloat16>),
                     weights.data()});
        ++steps;
    }
};

Optimizer::Optimizer(std::size_t size, Algorithm a, Parameters p, Execution e)
    : impl_(std::make_unique<Impl>(size, a, p, e)) {}

Optimizer::~Optimizer() = default;

void Optimizer::step(std::span<float> w, std::span<const float> g, float lr) {
    impl_->update(w, g, lr);
}

void Optimizer::step(std::span<BFloat16> w, std::span<const float> g, float lr) {
    impl_->update(w, g, lr);
}

std::size_t Optimizer::size() const noexcept { return impl_->m.codes.size(); }
std::uint64_t Optimizer::steps() const noexcept { return impl_->steps; }
MomentView Optimizer::momentum() const noexcept { return impl_->m.view(Moment::momentum); }
MomentView Optimizer::variance() const noexcept { return impl_->v.view(Moment::variance); }
std::size_t Optimizer::code_bytes() const noexcept {
    return momentum().codes.size() + variance().codes.size();
}
std::size_t Optimizer::state_bytes() const noexcept {
    return momentum().bytes() + variance().bytes();
}

} // namespace opt8bit
