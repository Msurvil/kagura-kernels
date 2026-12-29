// SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include "pool.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace dspark {
namespace {
using detail::Matrix;
struct Layer {
    Matrix gate, up, down;
    explicit Layer(ModelConfig& cfg)
        : gate(cfg.gate, width, hidden, cfg.seed), up(cfg.up, width, hidden, cfg.seed),
          down(cfg.down, hidden, width, cfg.seed) {}
};

void validate_temperature(float temperature) {
    if (!(temperature > 0) || !std::isfinite(temperature))
        throw std::invalid_argument("Temperature must be finite and positive");
}

void normalize(Input x, State& output) {
    double squares = 0;
    for (float v : x) squares += double(v) * v;
    if (!std::isfinite(squares)) throw std::invalid_argument("Nonfinite hidden state");
    const float inv = float(1.0 / std::sqrt(squares / hidden + 1e-5));
    for (std::size_t i = 0; i < hidden; ++i) output[i] = x[i] * inv;
}
} // namespace

StepResult detail::select(std::span<const float> logits, std::size_t k, float temperature) {
    StepResult result;
    // Stable descending insertion. Equal logits prefer the smaller shortlist ID.
    for (std::size_t i = 0; i < logits.size(); ++i) {
        const float v = logits[i];
        if (result.count == k && v <= result.top[k - 1].logit) continue;
        if (result.count < k) ++result.count;
        auto j = result.count - 1;
        while (j && v > result.top[j - 1].logit) {
            result.top[j] = result.top[j - 1];
            --j;
        }
        result.top[j] = {int(i), v};
    }
    const double peak = result.top[0].logit;
    const double beta = 1.0 / temperature;
    double normalizer = 0;
    for (float v : logits) normalizer += std::exp((v - peak) * beta);
    const double log_z = std::log(normalizer);
    for (std::size_t i = 0; i < k; ++i) {
        auto& c = result.top[i];
        const double lp = (c.logit - peak) * beta - log_z;
        c.logprob = float(lp);
        c.probability = float(std::exp(lp));
    }
    return result;
}

struct DraftWorkspace::Impl {
    Backend backend;
    detail::Kernel project;
    detail::Pool pool;
    detail::Activations x;
    alignas(64) State state, norm, down;
    alignas(64) std::array<float, width> gate, up;
    alignas(64) std::array<float, max_vocab> logits;
    // Breadth-first expansion only needs hidden states for internal nodes.
    alignas(64) std::array<State, max_nodes / 2> inputs;
    std::size_t count = 0;
    const void* last_model = nullptr;

    Impl(PoolConfig config, Backend requested)
        : backend(detail::resolve(requested)), project(detail::kernel(backend)), pool(config) {}

    void linear(const Matrix& weights, float* output) {
        pool.parallel_for(weights.rows, [&](std::size_t begin, std::size_t end) {
            project(weights, x, output, begin, end);
        });
    }
};

struct DraftModel::Impl {
    Matrix head;
    std::vector<Layer> layers;

    explicit Impl(ModelConfig cfg) : head(Format::q8_0, cfg.vocab, hidden, cfg.seed) {
        layers.reserve(cfg.layers);
        for (std::size_t i = 0; i < cfg.layers; ++i) layers.emplace_back(cfg);
    }

    StepResult forward(DraftWorkspace::Impl& w, Input input, std::size_t k, float temp) const {
        w.last_model = nullptr;
        std::copy(input.begin(), input.end(), w.state.begin());
        for (const auto& layer : layers) {
            normalize(w.state, w.norm);
            w.x.prepare(w.norm.data(), hidden,
                        layer.gate.format != Format::bf16 || layer.up.format != Format::bf16);
            w.pool.parallel_for(2 * width, [&](std::size_t begin, std::size_t end) {
                if (begin < width)
                    w.project(layer.gate, w.x, w.gate.data(), begin, std::min(end, width));
                if (end > width)
                    w.project(layer.up, w.x, w.up.data(), std::max(begin, width) - width, end - width);
            });
            for (std::size_t i = 0; i < width; ++i) {
                const float g = w.gate[i];
                w.gate[i] = (g / (1.0f + std::exp(-g))) * w.up[i];
            }
            w.x.prepare(w.gate.data(), width, layer.down.format != Format::bf16);
            w.linear(layer.down, w.down.data());
            for (std::size_t i = 0; i < hidden; ++i) w.state[i] += w.down[i];
        }
        normalize(w.state, w.norm);
        w.x.prepare(w.norm.data(), hidden, true);
        w.linear(head, w.logits.data());
        w.count = head.rows;
        w.last_model = this;
        return detail::select({w.logits.data(), w.count}, k, temp);
    }

    // Reuse a rotated LM row as a deterministic token embedding. Rotation
    // prevents an artificial self-match against the same row on the next step.
    void condition(const DraftWorkspace::Impl& w, int token, State& output) const {
        const auto row = std::size_t(token) * hidden;
        for (std::size_t i = 0; i < hidden; i += detail::block) {
            const auto src = row + (i + 37 * detail::block) % hidden;
            const float gain = 0.6f * std::sqrt(float(hidden)) * head.scales[src / detail::block];
            for (std::size_t j = 0; j < detail::block; ++j)
                output[i + j] = 0.8f * w.norm[i + j] + gain * head.q8[src + j];
        }
    }
};

DraftWorkspace::DraftWorkspace(PoolConfig pool, Backend backend)
    : impl_(std::make_unique<Impl>(pool, backend)) {}
DraftWorkspace::~DraftWorkspace() = default;
Backend DraftWorkspace::backend() const noexcept { return impl_->backend; }
std::span<const unsigned> DraftWorkspace::cpus() const noexcept { return impl_->pool.cpus(); }
std::span<const float> DraftWorkspace::logits() const noexcept {
    return {impl_->logits.data(), impl_->count};
}

DraftModel::DraftModel(ModelConfig config) {
    if (config.layers < 1 || config.layers > 2 ||
        config.vocab < min_vocab || config.vocab > max_vocab)
        throw std::invalid_argument("Expected 1-2 layers and 4096-16384 shortlist tokens");
    impl_ = std::make_unique<Impl>(config);
}
DraftModel::~DraftModel() = default;

StepResult DraftModel::step(DraftWorkspace& workspace, Input input, std::size_t k, float temp) const {
    if (!k || k > max_k) throw std::invalid_argument("Top-K must be 1..8");
    validate_temperature(temp);
    const detail::Pin pin(workspace.cpus().front());
    pin.check();
    return impl_->forward(*workspace.impl_, input, k, temp);
}

void DraftModel::next_input(const DraftWorkspace& workspace, int token_id, State& output) const {
    if (workspace.impl_->last_model != impl_.get() || token_id < 0 ||
        std::size_t(token_id) >= impl_->head.rows)
        throw std::invalid_argument("Expected previous step and valid shortlist ID");
    impl_->condition(*workspace.impl_, token_id, output);
}

ChainResult DraftModel::rollout_chain(DraftWorkspace& workspace, Input input, ChainOptions opt) const {
    if (opt.k < 4 || opt.k > max_k ||
        !(opt.p_min_threshold >= 0 && opt.p_min_threshold <= 1))
        throw std::invalid_argument("Expected K=4..8 and confidence threshold in [0,1]");
    validate_temperature(opt.temperature);
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    ChainResult chain;
    {
        auto& w = *workspace.impl_;
        const detail::Pin pin(workspace.cpus().front());
        pin.check();
        for (std::size_t i = 0; i < opt.k; ++i) {
            const auto result = impl_->forward(w, input, 1, opt.temperature);
            ++chain.evaluated;
            if (result.top1_prob() < opt.p_min_threshold) break;
            chain.tokens[chain.length++] = result.top[0];
            if (chain.length < opt.k) {
                impl_->condition(w, result.top[0].token_id, w.inputs[0]);
                input = w.inputs[0];
            }
        }
    }
    chain.skipped = opt.k - chain.evaluated;
    chain.elapsed_ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    return chain;
}

void RolloutStats::add(const ChainResult& r) noexcept {
    ++rounds;
    accepted += r.length;
    evaluated += r.evaluated;
    skipped += r.skipped;
    elapsed_ms += r.elapsed_ms;
    estimated_saved_ms += r.estimated_saved_ms();
}

DraftTree DraftModel::rollout_tree(DraftWorkspace& workspace, Input input, TreeOptions opt) const {
    if (opt.branches < 2 || opt.branches > 3 || !opt.node_limit || opt.node_limit > max_nodes)
        throw std::invalid_argument("Expected 2-3 branches and 1-16 nodes");
    validate_temperature(opt.temperature);
    const detail::Pin pin(workspace.cpus().front());
    pin.check();
    auto& w = *workspace.impl_;
    DraftTree tree;
    const auto internal = (opt.node_limit - 1) / opt.branches;
    for (int parent = -1; tree.size < opt.node_limit; ++parent) {
        if (parent >= 0) input = w.inputs[std::size_t(parent)];
        const auto result = impl_->forward(w, input, opt.branches, opt.temperature);
        for (std::size_t j = 0; j < opt.branches && tree.size < opt.node_limit; ++j) {
            const auto i = tree.size++;
            tree.parent_idx[i] = parent;
            tree.token_id[i] = result.top[j].token_id;
            tree.logprob[i] = result.top[j].logprob;
            if (i < internal) impl_->condition(w, tree.token_id[i], w.inputs[i]);
        }
    }
    return tree;
}
} // namespace dspark
