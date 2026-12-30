#include "files.hpp"

#include <array>
#include <cstring>

namespace {

struct Trace {
    trs::TrainingState state;
    std::array<float, 37> gradient;
    trs::ClipResult clip;
    double rate;
    double clip_rate;
};

struct Trainer {
    trs::TrainingState state;
    trs::LearningRate lr;
    trs::GradClipTracker tracker;

    explicit Trainer(trs::TrainingState saved)
        : state(saved), lr(trs::LearningRate::restore(state.lr_state)),
          tracker(trs::GradClipTracker::restore(state.grad_stats)) {}

    Trace advance(trs::Kernel kernel) {
        Trace trace{};
        const float scale = state.step % 11 == 6 ? 20.0f : (state.step % 3 == 0 ? 0.5f : 1.0f);
        for (auto& g : trace.gradient) {
            g = scale * (static_cast<float>(test::draw(state.rng_state) >> 40) / 8388608.0f - 1);
        }
        trace.clip = tracker.clip(trace.gradient, kernel);
        trace.rate = lr.current();
        if (!trace.clip.skip) {
            lr.next();
            const double loss = trace.clip.norm * trace.rate;
            state.ema_loss = 0.875 * state.ema_loss + 0.125 * loss;
            state.best_val_loss = std::min(state.best_val_loss, loss);
        }
        state.tokens_seen += 512;
        ++state.step;
        state.epoch = state.step / 23;
        state.lr_state = lr.state();
        state.grad_stats = tracker.state();
        trace.state = state;
        trace.clip_rate = tracker.clip_rate();
        return trace;
    }
};

void compare(const Trace& actual, const Trace& expected) {
    CHECK(actual.state == expected.state);
    CHECK(test::same(actual.state.ema_loss, expected.state.ema_loss));
    CHECK(test::same(actual.state.best_val_loss, expected.state.best_val_loss));
    CHECK(test::same(actual.state.grad_stats.ema_norm, expected.state.grad_stats.ema_norm));
    CHECK(test::same(actual.rate, expected.rate));
    CHECK(test::same(actual.clip.norm, expected.clip.norm));
    CHECK(test::same(actual.clip.coefficient, expected.clip.coefficient));
    CHECK(test::same(actual.clip_rate, expected.clip_rate));
    CHECK(actual.clip.spike == expected.clip.spike && actual.clip.skip == expected.clip.skip);
    CHECK(std::memcmp(actual.gradient.data(), expected.gradient.data(),
                      actual.gradient.size() * sizeof(float)) == 0);
}

void run(trs::Schedule kind, trs::Tail tail) {
    const test::Directory dir("resume");
    const auto path = dir.root / "model";
    const trs::CheckpointManager manager(path);
    trs::TrainingState initial;
    initial.lr_state.config = {kind, 9, 76, 1e-3, 2e-6, 0.615, tail, 4.75};
    initial.grad_stats.config = {2.75, 1e-8, 0.86, 3.5, 23, true};
    initial.rng_state = 0x123456789abcdef0ULL;
    Trainer gold(initial);
    std::array<Trace, 91> reference{};
    for (auto& frame : reference) {
        frame = gold.advance(trs::Kernel::Scalar);
    }
    CHECK(gold.state.grad_stats.skipped > 0 && gold.state.grad_stats.clipped > 0);
    CHECK(gold.state.lr_state.step > initial.lr_state.config.total_steps);

    manager.save(initial);
    for (std::size_t cut = 0; cut < reference.size(); ++cut) {
        // Load at every boundary, commit one more step, and tear that record.
        const auto before = manager.load();
        CHECK(before && !before->from_previous);
        Trainer continued(before->state);
        ::compare(continued.advance(trs::Kernel::Auto), reference[cut]);
        manager.save(continued.state);
        auto record = test::read_bytes(path);
        if (cut % 2 == 0) {
            record.resize((cut * 31) % record.size());
        } else {
            record[(cut * 13) % record.size()] ^= std::byte{0x20};
        }
        test::overwrite(path, record);
        const auto backup = manager.load();
        CHECK(backup && backup->from_previous && backup->state == before->state);
        Trainer replay(backup->state);
        for (auto i = cut; i < reference.size(); ++i) {
            ::compare(replay.advance(trs::Kernel::Auto), reference[i]);
            if (i == cut) {
                manager.save(replay.state);
            }
        }
    }
    CHECK(manager.load()->state == gold.state);
}

} // namespace

int main() {
    for (auto kind : {trs::Schedule::Cosine, trs::Schedule::Linear,
                      trs::Schedule::ConstantWithWarmup, trs::Schedule::InverseSqrt}) {
        ::run(kind, trs::Tail::Cosine);
    }
    for (auto tail : {trs::Tail::Cosine, trs::Tail::Exponential, trs::Tail::Sqrt}) {
        ::run(trs::Schedule::WSD, tail);
    }
}
