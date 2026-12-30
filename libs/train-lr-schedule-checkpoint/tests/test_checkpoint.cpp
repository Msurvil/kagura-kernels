#include "files.hpp"

int main() {
    const test::Directory dir("checkpoint");
    const auto path = dir.root / "train.trs";
    const auto previous = dir.root / "train.trs.prev";
    const trs::CheckpointManager manager(path);
    CHECK(!manager.load());
    auto first = test::sample_state();
    manager.save(first);
    const auto original = test::read_bytes(path);
    CHECK(!std::filesystem::exists(previous));
    const auto loaded = manager.load();
    CHECK(loaded && !loaded->from_previous);
    CHECK(loaded->state == first);
    CHECK(test::same(loaded->state.ema_loss, -0.0));
    CHECK(test::same(loaded->state.grad_stats.ema_norm, first.grad_stats.ema_norm));

    manager.save(loaded->state);
    CHECK(test::read_bytes(path) == original);
    CHECK(test::read_bytes(previous) == original);

    trs::TrainingState second;
    manager.save(second);
    CHECK(manager.load()->state == second);
    CHECK(test::read_bytes(previous) == original);
    CHECK(!std::filesystem::exists(dir.root / "train.trs.tmp"));
    CHECK(!std::filesystem::exists(dir.root / "train.trs.prev.tmp"));

    auto invalid = first;
    invalid.grad_stats.clipped = invalid.grad_stats.accepted + 1;
    test::throws<std::invalid_argument>([&] { manager.save(invalid); });
    invalid = first;
    invalid.lr_state.config.total_steps = 0;
    test::throws<std::invalid_argument>([&] { manager.save(invalid); });
    invalid = first;
    invalid.best_val_loss = std::numeric_limits<double>::quiet_NaN();
    test::throws<std::invalid_argument>([&] { manager.save(invalid); });
    CHECK(manager.load()->state == second);
    CHECK(test::read_bytes(previous) == original);

    const trs::CheckpointManager missing(dir.root / "absent" / "state");
    test::throws<std::system_error>([&] { missing.save(first); });
    test::throws<std::invalid_argument>([] { (void)trs::CheckpointManager(""); });
}
