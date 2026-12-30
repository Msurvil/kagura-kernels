#include "files.hpp"

int main() {
    const test::Directory dir("recovery");
    const auto path = dir.root / "model";
    const auto prev = dir.root / "model.prev";
    const auto tmp = dir.root / "model.tmp";
    const auto prev_tmp = dir.root / "model.prev.tmp";
    const trs::CheckpointManager manager(path);
    auto older = test::sample_state();
    auto newer = older;
    ++newer.step;
    ++newer.lr_state.step;
    manager.save(older);
    manager.save(newer);
    auto bytes = test::read_bytes(path);

    // Simulate a power cut at every byte boundary of either staging file.
    for (std::size_t i = 0; i <= bytes.size(); ++i) {
        test::overwrite(tmp, std::span(bytes).first(i));
        test::overwrite(prev_tmp, std::span(bytes).first(bytes.size() - i));
        auto loaded = manager.load();
        CHECK(loaded && !loaded->from_previous && loaded->state == newer);
    }
    std::filesystem::remove(path);
    CHECK(manager.load()->from_previous && manager.load()->state == older);
    std::filesystem::create_directory(path);
    CHECK(manager.load()->from_previous && manager.load()->state == older);
    std::filesystem::remove(path);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        test::overwrite(path, std::span(bytes).first(i));
        const auto loaded = manager.load();
        CHECK(loaded && loaded->from_previous && loaded->state == older);
    }
    bytes[103] ^= std::byte{0x10};
    test::overwrite(path, bytes);
    CHECK(manager.load()->from_previous && manager.load()->state == older);
    manager.save(newer);
    CHECK(manager.load()->state == newer);
    CHECK(test::read_bytes(prev).size() == bytes.size());
    test::overwrite(path, bytes);
    CHECK(manager.load()->state == older);
    manager.save(newer);

    // Fail each publish before it can rename, leaving the primary readable.
    std::filesystem::remove(prev_tmp);
    std::filesystem::create_directory(prev_tmp);
    test::throws<std::system_error>([&] { manager.save(older); });
    CHECK(manager.load()->state == newer);
    std::filesystem::remove(prev_tmp);
    std::filesystem::create_directory(tmp);
    test::throws<std::system_error>([&] { manager.save(older); });
    CHECK(manager.load()->state == newer);
    std::filesystem::remove(tmp);
    test::overwrite(path, bytes);
    test::overwrite(prev, bytes);
    test::throws<std::runtime_error>([&] { (void)manager.load(); });

    std::filesystem::remove(prev);
    std::filesystem::remove(path);
    test::overwrite(tmp, bytes);
    CHECK(!manager.load());
}
