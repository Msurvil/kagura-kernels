#include "support.hpp"

using namespace test;

int main() {
    TempDir dir;
    const std::array junk{std::byte{42}};
    const char* unrelated[] = {"step_0001.ckpt.tmp", "step_1.ckpt", "step_00001.ckpt",
                               "step_000a.ckpt", "notes.ckpt", "step_18446744073709551616.ckpt"};
    for (auto name : unrelated) write(dir.path / name, junk);
    fs::create_directory(dir.path / "step_0000.ckpt");

    {
        AsyncCheckpointSaver all({dir.path, 8, 1, 0});
        for (auto step : {11, 10, 9998, 9999}) save(all, step, step);
    }
    CHECK(fs::exists(dir.path / "step_0010.ckpt"));
    CHECK(fs::exists(dir.path / "step_0011.ckpt"));

    write(dir.path / "step_10000.ckpt.tmp", junk);
    AsyncCheckpointSaver rotating({dir.path, 8, 1, 2});
    save(rotating, 10000, 1);
    check_value(CheckpointLoader::load_latest(dir.path), 10000, 1);
    CHECK(!fs::exists(dir.path / "step_10000.ckpt.tmp"));
    for (auto file : {"step_0010.ckpt", "step_0011.ckpt", "step_9998.ckpt"})
        CHECK(!fs::exists(dir.path / file));
    CHECK(fs::exists(dir.path / "step_9999.ckpt"));

    save(rotating, 5, 19);
    CHECK(!fs::exists(dir.path / "step_0005.ckpt"));
    save(rotating, 10000, 2);
    check_value(CheckpointLoader::load_latest(dir.path), 10000, 2);
    save(rotating, 10001, 3);
    CHECK(!fs::exists(dir.path / "step_9999.ckpt"));
    CHECK(fs::is_directory(dir.path / "step_0000.ckpt"));
    for (auto name : unrelated) CHECK(read(dir.path / name)[0] == junk[0]);
}
