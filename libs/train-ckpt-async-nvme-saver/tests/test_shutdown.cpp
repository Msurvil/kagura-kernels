#include "support.hpp"

#include <atomic>
#include <system_error>

using namespace test;

int main() {
    TempDir dir;
    {
        AsyncCheckpointSaver idle({dir.path, 8});
        idle.flush();
        idle.close();
        idle.close();
        CHECK(submit(idle, 0, 0) == SubmitResult::closed);
    }
    {
        AsyncCheckpointSaver draining({dir.path, 8});
        CHECK(submit(draining, 1, 11) == SubmitResult::accepted);
        CHECK(submit(draining, 2, 22) == SubmitResult::accepted);
        // Destruction without flush must publish both.
    }
    check_value(CheckpointLoader::load(dir.path / "step_0001.ckpt"), 1, 11);
    check_value(CheckpointLoader::load_latest(dir.path), 2, 22);

    // Force failure at rename after the temporary file is fully written.
    fs::create_directory(dir.path / "step_0003.ckpt");
    AsyncCheckpointSaver broken({dir.path, 8, 1, 1});
    CHECK(submit(broken, 3, 33) == SubmitResult::accepted);
    rejects([&] { broken.flush(); });
    CHECK(submit(broken, 4, 44) == SubmitResult::failed);
    rejects([&] { broken.close(); });
    rejects([&] { broken.close(); });
    CHECK(!fs::exists(dir.path / "step_0003.ckpt.tmp"));
    check_value(CheckpointLoader::load_latest(dir.path), 2, 22);
    CHECK(fs::exists(dir.path / "step_0001.ckpt"));

    AsyncCheckpointSaver concurrent({dir.path, 8, 1, 0});
    std::atomic<unsigned> last{0};
    std::thread trainer([&] {
        for (unsigned step = 4; ; ) {
            const auto status = submit(concurrent, step, step);
            if (status == SubmitResult::closed) return;
            if (status == SubmitResult::accepted) last.store(step++);
            else if (status == SubmitResult::busy) std::this_thread::yield();
            else std::terminate();
        }
    });
    while (last.load() < 8) std::this_thread::yield();
    std::thread peer([&] { concurrent.close(); });
    concurrent.close();
    trainer.join();
    peer.join();
    concurrent.flush();
    check_value(CheckpointLoader::load_latest(dir.path), last.load(), last.load());

    // Systems with a restrictive locked-memory quota may decline pinning.
    std::unique_ptr<AsyncCheckpointSaver> pinned;
    try {
        pinned = std::make_unique<AsyncCheckpointSaver>(SaverOptions{dir.path, 8, 1, 1, true});
    } catch (const std::system_error& e) {
        const std::string message = e.what();
        CHECK(message.find("mlock") != std::string::npos ||
              message.find("VirtualLock") != std::string::npos);
    }
    if (pinned) {
        save(*pinned, 1000000, 10);
        check_value(CheckpointLoader::load_latest(dir.path), 1000000, 10);
    }
}
