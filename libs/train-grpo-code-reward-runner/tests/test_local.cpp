#include "grpo/process.hpp"
#include "test.hpp"

#include <array>
#include <csignal>
#include <string_view>
#include <thread>

#ifndef _WIN32
#include <cerrno>
#include <sys/wait.h>
#endif

using namespace std::chrono_literals;

namespace {

int child(int argc, char** argv) {
    const std::string_view mode(argv[1]);
    if (mode == "wait") {
        std::this_thread::sleep_for(5s);
        return 0;
    }
    if (mode == "exit") {
        return 37;
    }
#ifndef _WIN32
    if (mode == "signal") {
        std::signal(SIGTERM, SIG_DFL);
        std::raise(SIGTERM);
        return 1;
    }
#endif
    if (mode == "args" && argc == 8 && std::string_view(argv[2]) == "" &&
        std::string_view(argv[3]) == "two words" && std::string_view(argv[4]) == "a\"b" &&
        std::string_view(argv[5]) == "ends in \\" && std::string_view(argv[6]) == "\\\\\"q" &&
        std::string_view(argv[7]) == "$PATH & %PATH% *") {
        return 0;
    }
    return 9;
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 1) {
        return child(argc, argv);
    }
    using enum grpo::ProcessStatus;
    const grpo::LocalProcessRunner runner;
    const auto self = std::filesystem::absolute(argv[0]);
    const std::array jobs{
        grpo::ProcessSpec{self, {"args", "", "two words", "a\"b", "ends in \\",
                                  "\\\\\"q", "$PATH & %PATH% *"}, 3s},
        grpo::ProcessSpec{self, {"wait"}, 50ms},
        grpo::ProcessSpec{self, {"exit"}, 3s},
        grpo::ProcessSpec{self.parent_path() / "missing-test-program", {}, 3s}
    };
    const auto start = std::chrono::steady_clock::now();
    const auto results = runner.run_batch(jobs, 2);
    CHECK(std::chrono::steady_clock::now() - start < 3s);
    CHECK(results[0].passed() && !results[0].error);
    CHECK(results[1].status == timed_out && !results[1].passed());
    CHECK(results[1].elapsed >= 40ms && results[1].elapsed < 3s);
    CHECK(results[2].status == exited && results[2].code == 37 && !results[2].passed());
    CHECK(results[3].status == launch_failed && results[3].error);
#ifndef _WIN32
    const auto signal_result = runner.run({self, {"signal"}, 3s});
    CHECK(signal_result.status == signaled && signal_result.code == SIGTERM);
    int status{};
    CHECK(waitpid(-1, &status, WNOHANG) == -1 && errno == ECHILD);
#endif
    CHECK(runner.run(jobs[0]).passed());
}
