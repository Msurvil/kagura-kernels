#include "../support/worker.hpp"
#include "traffic.hpp"

#ifndef _WIN32
#include <sys/prctl.h>
#endif

using namespace std::chrono_literals;
using shmipc::Endpoint;
using shmipc::Role;
using shmipc::Status;

namespace test {

using Clock = std::chrono::steady_clock;
// The elapsed-time checks below must pass well before a lost heartbeat can fire.
constexpr shmipc::WatchdogOptions crash_options{2ms, 10s, 5s};

void check_released(const std::string& name) {
    CHECK(test::throws([&] { Endpoint missing(name, Role::Child); }));
    Endpoint reuse(name, Role::Parent);
}

void run_order(const char* executable, const std::string& name) {
    Endpoint parent(name, Role::Parent);
    support::Worker child(executable, "echo", name);
    CHECK(parent.wait_ready(3s) == Status::Ok);
    CHECK(parent.peer().pid == child.id());
    test::transmit(parent, 19);
    test::verify(parent, 47);
    CHECK(child.join() == 0);
}

void run_child_crash(const char* executable, const std::string& name) {
    Endpoint parent(name, Role::Parent, crash_options);
    support::Worker child(executable, "exit", name);
    shmipc::MessageInfo info;
    CHECK(parent.receive({}, info, 3s) == Status::Ok);
    CHECK(parent.peer().pid == child.id());
    const auto start = Clock::now();
    CHECK(parent.receive({}, info, 3s) == Status::PeerDisconnected);
    const auto elapsed = Clock::now() - start;
    CHECK(elapsed < 1s);
    CHECK(parent.state() == shmipc::State::Drained);
    // Leave the child unreaped until the watchdog has detected its exit.
    CHECK(child.join() == 73);
    CHECK(parent.send({}) == Status::PeerDisconnected);
    std::printf("Empty receive including worker delay, %.3f ms\n",
                std::chrono::duration<double, std::milli>(elapsed).count());
}

void run_survivor(const std::string& name) {
    Endpoint report(name + "_report", Role::Child);
    Endpoint child(name, Role::Child, crash_options);
    CHECK(child.wait_ready(3s) == Status::Ok);
    for (std::size_t i = 0; i < shmipc::ResponseRing::capacity; ++i) {
        CHECK(child.try_send({}) == Status::Ok);
    }
    CHECK(child.try_send({}) == Status::Full);
    CHECK(report.send({}, 3s) == Status::Ok);
    CHECK(child.send({}, 3s) == Status::PeerDisconnected);
    CHECK(child.state() == shmipc::State::PeerDead);
    shmipc::MessageInfo info{};
    CHECK(child.receive({}, info) == Status::PeerDisconnected);
    CHECK(child.state() == shmipc::State::Drained);
    CHECK(report.send({}, 3s) == Status::Ok);
}

void run_parent_crash(const char* executable, const std::string& name) {
#ifndef _WIN32
    // Reap the surviving grandchild after its actual parent has been killed.
    CHECK(prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0) == 0);
#endif
    Endpoint report(name + "_report", Role::Parent);
    support::Worker parent(executable, "owner", name);
    shmipc::MessageInfo info{};
    CHECK(report.receive({}, info, 5s) == Status::Ok);
    CHECK(info.sequence == 1);
    std::this_thread::sleep_for(20ms);
    const auto start = Clock::now();
    parent.terminate();
    CHECK(parent.join() != 0);
    CHECK(report.receive({}, info, 3s) == Status::Ok);
    const auto elapsed = Clock::now() - start;
    CHECK(info.sequence == 2 && elapsed < 1s);
    std::printf("Parent termination through blocked send and report, %.3f ms\n",
                std::chrono::duration<double, std::milli>(elapsed).count());
    CHECK(report.receive({}, info, 3s) == Status::PeerDisconnected);
#ifndef _WIN32
    int status{};
    const auto pid = static_cast<pid_t>(report.peer().pid);
    CHECK(waitpid(pid, &status, 0) == pid);
    CHECK(WIFEXITED(status) && WEXITSTATUS(status) == 0);
#endif
}

} // namespace test

int main(int argc, char** argv) {
    CHECK(argc == 2 || argc == 3);
    const std::string_view mode(argv[1]);
    const std::string name = argc == 3 ? argv[2] : support::unique_name();
    if (mode == "echo") {
        Endpoint child(name, Role::Child);
        test::verify(child, 19);
        test::transmit(child, 47);
    } else if (mode == "exit") {
        Endpoint child(name, Role::Child, test::crash_options);
        CHECK(child.send({}) == Status::Ok);
        std::this_thread::sleep_for(20ms);
        std::_Exit(73);
    } else if (mode == "owner") {
        Endpoint parent(name, Role::Parent, test::crash_options);
        support::Worker child(argv[0], "survivor", name);
        CHECK(parent.wait_ready(3s) == Status::Ok);
        std::this_thread::sleep_for(10s);
        return 1;
    } else if (mode == "survivor") {
        test::run_survivor(name);
    } else {
        if (mode == "order") {
            test::run_order(argv[0], name);
        } else if (mode == "child_crash") {
            test::run_child_crash(argv[0], name);
        } else {
            CHECK(mode == "parent_crash");
            test::run_parent_crash(argv[0], name);
        }
        test::check_released(name);
    }
}
