// SPDX-License-Identifier: MIT
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <cstring>
#include <sys/wait.h>
#include <utility>

using namespace win_shm_ring;
using namespace std::chrono_literals;

namespace {
constexpr Config config{8, 64, Mode::framed};
constexpr std::uint32_t trips = 10'000;
using Buffer = std::array<std::byte, 320>;

void respond(const std::string& name) {
    auto requests = ShmRegion::open(name + "_requests");
    auto replies = ShmRegion::open(name + "_replies");
    CHECK(requests.config() == config && replies.config() == config);
    ShmRingConsumer input(requests);
    ShmRingProducer output(replies);
    Buffer buffer{};
    for (std::uint32_t i = 0; i < trips; ++i) {
        const auto read = input.wait_pop(buffer, 5s);
        CHECK(read && read.count >= sizeof(i));
        std::uint32_t sequence = 0;
        std::memcpy(&sequence, buffer.data(), sizeof(sequence));
        CHECK(sequence == i);
        buffer[read.count - 1] ^= std::byte{0xff};
        CHECK(output.wait_push(std::span(buffer).first(read.count), 5s));
    }
    CHECK(input.wait_pop(buffer, 5s).status == Status::closed);
    output.close();
}

void exchange(ShmRegion& requests, ShmRegion& replies) {
    ShmRingProducer output(requests);
    ShmRingConsumer input(replies);
    Buffer request{}, reply{};
    for (std::uint32_t i = 0; i < trips; ++i) {
        const auto size = sizeof(i) + (i * 31U) % 307U;
        request.fill(static_cast<std::byte>(i & 255U));
        std::memcpy(request.data(), &i, sizeof(i));
        const auto message = std::span(request).first(size);
        CHECK(output.wait_push(message, 5s));
        const auto read = input.wait_pop(reply, 5s);
        CHECK(read && read.count == size);
        message.back() ^= std::byte{0xff};
        CHECK(std::equal(message.begin(), message.end(), reply.begin()));
    }
    output.close();
    CHECK(input.wait_pop(reply, 5s).status == Status::closed);
}

void round_trip() {
    const auto name = test::unique_name();
    auto requests = ShmRegion::create(name + "_requests", config);
    auto replies = ShmRegion::create(name + "_replies", config);
    const auto child = fork();
    CHECK(child >= 0);
    if (child == 0) {
        // Drop both inherited views. The child must be able to attach by name
        // and must not unlink the parent's objects when its copies go away.
        {
            auto inherited_requests = std::move(requests);
            auto inherited_replies = std::move(replies);
        }
        _exit(test::run([&] { respond(name); }));
    }

    const auto parent_result = test::run([&] { exchange(requests, replies); });
    int status = 0;
    pid_t reaped;
    do {
        reaped = waitpid(child, &status, 0);
    } while (reaped == -1 && errno == EINTR);
    CHECK(reaped == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
    CHECK(parent_result == 0);
    std::cout << trips << " named shared-memory round trips\n";
}
} // namespace

int main() {
    return test::run(round_trip);
}
