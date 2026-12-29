#include "test.hpp"

using namespace std::chrono_literals;
using shmipc::Endpoint;
using shmipc::Role;
using shmipc::State;
using shmipc::Status;

int main() {
    shmipc::MessageInfo info{};
    {
        Endpoint alone(support::unique_name(), Role::Parent, {1ms, 200ms, 50ms});
        CHECK(alone.state() == State::Ready);
        CHECK(alone.wait_ready(1s) == Status::PeerDisconnected);
        CHECK(alone.state() == State::PeerDead);
        CHECK(alone.receive({}, info) == Status::PeerDisconnected);
        CHECK(alone.state() == State::Drained);
    }
    {
        const auto name = support::unique_name();
        Endpoint observer(name, Role::Parent);
        {
            Endpoint peer(name, Role::Child);
            CHECK(observer.wait_ready(1s) == Status::Ok);
            CHECK(peer.wait_ready(1s) == Status::Ok);
            CHECK(observer.state() == State::Alive);
            const auto epoch = observer.peer().heartbeat;
            CHECK(test::eventually([&] { return observer.peer().heartbeat > epoch; }, 1s));
            for (std::size_t i = 0; i < shmipc::RequestRing::capacity; ++i) {
                CHECK(observer.try_send({}) == Status::Ok);
            }
            CHECK(observer.try_send({}) == Status::Full);
            CHECK(observer.send({}, 2ms) == Status::TimedOut);
            const std::byte marker{42};
            CHECK(peer.send({&marker, 1}) == Status::Ok);
            CHECK(peer.send({}) == Status::Ok);
        }
        CHECK(test::eventually([&] { return observer.state() == State::PeerDead; }, 1s));
        CHECK(observer.send({}) == Status::PeerDisconnected);
        CHECK(observer.receive({}, info) == Status::BufferTooSmall);
        CHECK(info.size == 1 && info.sequence == 1);
        std::byte result{};
        CHECK(observer.receive({&result, 1}, info) == Status::Ok);
        CHECK(result == std::byte{42});
        CHECK(observer.receive({}, info) == Status::Ok);
        CHECK(info.sequence == 2 && info.size == 0);
        CHECK(observer.receive({}, info) == Status::PeerDisconnected);
        CHECK(observer.state() == State::Drained);
        CHECK(observer.try_receive({}, info) == Status::PeerDisconnected);
    }
    {
        // Both roles have the same live PID. Only missing pulses can trigger this.
        const auto name = support::unique_name();
        Endpoint observer(name, Role::Parent, {2ms, 50ms, 2s});
        Endpoint slow(name, Role::Child, {500ms, 2s, 2s});
        CHECK(observer.wait_ready(1s) == Status::Ok);
        CHECK(slow.wait_ready(1s) == Status::Ok);
        const auto start = std::chrono::steady_clock::now();
        CHECK(observer.receive({}, info, 1s) == Status::PeerDisconnected);
        CHECK(std::chrono::steady_clock::now() - start < 1s);
        CHECK(observer.state() == State::Drained);
    }
}
