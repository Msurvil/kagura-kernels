#include "test.hpp"

using namespace std::chrono_literals;
using shmipc::Endpoint;
using shmipc::Role;
using shmipc::Status;

int main() {
    for (const std::string& name : {std::string{}, std::string("bad/name"),
                                  std::string("bad\0suffix", 10), std::string(129, 'a')}) {
        CHECK(test::throws([&] { Endpoint rejected(name, Role::Parent); }));
    }
    const auto name = support::unique_name();
    CHECK(test::throws([&] { Endpoint missing(name, Role::Child); }));
    CHECK(test::throws([&] { Endpoint bad(name, Role::Parent, {0ms, 100ms, 1s}); }));
    CHECK(test::throws([&] { Endpoint bad(name, Role::Parent, {2ms, 2ms, 1s}); }));
    CHECK(test::throws([&] { Endpoint bad(name, Role::Parent, {2ms, 100ms, 0ms}); }));

    for (int pass = 0; pass < 3; ++pass) {
        {
            Endpoint owner(name, Role::Parent);
            CHECK(test::throws([&] { Endpoint duplicate(name, Role::Parent); }));
            CHECK(owner.wait_ready(0ms) == Status::TimedOut);
            CHECK(owner.try_send({}) == Status::NotReady);
            std::array<std::byte, shmipc::RequestRing::payload_bytes + 1> oversized{};
            CHECK(owner.send(oversized, 0ms) == Status::PayloadTooLarge);
            CHECK(owner.peer().state == shmipc::State::Init);
            Endpoint peer(name, Role::Child);
            CHECK(test::throws([&] { Endpoint duplicate(name, Role::Child); }));
            CHECK(owner.wait_ready(2s) == Status::Ok);
            CHECK(peer.wait_ready(2s) == Status::Ok);
            CHECK(owner.peer().pid != 0 && owner.peer().pid == peer.peer().pid);

            shmipc::MessageInfo info;
            CHECK(peer.receive({}, info, 1ms) == Status::TimedOut);
            CHECK(owner.send({}) == Status::Ok);
            CHECK(peer.receive({}, info) == Status::Ok);
            CHECK(info.size == 0 && info.sequence == 1);
        }
        CHECK(test::throws([&] { Endpoint missing(name, Role::Child); }));
    }
    {
        Endpoint alone(name, Role::Parent);
    }
    Endpoint recreated(name, Role::Parent);
}
