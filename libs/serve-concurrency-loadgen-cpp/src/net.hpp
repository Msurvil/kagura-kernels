#pragma once

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <sys/socket.h>
#endif

#include <chrono>
#include <cstddef>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace loadgen::net {

#ifdef _WIN32
using Handle = SOCKET;
using Length = int;
constexpr auto invalid = INVALID_SOCKET;
#else
using Handle = int;
using Length = socklen_t;
constexpr auto invalid = -1;
#endif

using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;

struct Address {
    sockaddr_storage storage{};
    Length length{};
};

std::vector<Address> resolve(const std::string& host, const std::string& port);
std::size_t open_sockets();
std::chrono::nanoseconds thread_cpu();

class Socket {
public:
    explicit Socket(Handle fd);
    Socket(Socket&& other) noexcept;
    Socket(const Socket&) = delete;
    Socket& operator=(const Socket&) = delete;
    ~Socket();

    static Socket connect(const std::vector<Address>& addresses, Deadline until);
    static Socket listen_loopback(unsigned short& port);
    std::optional<Socket> accept(Deadline until) const;
    void send_all(std::string_view bytes, Deadline until) const;
    std::size_t receive(std::span<char> buffer, Deadline until) const;
private:
    void configure() const;
    bool wait(short events, Deadline until) const;
    Handle fd_;
};

} // namespace loadgen::net
