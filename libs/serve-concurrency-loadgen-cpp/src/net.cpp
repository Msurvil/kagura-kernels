#include "net.hpp"

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <ctime>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>

namespace loadgen::net {
namespace {
std::atomic_size_t live{0};

#ifdef _WIN32
void startup() {
    struct Winsock {
        Winsock() {
            WSADATA info{};
            if (WSAStartup(MAKEWORD(2, 2), &info) != 0) throw std::runtime_error("WSAStartup failed");
        }
        ~Winsock() { WSACleanup(); }
    };
    static Winsock instance;
}
int last_error() { return WSAGetLastError(); }
bool interrupted(int code) { return code == WSAEINTR; }
bool pending(int code) { return code == WSAEWOULDBLOCK || code == WSAEINPROGRESS; }
#else
void startup() {}
int last_error() { return errno; }
bool interrupted(int code) { return code == EINTR; }
bool pending(int code) { return code == EAGAIN || code == EWOULDBLOCK || code == EINPROGRESS; }
#endif

[[noreturn]] void timeout() { throw std::runtime_error("socket deadline exceeded"); }

void check_deadline(Deadline until) {
    if (Clock::now() >= until) timeout();
}

} // namespace

std::size_t open_sockets() { return live.load(); }

std::chrono::nanoseconds thread_cpu() {
#ifdef _WIN32
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) return {};
    const auto ticks = [](FILETIME t) {
        return (static_cast<unsigned long long>(t.dwHighDateTime) << 32) | t.dwLowDateTime;
    };
    return std::chrono::nanoseconds((ticks(kernel) + ticks(user)) * 100);
#else
    timespec t{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &t) != 0) return {};
    return std::chrono::seconds(t.tv_sec) + std::chrono::nanoseconds(t.tv_nsec);
#endif
}

std::vector<Address> resolve(const std::string& host, const std::string& port) {
    startup();
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    hints.ai_flags = AI_NUMERICSERV;
    addrinfo* head = nullptr;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &head) != 0)
        throw std::runtime_error("host resolution failed");
    std::unique_ptr<addrinfo, decltype(&freeaddrinfo)> guard(head, &freeaddrinfo);
    std::vector<Address> result;
    for (auto* p = head; p; p = p->ai_next) {
        Address a;
        if (p->ai_addrlen > sizeof(a.storage)) continue;
        std::memcpy(&a.storage, p->ai_addr, p->ai_addrlen);
        a.length = static_cast<Length>(p->ai_addrlen);
        result.push_back(a);
    }
    if (result.empty()) throw std::runtime_error("no TCP addresses");
    return result;
}

Socket::Socket(Handle fd) : fd_(fd) {
    if (fd == invalid) throw std::runtime_error("socket creation failed");
    ++live;
}

Socket::Socket(Socket&& other) noexcept : fd_(std::exchange(other.fd_, invalid)) {}

Socket::~Socket() {
    if (fd_ == invalid) return;
#ifdef _WIN32
    shutdown(fd_, SD_BOTH);
    closesocket(fd_);
#else
    shutdown(fd_, SHUT_RDWR);
    close(fd_);
#endif
    --live;
}

void Socket::configure() const {
#ifdef _WIN32
    u_long enabled = 1;
    if (ioctlsocket(fd_, FIONBIO, &enabled) != 0)
#else
    const auto flags = fcntl(fd_, F_GETFL, 0);
    if (flags < 0 || fcntl(fd_, F_SETFL, flags | O_NONBLOCK) < 0)
#endif
        throw std::runtime_error("cannot set nonblocking mode");
    const int one = 1;
    if (setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one)) != 0)
        throw std::runtime_error("cannot set TCP_NODELAY");
}

bool Socket::wait(short events, Deadline until) const {
    for (;;) {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(until - Clock::now());
        if (left.count() <= 0) return false;
        const auto ms = static_cast<int>(std::min<long long>(left.count(), INT_MAX));
#ifdef _WIN32
        WSAPOLLFD entry{fd_, events, 0};
        const int rc = WSAPoll(&entry, 1, ms);
#else
        pollfd entry{fd_, events, 0};
        const int rc = poll(&entry, 1, ms);
#endif
        if (rc < 0 && interrupted(last_error())) continue;
        if (rc < 0 || (entry.revents & POLLNVAL)) throw std::runtime_error("socket poll failed");
        // HUP may accompany readable data. Let recv or SO_ERROR determine the outcome.
        return rc > 0;
    }
}

Socket Socket::connect(const std::vector<Address>& addresses, Deadline until) {
    for (const auto& addr : addresses) {
        check_deadline(until);
        const auto fd = socket(addr.storage.ss_family, SOCK_STREAM, IPPROTO_TCP);
        if (fd == invalid) continue;
        Socket s(fd);
        s.configure();
        if (::connect(fd, reinterpret_cast<const sockaddr*>(&addr.storage), addr.length) == 0)
            return s;
        const auto code = last_error();
        if (!pending(code) && !interrupted(code)) continue;
        if (!s.wait(POLLOUT, until)) timeout();
        int error = 0;
        Length length = sizeof(error);
        if (getsockopt(fd, SOL_SOCKET, SO_ERROR, reinterpret_cast<char*>(&error), &length) == 0 &&
            error == 0) return s;
    }
    throw std::runtime_error("TCP connect failed");
}

Socket Socket::listen_loopback(unsigned short& port) {
    startup();
    Socket listener(socket(AF_INET, SOCK_STREAM, IPPROTO_TCP));
    listener.configure();
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (bind(listener.fd_, reinterpret_cast<const sockaddr*>(&addr), sizeof(addr)) != 0 ||
        listen(listener.fd_, SOMAXCONN) != 0)
        throw std::runtime_error("loopback listen failed");
    Length length = sizeof(addr);
    if (getsockname(listener.fd_, reinterpret_cast<sockaddr*>(&addr), &length) != 0)
        throw std::runtime_error("loopback address failed");
    port = ntohs(addr.sin_port);
    return listener;
}

std::optional<Socket> Socket::accept(Deadline until) const {
    if (!wait(POLLIN, until)) return {};
    const auto fd = ::accept(fd_, nullptr, nullptr);
    if (fd == invalid) {
        const auto code = last_error();
        if (pending(code) || interrupted(code)) return {};
        throw std::runtime_error("accept failed");
    }
    Socket s(fd);
    s.configure();
    return s;
}

void Socket::send_all(std::string_view bytes, Deadline until) const {
    while (!bytes.empty()) {
        check_deadline(until);
        const auto n = std::min<std::size_t>(bytes.size(), INT_MAX);
#ifdef _WIN32
        const auto sent = send(fd_, bytes.data(), static_cast<int>(n), 0);
#else
        const auto sent = send(fd_, bytes.data(), n, MSG_NOSIGNAL);
#endif
        if (sent > 0) {
            bytes.remove_prefix(static_cast<std::size_t>(sent));
            continue;
        }
        if (sent == 0) throw std::runtime_error("socket closed during send");
        const auto code = last_error();
        if (interrupted(code)) continue;
        if (!pending(code)) throw std::runtime_error("socket send failed");
        if (!wait(POLLOUT, until)) timeout();
    }
}

std::size_t Socket::receive(std::span<char> buffer, Deadline until) const {
    for (;;) {
        check_deadline(until);
#ifdef _WIN32
        const auto n = recv(fd_, buffer.data(), static_cast<int>(buffer.size()), 0);
#else
        const auto n = recv(fd_, buffer.data(), buffer.size(), 0);
#endif
        if (n >= 0) return static_cast<std::size_t>(n);
        const auto code = last_error();
        if (interrupted(code)) continue;
        if (!pending(code)) throw std::runtime_error("socket receive failed");
        if (!wait(POLLIN, until)) timeout();
    }
}

} // namespace loadgen::net
