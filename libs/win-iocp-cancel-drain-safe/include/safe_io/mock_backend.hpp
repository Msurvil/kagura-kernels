#pragma once

#include "safe_io/slot_table.hpp"

namespace safe_io {

enum class MockPoint { issued, cancel_requested };
enum class MockResult { honor_cancel, force_success, force_abort };

// Caller-driven packets allow reproducible completion ordering. A hook may
// deliver a packet synchronously, or rendezvous with another test thread.
class MockBackend final : public Backend {
public:
    using Hook = void (*)(void*, MockBackend&, MockPoint, Ticket) noexcept;
    explicit MockBackend(Hook hook = nullptr, void* context = nullptr) noexcept;
    ~MockBackend() override;

    bool complete_one(std::uint32_t slot, MockResult = MockResult::honor_cancel) noexcept;

private:
    struct Job;
    void start(std::uint32_t) override;
    std::uint32_t issue(Request) noexcept override;
    void cancel(std::uint32_t) noexcept override;
    void begin_drain() noexcept override;
    void stop() noexcept override {}

    Hook hook_;
    void* context_;
    std::uint32_t capacity_ = 0;
    std::unique_ptr<Job[]> jobs_;
};

} // namespace safe_io
