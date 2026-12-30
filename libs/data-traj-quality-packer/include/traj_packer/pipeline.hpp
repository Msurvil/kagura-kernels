#pragma once

#include "traj_packer/audit.hpp"
#include "traj_packer/packing.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace traj_packer {

struct Config {
    Policy policy{};
    std::size_t window_size = 1024; // number of accepted trajectories per FFD pass
    Token pad_id = 0;
};

// Callbacks run synchronously. All borrowed spans expire when the callback returns.
class Sink {
public:
    virtual ~Sink() = default;
    virtual void accepted(const Trajectory& trajectory, Score score) = 0;
    virtual void rejected(const Trajectory& trajectory, Score score) = 0;
    virtual void packed(const PackedBin& bin) = 0;
};

class Pipeline {
public:
    Pipeline(Config config, Sink& sink);
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    void push(const Trajectory& trajectory);
    // Flush the last window. Repeated calls return the same completed audit.
    [[nodiscard]] Audit finish();

private:
    struct Pending {
        Document source;
        std::size_t offset;
    };

    enum class State { ready, busy, finished };

    void enter();
    void flush();
    void emit(std::span<const Placement> placements);

    Config config_;
    Sink& sink_;
    Scorer scorer_;
    FfdPlanner planner_;
    State state_ = State::ready;
    Audit audit_;

    std::vector<Pending> pending_;
    std::vector<std::uint32_t> lengths_;
    std::vector<Token> tokens_;
    std::vector<std::uint8_t> losses_;

    std::vector<Token> input_ids_;
    std::vector<std::uint32_t> position_ids_;
    std::vector<std::int32_t> doc_ids_;
    std::vector<std::uint8_t> loss_mask_;
    std::vector<std::uint32_t> cu_seqlens_;
    std::vector<Document> documents_;
};

} // namespace traj_packer
