#pragma once

#include <vector>
#include <utility>
#include <cstdint>
#include <functional>
#include <string>

#include "common/status.h"

namespace sunlight::trajectory {

    using TrajId = uint64_t;
    using BlockId = uint64_t;

    struct KvLayout {
        uint32_t num_layers = 0;
        uint32_t page_tokens = 16;
        uint64_t bytes_per_token_layer = 0;
        uint32_t head_layers = 0;

        uint64_t PageBytes() const {return bytes_per_token_layer * page_tokens; }
        uint64_t BytesPerToken() const {return bytes_per_token_layer * num_layers; }
        uint32_t PagesFor(uint64_t tokens) const {
            return static_cast<uint32_t>((tokens + page_tokens - 1) / page_tokens);
        }

        uint64_t Bytes(uint64_t tokens) const {
            return uint64_t{PagesFor(tokens)} * PageBytes() * num_layers;
        }
        bool IsHead(uint32_t layer) const {return layer < head_layers;}

    };

    enum class Tier: uint8_t {
        kHbm,
        kHost,
        kDisk,
    };

    const char* TierName(Tier t);

    enum class CopyState : uint8_t {kNone , kCopying, kClean};

    // RL: the weight version that was live while tokens [first_token, next
    // span's first_token) entered the trajectory. One span per weight update
    // during its life; recomputing KV never rewrites it (a token sampled
    // under v5 stays a v5 sample). Pair with the logprobs recorded at sampling
    // and the trainer's own loss mask (tool observations are appended too).
    struct VersionSpan {
        uint64_t first_token = 0;
        uint64_t version = 0;
        bool operator==(const VersionSpan&) const = default;
    };

    enum class TrajState: uint8_t {
        kActive,
        kParked,
        kRestoring,
        kFinished,
        kStale,  // RL: its KV crossed max_staleness while in use; Recompute or Finish it
    };

    const char* TrajStateName(TrajState s);

    struct ChunkKey {
        TrajId traj = 0;
        uint32_t layer = 0;
        uint32_t first_page = 0;
        uint32_t num_pages = 0;

        bool operator == (const ChunkKey&) const = default;

        std::string ToString() const {
            return "traj/" + std::to_string(traj) + "/l" + std::to_string(layer) + "/p" +
            std::to_string(first_page) + "+" + std::to_string(num_pages);

        }
    };

    inline const char* TierName(Tier t) {
        switch(t) {
            case Tier::kHbm: return "hbm";
            case Tier::kHost: return "host";
            case Tier::kDisk: return "disk";
        }
        return "?";
    }
    inline const char* TrajStateName(TrajState s) {
        switch(s) {
            case TrajState::kActive: return "active";
            case TrajState::kParked: return "parked";
            case TrajState::kRestoring: return "restoring";
            case TrajState::kFinished: return "finished";
            case TrajState::kStale: return "stale";
        }
        return "?";
    }
}

template <>
struct std::hash<sunlight::trajectory::ChunkKey> {
    size_t operator() (const sunlight::trajectory::ChunkKey& k) const noexcept {
        uint64_t h = k.traj * 0x9E3779B97F4A7C15ull;
        h ^= (uint64_t{k.layer} << 40) ^ (uint64_t{k.first_page} << 8) ^ k.num_pages;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};

