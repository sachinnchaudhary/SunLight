#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#include "common/status.h"
#include "trajectory/core/types.h"

namespace sunlight::trajectory::node {
    inline uint64_t NowMs() {
        return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::milliseconds>(
                                   std::chrono::steady_clock::now().time_since_epoch())
                                   .count());
    }

// GCC 13 at -O3 mistakes slots[] for the atomic in front of it when Push
// is inlined into a caller (-Wstringop-overflow, a false positive: slots
// has N elements and the index is masked to N). Silenced for Ring only.
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wstringop-overflow"
#endif
    template <typename T, uint32_t N>
    struct Ring {
       static_assert(std::atomic<uint64_t>::is_always_lock_free, "needs lock-free atomics in shm");
       alignas(64) std::atomic<uint64_t> head{0};
       alignas(64) std::atomic<uint64_t> tail{0};
       T slots[N];

       bool Push(const T& v) {
        const uint64_t t = tail.load(std::memory_order_relaxed);
        if (t - head.load(std::memory_order_acquire) == N) return false;
        slots[t & (N - 1)] = v;
        tail.store(t+1, std::memory_order_release);
        return true;
       }
       bool Pop(T* v) {
        const uint64_t h = head.load(std::memory_order_relaxed);
        if (h == tail.load(std::memory_order_acquire)) return false;
        *v = slots[h & (N -1)];
        head.store(h + 1, std::memory_order_release);
        return true;
       }
    };
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC diagnostic pop
#endif

    enum class Op : uint8_t {
        kOpen,
        kAppend,
        kRecordTokens,
        kSeal,
        kOpenGroup,
        kPause,
        kResume,
        kFinish,
        kSetWeightVersion,
        kRecompute,
        kQuery,
        kAttach,       // an engine joins one GPU and gets the daemon's KV pool there
        kSlots,        // the session's page table on its GPU
        kEventHandle,  // one of a GPU's interprocess "layer ready" events
        kHandoff,      // prefill done: park it and resume it on a decode GPU
        kPlace,        // where a turn should run (changes nothing): traj (0 = new), value = its new tokens
    };

    constexpr uint32_t kMaxIds = 64;
    constexpr uint32_t kMaxTokens = 256;
    constexpr uint32_t kMaxStale = 256;

    struct Request {
        uint64_t seq = 0;
        Op op = Op::kQuery;
        TrajId traj = 0;
        uint64_t value = 0;
        uint32_t gpu = UINT32_MAX;
        uint32_t count = 0;
        uint64_t ids[kMaxIds];
        int32_t tokens[kMaxTokens];  // token ids -- or raw bytes (IPC handles) for Attach / Pause
    };

    struct Reply {
        uint64_t seq = 0;
        StatusCode code = StatusCode::kOk;
        char msg[96] = {};
        uint64_t value = 0;
        uint32_t gpu = UINT32_MAX;
        TrajState state = TrajState::kFinished;
        uint8_t needs_recompute = 0;
        uint32_t count = 0;        // entries used in ids / spans
        uint64_t ids[kMaxStale];   // SetWeightVersion: the stale trajectories
        VersionSpan spans[kMaxIds];
    };

    // Daemon -> engine: layer `layer` of `block` is restored on `gpu`; run its
    // compute once `event` (opened from EventHandle) has fired.
    struct Note {
        static constexpr uint8_t kLayerReady = 0;  // layer `layer` of `block` landed: wait on `event`
        static constexpr uint8_t kStale = 1;       // trajectory `block` crossed max_staleness on `gpu`:
                                                   // take it out of the batch now, then Recompute it
        uint32_t gpu = 0;
        uint32_t layer = 0;
        BlockId block = 0;
        uint32_t event = 0;
        uint8_t kind = kLayerReady;
    };

    struct Channel {
        Ring<Request, 64> requests;
        Ring<Reply, 64> replies;
        Ring<Note, 1024> notes;  // daemon -> engine: read them (a full ring stalls restores)
        alignas(64) std::atomic<uint64_t> client_beat_ms{0};
        alignas(64) std::atomic<uint64_t> daemon_beat_ms{0};
    };
}

