#pragma once

// The turn scheduler: which GPU runs a trajectory's next piece of work.
//
// A GPU's role is what it is doing; new work joins a GPU already in its
// phase. No prediction -- every input is a count the daemon already has.
//
//   COLD (new trajectory, GRPO prompt, long observation, recompute):
//     1. a prefill GPU on the home socket with room       -> join it
//     2. a prefill GPU on the other socket with room      -> join it
//     3. an idle GPU                                      -> it becomes prefill
//     4. the decode GPU with the fewest decodes           -> it becomes prefill
//        (no new decodes go there; its running ones finish their turns)
//   WARM (tool returned, N new tokens): N > t_local -> COLD, else DECODE
//   DECODE:
//     1. its KV is all in HBM on a decode GPU with room  -> stay (zero copies)
//     2. a decode GPU on the home socket with room       -> restore there
//     3. a decode GPU on the other socket with room      -> restore there
//     4. an idle GPU                                     -> it becomes decode
//     5. none                                            -> queue
//   ROLES: a prefill GPU with no prefill for idle_ms goes back to decode only
//     if it has decodes AND every decode GPU is full (else idle: its sessions
//     resume on the decode GPUs); a decode GPU with no decodes for idle_ms
//     goes idle; no role changes within min_role_ms.
//   (DECODE 1-3 with decode_spread, the default: stay only while not more than
//     rebalance_slack decodes above the least loaded; else the FEWEST decodes.)
// "Room": HBM for what is not already there, plus a prefill-token budget
// (prefill) or a decode cap (decode). Prefill work spreads to the prefill GPU
// with the least queued; decodes pack onto the busiest decode GPU with room.

#include <cstdint>
#include <vector>

namespace sunlight::trajectory::node {

struct SchedulerConfig {
  uint64_t t_local = 2048;          // warm observation tokens the decode GPU prefills itself
  uint64_t prefill_budget = 16384;  // queued prefill tokens before a prefill GPU is full
  uint32_t decode_cap = 64;         // decodes per GPU before it is full
  uint64_t idle_ms = 2000;          // no work in its role this long: step back
  uint64_t min_role_ms = 500;       // no flapping
  // Decodes go to the decode GPU with the FEWEST (spread: every rollout GPU's
  // bandwidth in use) or the MOST (pack: fewer GPUs busy, bigger batches).
  bool decode_spread = true;
  // A session stays on the GPU holding its KV (zero copies) only while that GPU
  // has at most this many decodes more than the least loaded decode GPU;
  // beyond it, the session moves (its KV is copied, ~tens of ms over NVLink),
  // so an imbalance can't freeze in place. With decode_spread only.
  uint32_t rebalance_slack = 4;
};

enum class Role : uint8_t { kIdle, kPrefill, kDecode };

// What the daemon knows about one GPU right now.
struct GpuLoad {
  uint32_t arena = 0;           // its socket
  bool attached = false;        // an engine process serves it
  uint64_t hbm_free = 0;        // bytes
  uint32_t decodes = 0;         // sessions decoding there
  uint64_t prefill_tokens = 0;  // prefill work queued there
};

// One piece of work to place.
struct Ask {
  static constexpr uint32_t kAnyArena = UINT32_MAX;
  uint32_t home_arena = kAnyArena;  // where its KV lives below HBM (any for a new one)
  uint64_t bytes = 0;               // HBM it needs in full
  std::vector<uint64_t> resident;   // per GPU: bytes of it already there
  uint64_t prefill_tokens = 0;      // prefill work it brings
};

class TurnScheduler {
 public:
  static constexpr uint32_t kNone = UINT32_MAX;

  TurnScheduler(SchedulerConfig config, uint32_t gpus);

  bool Cold(uint64_t new_tokens) const { return new_tokens > config_.t_local; }  // WARM's test
  // COLD. kNone: no GPU can take it now.
  uint32_t PlacePrefill(const std::vector<GpuLoad>& load, const Ask& ask, uint64_t now_ms);
  // DECODE. kNone: queue it. `exclude`: never this GPU (e.g. the prefill GPU it leaves).
  uint32_t PlaceDecode(const std::vector<GpuLoad>& load, const Ask& ask, uint64_t now_ms,
                       uint32_t exclude = kNone);
  // Roles step back when their work has dried up.
  void Tick(const std::vector<GpuLoad>& load, uint64_t now_ms);

  Role role(uint32_t gpu) const { return role_[gpu]; }
  const SchedulerConfig& config() const { return config_; }

 private:
  bool Fits(const GpuLoad& l, const Ask& a, uint32_t gpu) const;  // HBM for what isn't there
  bool CanChange(uint32_t gpu, uint64_t now) const { return now >= since_[gpu] + config_.min_role_ms; }
  void SetRole(uint32_t gpu, Role r, uint64_t now);

  SchedulerConfig config_;
  std::vector<Role> role_;
  std::vector<uint64_t> since_;      // when the current role began
  std::vector<uint64_t> last_work_;  // last time work in its role was placed or seen
};

}  // namespace sunlight::trajectory::node
