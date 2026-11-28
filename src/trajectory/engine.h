#pragma once

// The Trajectory Engine: the one object an inference engine talks to, for
// one GPU. It owns the Policy (decisions), the host and SSD tiers, the two
// Movers and the copy Pipeline, and wires them together. The inference
// engine reports session events and calls Tick() from its scheduler loop;
// before running a layer of a resuming session it asks LayerReady() (or
// waits on LayerEvent() on the GPU).
//
// Threading: call everything from one thread (the scheduler). Copies run on
// the Pipeline's own two threads.

#include <cstdint>
#include <memory>
#include <vector>

#include "common/status.h"
#include "store/disk/disk_backend.h"
#include "trajectory/core/policy.h"
#include "trajectory/tier/host_tier.h"
#include "trajectory/tier/mover.h"
#include "trajectory/tier/pipeline.h"

namespace sunlight::trajectory {

struct EngineConfig {
  PolicyConfig policy;     // layout, HBM / host budgets, max copies in flight
  store::DiskConfig disk;  // disk.path empty = no SSD tier
  int host_numa = -1;      // socket whose DRAM holds the host tier (-1 = no placement)
};

class TrajectoryEngine {
 public:
  using DeviceFactory = trajectory::DeviceFactory;

  static Status Create(EngineConfig config, const DeviceFactory& make_device,
                       std::unique_ptr<TrajectoryEngine>* out);
  ~TrajectoryEngine();
  TrajectoryEngine(const TrajectoryEngine&) = delete;
  TrajectoryEngine& operator=(const TrajectoryEngine&) = delete;

  // ---- session events ----
  // Open and Append grow HBM use; past the budget, parked sessions' clean
  // layers are freed to make room (never active ones, never unclean ones).
  // prefix: sealed blocks (ids of Sealed sessions) this session starts with.
  Status Open(TrajId id, uint64_t tokens, const std::vector<BlockId>& prefix = {});
  Status Append(TrajId id, uint64_t tokens);
  // Tool call started: write-through begins. kv_written: an event recorded
  // on the compute stream right after this session's last KV write (CUDA:
  // cudaEvent_t), so write-through never copies a page still being written.
  // Pass nullptr only if that write is already complete (stream synced).
  Status Pause(TrajId id, void* kv_written = nullptr);
  Status Resume(TrajId id);  // observation arrived: restore starts; Busy = queued (oldest KV version first)
  // Done (e.g. handed to the trainer): all its KV is freed now. spans
  // (optional): which weight version was live for which tokens.
  Status Finish(TrajId id, std::vector<VersionSpan>* spans = nullptr);
  // This session's KV becomes a shared prefix others can Open on (whole pages only).
  Status Seal(TrajId id) { return policy_.Seal(id); }
  // RL: G rollouts sharing one prompt (GRPO). The prompt's KV is stored and
  // moved once, freed when the last member finishes. See Policy::OpenGroup.
  Status OpenGroup(TrajId prompt, uint64_t prompt_tokens, const std::vector<TrajId>& members) {
    return FitHbm(policy_.OpenGroup(prompt, prompt_tokens, members));
  }
  // Members still running; 0 = the whole group is done: hand it to the trainer.
  size_t GroupRunning(TrajId prompt) const { return policy_.GroupRunning(prompt); }
  // In-place weight upload done: new weights are live. Returns the sessions
  // whose KV just crossed max_staleness. Parked ones lost their KV already;
  // active ones are now kStale (Append refused): take them out of the batch
  // this step, then Recompute or Finish them.
  std::vector<TrajId> SetWeightVersion(uint64_t v) {
    std::vector<TrajId> stale = policy_.SetWeightVersion(v);
    Tick();
    return stale;
  }
  uint64_t weight_version() const { return policy_.weight_version(); }
  // A stale session (out of the batch) or one whose KV was dropped: reset
  // its KV from *from_token on to the current weights; re-prefill those
  // tokens once it is active. Busy: Tick and retry. See Policy::Recompute.
  Status Recompute(TrajId id, uint64_t* from_token = nullptr) {
    return FitHbm(policy_.Recompute(id, from_token));
  }

  // Drive the copies: hand out new work, collect what finished, repeat.
  // wait=true blocks until at least one copy finishes (if any are flying).
  // Returns the number of copies finished.
  size_t Tick(bool wait = false);
  // Tick until nothing is queued or in flight.
  void WaitIdle();

  // ---- queries ----
  bool LayerReady(TrajId id, uint32_t layer) const { return policy_.LayerInHbm(id, layer); }
  // GPU-side readiness of one *block's* layer (CUDA: a cudaEvent_t) once its
  // restore is queued. A session on a shared prefix reads several blocks:
  // wait on the event of each one in BlocksOf(id). nullptr if none (not
  // restored, or not queued yet: then wait for LayerReady).
  void* LayerEvent(BlockId block, uint32_t layer) const { return device_->ReadyEvent(block, layer); }
  const std::vector<BlockId>* BlocksOf(TrajId id) const { return policy_.BlocksOf(id); }
  TrajState StateOf(TrajId id) const { return policy_.StateOf(id); }
  const std::vector<VersionSpan>* SpansOf(TrajId id) const { return policy_.SpansOf(id); }
  bool NeedsRecompute(TrajId id) const { return policy_.NeedsRecompute(id); }
  const Policy::Stats& stats() const { return policy_.stats(); }
  const KvLayout& layout() const { return config_.policy.layout; }

 private:
  explicit TrajectoryEngine(EngineConfig config);
  Status After(Status s);   // every event: pump right away
  Status FitHbm(Status s);  // Open/Append: reclaim if past the HBM budget, then pump

  // Declared in build order; destroyed in reverse (Pipeline stops first).
  EngineConfig config_;
  Policy policy_;
  std::unique_ptr<HostTier> host_;
  std::unique_ptr<store::DiskBackend> disk_;
  std::unique_ptr<DeviceKv> device_;
  std::unique_ptr<Mover> down_, up_;
  std::unique_ptr<Pipeline> pipeline_;
};

}  // namespace sunlight::trajectory
