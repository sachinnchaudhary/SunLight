#pragma once

// An engine process's handle on the node daemon: the trajectory API, over
// shared memory. One call at a time (call it from the scheduler thread);
// each waits for the daemon's answer. A silent daemon: TransportError.

#include <atomic>
#include <cstdint>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "common/status.h"
#include "trajectory/core/policy.h"
#include "trajectory/node/segment.h"

namespace sunlight::trajectory::node {

class NodeClient {
 public:
  static constexpr uint32_t kAnyGpu = Policy::kAnyGpu;

  static Status Connect(const std::string& node, uint32_t id, std::unique_ptr<NodeClient>* out,
                        uint64_t timeout_ms = 3000);
  ~NodeClient();
  NodeClient(const NodeClient&) = delete;
  NodeClient& operator=(const NodeClient&) = delete;

  Status Open(TrajId id, uint64_t tokens, const std::vector<BlockId>& prefix = {}, uint32_t gpu = kAnyGpu);
  Status Append(TrajId id, uint64_t tokens);
  Status RecordTokens(TrajId id, const std::vector<int32_t>& ids);  // sent in pieces
  Status Seal(TrajId id);
  Status OpenGroup(TrajId prompt, uint64_t prompt_tokens, const std::vector<TrajId>& members,
                   uint32_t gpu = kAnyGpu);
  // fence (optional): an event recorded after the session's last KV write
  // (CUDA: ExportFence); the daemon's write-through waits for it.
  Status Pause(TrajId id, const std::vector<uint8_t>* fence = nullptr);
  // new_tokens: the tool observation's length. With no GPU named the daemon
  // places the turn: a long observation goes to a prefill GPU, a short one
  // runs where it decodes. Query (or the reply's GPU) tells where it went.
  Status Resume(TrajId id, uint32_t gpu = kAnyGpu, uint64_t new_tokens = 0);
  // Prefill done on this GPU: park it (behind `fence`, as Pause) and resume
  // it on a decode GPU the scheduler picks; *gpu says which.
  Status Handoff(TrajId id, const std::vector<uint8_t>* fence = nullptr, uint32_t* gpu = nullptr);
  Status Finish(TrajId id, std::vector<VersionSpan>* spans = nullptr);
  // gpu: the GPU whose in-place upload finished (kAnyGpu: every GPU). Each
  // engine running a trajectory that just went stale also gets a kStale note.
  Status SetWeightVersion(uint64_t v, std::vector<TrajId>* stale = nullptr, uint32_t gpu = kAnyGpu);
  Status Recompute(TrajId id, uint64_t* from_token = nullptr, uint32_t gpu = kAnyGpu);

  struct Info {
    TrajState state = TrajState::kFinished;
    uint32_t gpu = kAnyGpu;
    bool needs_recompute = false;
  };
  Status Query(TrajId id, Info* info);
  // Where a turn of `id` (0 = a new trajectory) with `new_tokens` new tokens
  // should run, as the turn scheduler sees it now; *cold = it is a prefill.
  Status Place(TrajId id, uint64_t new_tokens, uint32_t* gpu, bool* cold);

  // ---- the GPU side (one engine process per GPU) ----
  // Join `gpu` and map the daemon's KV pool there (CUDA: OpenKvPool(*pool_handle)):
  // `slots` pages per layer, laid out [layer][slot][page].
  Status Attach(uint32_t gpu, uint32_t slots, std::vector<uint8_t>* pool_handle);
  // The session's page table on its GPU, prefix first: page i of its KV is
  // at slot (*table)[i] in every layer. Ask again after Open / Append / Resume.
  Status Slots(TrajId id, std::vector<uint32_t>* table);
  // A GPU's interprocess "layer ready" events: open each once (CUDA: OpenReadyEvent).
  Status EventHandle(uint32_t gpu, uint32_t i, std::vector<uint8_t>* handle);
  // Next notice, if any. kLayerReady: wait on its event before running that
  // layer. kStale: that trajectory must leave the batch now (then Recompute).
  // Read these regularly: a full ring stalls the daemon's restores.
  bool NextNote(Note* note);

 private:
  NodeClient(std::unique_ptr<Segment> seg, uint64_t timeout_ms)
      : seg_(std::move(seg)), timeout_ms_(timeout_ms) {}
  Status Call(Request& rq, Reply* rp);
  bool DaemonAlive() const;
  void Beat();

  std::unique_ptr<Segment> seg_;
  uint64_t timeout_ms_;
  uint64_t seq_ = 0;
  std::atomic<bool> stop_{false};
  std::thread beat_;
};

}  // namespace sunlight::trajectory::node