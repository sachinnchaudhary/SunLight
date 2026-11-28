#pragma once

// The Trajectory Engine's hands (T4). Executes the Policy's Actions against
// real memory: GPU KV (through DeviceKv), the host arena, and the SSD (the
// Store's DiskBackend). No decisions here -- those live in Policy.

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common/status.h"
#include "store/disk/disk_backend.h"
#include "trajectory/tier/host_tier.h"
#include "trajectory/core/policy.h"

namespace sunlight::trajectory {

// The inference engine's paged KV in GPU memory, as the mover sees it.
class DeviceKv {
 public:
  virtual ~DeviceKv() = default;
  virtual Status CopyOut(const ChunkKey& c, uint8_t* dst) = 0;       // HBM -> host, done on return
  virtual Status CopyIn(const ChunkKey& c, const uint8_t* src) = 0;  // host -> HBM, may only be queued
  // Every CopyIn of (traj, layer) is queued: mark the layer's ready point
  // (CUDA: an event the compute stream can wait on), then wait for the
  // copies, so their host sources may be reused.
  virtual Status FinishIn(TrajId /*traj*/, uint32_t /*layer*/) { return Status::OK(); }
  virtual void Release(TrajId traj, uint32_t layer) = 0;  // HBM pages reusable
  // Opaque GPU-side "layer landed" handle (CUDA: cudaEvent_t) once its
  // restore is queued; nullptr if none.
  virtual void* ReadyEvent(TrajId /*traj*/, uint32_t /*layer*/) { return nullptr; }
  // Write-through must not read KV the model is still writing: every
  // CopyOut issued from now on waits for `kv_written` (CUDA: a cudaEvent_t
  // recorded on the compute stream after the last KV write). The wait is
  // captured now, so the caller may reuse the event right away.
  virtual Status FenceWrites(void* /*kv_written*/) { return Status::OK(); }
  // Register host memory for full-speed DMA (CUDA: cudaHostRegister).
  virtual void Pin(void* /*p*/, size_t /*len*/) {}
  virtual void Unpin(void* /*p*/) {}
  // GPU -> GPU: the same chunk from `src`'s HBM into this GPU's, queued like
  // CopyIn (FinishIn follows). Devices that can't: NotFound.
  virtual Status CopyPeer(const ChunkKey& /*c*/, DeviceKv& /*src*/) {
    return Status::NotFound("no GPU-to-GPU copy");
  }
};

// Builds the GPU side once the host arena exists (CUDA pins the arena).
using DeviceFactory = std::function<Status(HostTier* host, std::unique_ptr<DeviceKv>* out)>;  // single-GPU engine

class Mover {
 public:
  // hosts: every host arena, indexed by Action::arena (one for the single-GPU engine).
  // peers: every GPU of the node by index, for GPU -> GPU restores (none on one GPU).
  Mover(KvLayout layout, DeviceKv* dev, std::vector<HostTier*> hosts, store::DiskBackend* disk,
        std::vector<DeviceKv*> peers = {});
  ~Mover();
  Mover(const Mover&) = delete;
  Mover& operator=(const Mover&) = delete;

  // Execute one action. For a copy, pass `ok()` to Policy::OnCopyDone.
  Status Run(const Action& a);

  static std::string DiskKey(TrajId traj, uint32_t layer);

 private:
  Status Free(const ChunkKey& c, Tier tier, HostTier* host);
  Status HbmToHost(const ChunkKey& c, HostTier* host);
  Status HostToDisk(const ChunkKey& c, HostTier* host);
  Status ToHbm(const Action& a, HostTier* host);
  // The SSD side's contiguous buffer, pinned: SSD restores DMA from it.
  uint8_t* Staging(size_t len);

  KvLayout layout_;
  DeviceKv* dev_;
  std::vector<HostTier*> hosts_;
  std::vector<DeviceKv*> peers_;
  store::DiskBackend* disk_;
  std::vector<uint8_t> staging_;  // only grows; pinned over its capacity
};

}  // namespace sunlight::trajectory
