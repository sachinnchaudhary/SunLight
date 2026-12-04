#pragma once

// One GPU of the node, as the daemon sees it: the KV pool on that GPU (laid
// out [layer][slot][page]) plus the daemon's page-slot allocator over it.
// The daemon owns the pool and the engine maps it: a GPU -> GPU copy then runs
// between two buffers of one process, the only case that gets full NVLink
// speed (a third process copying between two imported buffers is staged:
// ~35 GB/s vs ~397 GB/s on H100).
//
// Page tables are shared across layers (as in SGLang / vLLM): page p of a
// block sits at the same slot in every layer's buffer. So a slot is free
// only once the whole block has left this GPU; the Policy evicts whole
// blocks from HBM for exactly that reason.

#include <cstdint>
#include <functional>
#include <mutex>
#include <set>
#include <unordered_map>
#include <vector>

#include "common/status.h"
#include "trajectory/tier/mover.h"

namespace sunlight::trajectory::node {

class PooledKv : public DeviceKv {
 public:
  // A restored layer's ready point: `event` (see EventHandle) fires when it lands.
  using ReadyFn = std::function<void(BlockId block, uint32_t layer, uint32_t event)>;

  PooledKv(uint32_t layers, uint64_t page_bytes) : layers_(layers), page_bytes_(page_bytes) {}

  // An engine joins this GPU: the pool (`slots` pages per layer) is made, or
  // kept from an earlier engine if the size matches, and `handle` is what the
  // engine maps it with (CUDA: an IPC memory handle, see OpenKvPool).
  virtual Status Attach(uint32_t slots, std::vector<uint8_t>* handle) = 0;
  // The engine is gone: forget every slot (a new engine may Attach).
  virtual void Detach() { SetPool(nullptr, 0); }
  // Every write-through issued after this waits for the engine's event
  // (CUDA: an IPC event handle, recorded after its last KV write).
  virtual Status FenceFrom(const uint8_t* /*handle*/, size_t /*len*/) { return Status::OK(); }
  // Interprocess "layer ready" events, for the engine to open once.
  virtual uint32_t events() const { return 0; }
  virtual Status EventHandle(uint32_t /*i*/, std::vector<uint8_t>* /*out*/) const {
    return Status::NotFound("no ready events");
  }

  void OnReady(ReadyFn fn) { ready_ = std::move(fn); }
  bool attached() const { return pool_ != nullptr; }
  uint32_t slots() const { return slots_; }
  uint32_t FreeSlots() const;  // slots no block holds (diagnostics)
  // Page slots of `block` on this GPU, grown to `pages`. false: out of slots.
  bool Ensure(BlockId block, uint32_t pages);
  std::vector<uint32_t> SlotsOf(BlockId block) const;  // its page table here
  // Counts the block's layers leaving; frees its slots once all have.
  void Release(TrajId block, uint32_t layer) override;
  // Address of page `page` of `block`, layer `layer` (grows its slots);
  // nullptr if none. In this process's view of the pool.
  uint8_t* Page(BlockId block, uint32_t layer, uint32_t page);

 protected:
  void SetPool(uint8_t* pool, uint32_t slots);  // after Attach made it
  void Ready(BlockId block, uint32_t layer, uint32_t event) {
    if (ready_) ready_(block, layer, event);
  }
  uint64_t page_bytes() const { return page_bytes_; }
  uint32_t layers() const { return layers_; }

 private:
  struct Pages {
    std::vector<uint32_t> slots;
    uint32_t released = 0;  // layers already gone
  };
  bool EnsureLocked(BlockId block, uint32_t pages);

  const uint32_t layers_;
  const uint64_t page_bytes_;
  uint8_t* pool_ = nullptr;
  uint32_t slots_ = 0;
  mutable std::mutex mu_;
  std::unordered_map<BlockId, Pages> blocks_;
  std::set<uint32_t> free_;  // sorted: a block grows into the slot right after its last
  ReadyFn ready_;
};

}  // namespace sunlight::trajectory::node
