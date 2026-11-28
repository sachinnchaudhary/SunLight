#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>

#include "common/status.h"
#include "metadata/metadata_store.h"
#include "store/allocator/offset_allocator.h"
#include "store/clock.h"
#include "store/disk/disk_backend.h"
#include "store/master/master_api.h"
#include "transfer/engine.h"

namespace sunlight::store {

namespace rpc {
class RpcServer;
}

struct DiskTierOptions {
  DiskConfig disk;                       // path, backend, capacity, eviction
  uint64_t heartbeat_interval_ms = 200;  // how often to ask the Master for work
  size_t batch = 64;                     // offload tasks per heartbeat
  // Registered RAM through which peers read our disk: we load an object from
  // SSD into it, the peer RDMA/TCP-READs it from there, then releases it.
  uint64_t serve_buffer_size = 64ull << 20;
  uint64_t serve_lease_ms = 5'000;  // a peer that never releases loses it after this
  std::string listen_host = "127.0.0.1";
};

// The SSD tier of one storage client (Mooncake's FileStorage).
//
//   Offload  (background, every heartbeat):
//     Master.DiskHeartbeat -> {offload: [key, addr in OUR segment], drop: [...]}
//     copy RAM -> SSD (local, no network) -> Master.NotifyOffloaded
//   Serve    (a peer's Get found only our disk copy):
//     peer --RPC Load(key)--> we read SSD into the serve buffer -> {addr}
//     peer --TE READ addr--> peer --RPC Release--> buffer reused
//   Recover  (Start): everything found on disk is re-registered with the
//     Master, so a restarted node's SSD contents become readable again.
//   Evict    (disk full): the backend picks victims -> Master.DiskEvicted
//     (readers stop coming) -> files deleted.
class DiskTier {
 public:
  DiskTier(std::string owner, DiskTierOptions opt, MasterApi* master,
           transfer::TransferEngine* engine, metadata::MetadataStore* metadata,
           uint8_t* segment, uint64_t segment_size);
  ~DiskTier();
  DiskTier(const DiskTier&) = delete;
  DiskTier& operator=(const DiskTier&) = delete;

  Status Start();
  // Re-registers our disk contents with the Master (after a remount: the
  // Master forgot our copies when it dropped us).
  void Reregister();

  // We own this disk: read straight from it.
  Status ReadLocal(const ObjectKey& key, void* buf, size_t len, size_t* size);
  DiskBackend* backend() { return backend_.get(); }
  uint64_t offloaded() const { return offloaded_.load(); }

  // Where peers find our serve RPC: metadata key -> "host:port".
  static std::string EndpointKey(const std::string& owner) {
    return "sunlight/store_disk/" + owner;
  }

 private:
  void RunOnce();  // one offload/drop/GC pass (the background thread)
  struct Lease {
    Allocation alloc;
    uint64_t expires_ms;
  };
  void Loop();
  Status Load(const ObjectKey& key, uint64_t size, uint64_t* addr, uint64_t* lease_id);
  void Release(uint64_t lease_id);
  void ExpireLeases();

  std::string owner_;
  DiskTierOptions opt_;
  MasterApi* master_;
  transfer::TransferEngine* engine_;
  metadata::MetadataStore* metadata_;
  uint8_t* segment_;
  uint64_t segment_size_;

  std::unique_ptr<DiskBackend> backend_;
  uint8_t* serve_ = nullptr;
  std::unique_ptr<OffsetAllocator> serve_alloc_;
  std::mutex leases_mu_;
  std::unordered_map<uint64_t, Lease> leases_;
  uint64_t next_lease_ = 1;
  std::unique_ptr<rpc::RpcServer> server_;

  std::thread thread_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
  std::atomic<uint64_t> offloaded_{0};
};

}  // namespace sunlight::store
