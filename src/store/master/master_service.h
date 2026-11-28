#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <shared_mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/status.h"
#include "store/allocator/allocation_strategy.h"
#include "store/clock.h"
#include "store/master/master_api.h"
#include "store/types.h"

namespace sunlight::store {

struct MasterConfig {
  std::string allocation_strategy = "random";  // | "free_ratio_first"
  uint64_t alignment = 64;                     // every replica starts/ends on this
  uint64_t seed = std::random_device{}();      // replica placement RNG

  uint64_t lease_ttl_ms = 10'000;
  double eviction_high_watermark = 0.90;
  double eviction_ratio = 0.05;
  uint64_t soft_pin_ttl_ms = 30 * 60 * 1000;
  bool allow_evict_soft_pinned = true;  // as a last resort
  uint64_t put_start_discard_timeout_ms = 30'000;
  uint64_t put_start_release_timeout_ms = 10 * 60 * 1000;
  uint64_t eviction_interval_ms = 0;


  uint64_t client_ttl_ms = 10'000;


  std::string offload_mode = "on_evict";
};

class MasterService final : public MasterApi {
 public:
  explicit MasterService(MasterConfig config = {});
  ~MasterService() override;
  MasterService(const MasterService&) = delete;
  MasterService& operator=(const MasterService&) = delete;

  // ---- segments (a client donating / withdrawing memory) ----
  Status MountSegment(const std::string& name, uint64_t base, uint64_t size) override;
  // Drops every replica stored there; objects left with none disappear.
  Status UnmountSegment(const std::string& name) override;
  // Refreshes the segment's liveness; NotFound if it isn't mounted.
  Status Heartbeat(const std::string& name) override;
  // Unmounts every segment silent for >= client_ttl_ms. Returns their count.
  size_t ExpireDeadClients();

  // ---- objects ----
  // If memory is short, evicts once and retries before giving up.
  Status PutStart(const ObjectKey& key, uint64_t size, const ReplicateConfig& config,
                  std::vector<ReplicaDesc>* replicas) override;
  Status PutEnd(const ObjectKey& key) override;
  Status PutRevoke(const ObjectKey& key) override;
  // Both grant/extend the object's lease.
  Status GetReplicaList(const ObjectKey& key, std::vector<ReplicaDesc>* replicas) override;
  bool Exist(const ObjectKey& key) override;  // true only once COMPLETE
  // Busy while leased, unless force. Pins don't block an explicit Remove.
  Status Remove(const ObjectKey& key, bool force = false) override;
  size_t RemoveAll();  // every COMPLETE, unleased object; returns how many

  // ---- SSD tier (S10) ----
  Status DiskHeartbeat(const std::string& owner, size_t max_tasks, DiskTasks* tasks) override;
  Status NotifyOffloaded(const std::string& owner, const std::vector<ObjectKey>& keys,
                         const std::vector<uint64_t>& sizes, bool recovery) override;
  Status DiskEvicted(const std::string& owner, const std::vector<ObjectKey>& keys) override;

  // One eviction pass: reclaims zombie space whose time is up, then, if
  // usage >= watermark (or `force`), evicts objects until ~eviction_ratio of
  // capacity is freed. Returns the number of objects evicted.
  size_t EvictOnce(bool force = false);

  struct Stats {
    size_t segments = 0;
    size_t objects = 0;  // both states
    uint64_t capacity = 0;
    uint64_t used = 0;           // includes space held by discarded zombies
    uint64_t evicted_total = 0;  // objects evicted since start
    size_t on_disk = 0;          // objects with at least one disk copy (S10)
    size_t memory_only_evictions = 0;  // evictions that kept the object on disk
  };
  Stats GetStats() const;

 private:
  struct ObjectMeta {
    ObjectState state = ObjectState::kProcessing;
    uint64_t size = 0;
    ReplicateConfig config;
    std::vector<ReplicaAllocation> replicas;
    uint64_t put_start_ms = 0;
    uint64_t lease_until_ms = 0;     // reads extend; while > now: no Remove/evict
    uint64_t soft_pin_until_ms = 0;  // set at PutEnd if config.soft_pin
    std::vector<std::string> disk_owners;  // clients with a copy on their SSD (S10)
  };
  struct Shard {
    mutable std::mutex mu;
    std::unordered_map<ObjectKey, ObjectMeta> objects;
  };
  // Space of a taken-over PutStart, freed once its old writer can't be
  // writing anymore.
  struct Discarded {
    uint64_t release_at_ms = 0;
    std::vector<ReplicaAllocation> replicas;
  };
  static constexpr size_t kShards = 64;

  Shard& ShardFor(const ObjectKey& key);
  static std::vector<ReplicaDesc> Describe(const ObjectMeta& m);
  uint64_t Now() const { return NowMs(); }
  // Unmount; if only_if_silent_since != 0, only when the last heartbeat is
  // older than it (re-checked under the lock, so a racing heartbeat wins).
  Status DoUnmount(const std::string& name, uint64_t only_if_silent_since);
  Status TryPutStart(const ObjectKey& key, uint64_t size, const ReplicateConfig& config,
                     std::vector<ReplicaDesc>* replicas);
  void EvictionLoop();

  MasterConfig config_;
  std::unique_ptr<AllocationStrategy> strategy_;

  // Segments: unique lock to mount/unmount; shared lock for anything that
  // allocates or frees (so a segment can't vanish mid-operation).
  mutable std::shared_mutex segments_mu_;
  std::map<std::string, std::unique_ptr<MountedSegment>> segments_;
  std::vector<MountedSegment*> segment_view_;  // what the strategy picks from

  // Last sign of life per mounted segment. Own small lock: heartbeats are
  // frequent and must not contend with Puts. Order: segments_mu_ -> this.
  std::mutex heartbeat_mu_;
  std::unordered_map<std::string, uint64_t> last_seen_ms_;

  std::array<Shard, kShards> shards_;

  // SSD tier (S10): which clients own a disk, and their pending work.
  // Lock order: ... shard mu -> offload_mu_.
  struct DiskQueue {
    std::deque<ObjectKey> offload;       // FIFO of keys to persist
    std::unordered_set<ObjectKey> queued;  // dedup
    std::vector<ObjectKey> drop;         // disk copies to delete
  };
  std::mutex offload_mu_;
  std::unordered_map<std::string, DiskQueue> disk_queues_;  // key = disk-capable owner
  std::atomic<size_t> memory_only_evictions_{0};
  // Queue `key` for offload by whichever disk owner holds a RAM copy of it.
  // Shard lock held. Returns false if no RAM copy is on a disk owner.
  bool QueueOffloadLocked(const ObjectKey& key, const ObjectMeta& m);
  void QueueDropsLocked(const ObjectKey& key, const ObjectMeta& m);

  std::mutex discarded_mu_;
  std::vector<Discarded> discarded_;

  std::atomic<uint64_t> evicted_total_{0};
  std::mutex evict_mu_;  // one eviction pass at a time

  std::mutex loop_mu_;
  std::condition_variable loop_cv_;
  bool stopping_ = false;
  std::thread eviction_thread_;
};

}
