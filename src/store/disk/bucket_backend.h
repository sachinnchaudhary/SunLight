#pragma once

#include <atomic>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "store/disk/disk_backend.h"
#include "store/disk/disk_util.h"

namespace sunlight::store {

// Mooncake's default SSD layout: many objects packed into one bucket.
//   <id>.bucket  values back to back
//   <id>.meta    index: per object {key, offset, size, crc, dead}, + its own crc
// The .meta is written (temp -> fdatasync -> rename) only after the .bucket
// is durable, so it is the COMMIT POINT: a bucket without a valid .meta is a
// crash leftover and is deleted on Open.
//
// Few large files instead of millions of small ones. A Remove marks the
// object dead and rewrites the .meta (so it stays dead across restarts); the
// space comes back when the whole bucket is evicted or its last object goes.
// Eviction (FIFO or LRU) takes whole buckets, two-phase: out of the index ->
// evict handler (Master) -> wait for in-flight reads -> delete files.
class BucketBackend final : public DiskBackend {
 public:
  explicit BucketBackend(DiskConfig config) : DiskBackend(std::move(config)) {}
  ~BucketBackend() override;
  const char* name() const override { return "bucket"; }

  Status Open() override;
  Status Write(const ObjectKey& key, const void* data, size_t len) override;
  std::vector<Status> WriteBatch(const std::vector<Item>& items) override;
  Status Read(const ObjectKey& key, void* buf, size_t len, size_t* size) override;
  Status SizeOf(const ObjectKey& key, uint64_t* size) override;
  Status Remove(const ObjectKey& key) override;
  void ForEach(const std::function<void(const ObjectKey&, uint64_t)>& fn) override;
  size_t num_objects() const override;
  uint64_t used_bytes() const override;
  size_t num_buckets() const;

 private:
  struct Entry {
    ObjectKey key;
    uint64_t offset = 0;
    uint64_t size = 0;
    uint32_t crc = 0;
    bool dead = false;
  };
  struct Bucket {
    uint64_t id = 0;
    int fd = -1;  // open for reads until the bucket is deleted
    uint64_t bytes = 0;  // .bucket + .meta on disk
    std::vector<Entry> entries;
    size_t live = 0;
    std::atomic<int> inflight{0};  // reads in progress
    uint64_t last_access = 0;      // LRU: 0 = never read (evicted first)
    std::mutex meta_mu;            // serializes .meta rewrites
  };
  using BucketPtr = std::shared_ptr<Bucket>;

  std::string DataPath(uint64_t id) const;
  std::string MetaPath(uint64_t id) const;
  // Writes (or rewrites) the .meta atomically from `entries`.
  bool WriteMeta(uint64_t id, const std::vector<Entry>& entries, uint64_t* bytes) const;
  bool LoadBucket(uint64_t id, BucketPtr* out) const;
  // One bucket from a group of items. Fills statuses for those items.
  void WriteOneBucket(const std::vector<const Item*>& group, std::vector<Status*>& statuses);
  // Phase 1 under mu_: take buckets out until `need` more bytes fit.
  bool PickVictims(uint64_t need, std::vector<BucketPtr>* victims);
  // Phase 2 without mu_: notify, wait for readers, delete files.
  void Retire(const std::vector<BucketPtr>& victims, bool notify);

  disk::DirLock lock_;
  mutable std::mutex mu_;
  std::map<uint64_t, BucketPtr> buckets_;  // ordered by id = creation order (FIFO)
  std::unordered_map<ObjectKey, std::pair<BucketPtr, size_t>> index_;  // live objects
  std::unordered_set<ObjectKey> writing_;
  uint64_t next_id_ = 1;
  uint64_t access_clock_ = 1;
  uint64_t used_ = 0;
  uint64_t reserved_ = 0;
};

}  // namespace sunlight::store
