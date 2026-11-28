#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "common/status.h"
#include "store/types.h"

namespace sunlight::store {

struct DiskConfig {
  std::string path;                 // directory owned by ONE live client
  std::string backend = "bucket";   // "bucket" | "file_per_key"
  uint64_t capacity_bytes = 0;      // 0 = unlimited
  std::string eviction = "fifo";    // "fifo" | "lru" | "none" (full = write fails)
  // bucket backend: a bucket closes at whichever limit comes first
  size_t bucket_max_keys = 500;
  uint64_t bucket_max_bytes = 256ull << 20;
};

// Persists objects on a local SSD. The SSD tier of the Store (Mooncake's
// LOCAL_DISK replica): each storage client owns exactly one of these.
//
// Contract:
//  - Write is all-or-nothing: after a crash an object is either fully there
//    (checksum valid) or absent. Never torn.
//  - Read verifies the checksum; corruption is an error, never wrong bytes.
//  - When full, the backend evicts by policy. It calls the evict handler with
//    the victims' keys BEFORE deleting their data, so the Master stops sending
//    readers there first (two-phase eviction).
//  - Open() recovers everything durably written before a restart; list it
//    with ForEach (to re-register with the Master).
// Thread-safe.
class DiskBackend {
 public:
  using EvictHandler = std::function<void(const std::vector<ObjectKey>& evicted)>;
  struct Item {
    ObjectKey key;
    const void* data;
    size_t len;
  };

  virtual ~DiskBackend() = default;
  virtual const char* name() const = 0;

  // Take ownership of the directory and recover its contents.
  virtual Status Open() = 0;
  // AlreadyExists if the key is already stored (objects are immutable).
  virtual Status Write(const ObjectKey& key, const void* data, size_t len) = 0;
  // Writes many at once (the bucket backend packs them into one file).
  // Returns one Status per item.
  virtual std::vector<Status> WriteBatch(const std::vector<Item>& items);
  // buf must hold the object (`len` >= size); *size = object length.
  virtual Status Read(const ObjectKey& key, void* buf, size_t len, size_t* size) = 0;
  virtual Status SizeOf(const ObjectKey& key, uint64_t* size) = 0;
  virtual Status Remove(const ObjectKey& key) = 0;  // NotFound if absent
  virtual void ForEach(const std::function<void(const ObjectKey&, uint64_t size)>& fn) = 0;

  virtual size_t num_objects() const = 0;
  virtual uint64_t used_bytes() const = 0;  // real bytes on disk
  uint64_t capacity_bytes() const { return config_.capacity_bytes; }
  void SetEvictHandler(EvictHandler h) { on_evict_ = std::move(h); }

 protected:
  explicit DiskBackend(DiskConfig config) : config_(std::move(config)) {}
  DiskConfig config_;
  EvictHandler on_evict_;
};

// nullptr for an unknown backend name.
std::unique_ptr<DiskBackend> MakeDiskBackend(const DiskConfig& config);

}  // namespace sunlight::store
