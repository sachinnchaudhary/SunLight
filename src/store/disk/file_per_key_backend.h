#pragma once

#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "store/disk/disk_backend.h"
#include "store/disk/disk_util.h"

namespace sunlight::store {

// One file per object: <dir>/<hh>/<hash>.obj = [header | key | value].
// Simple and easy to inspect; many small files at scale (Mooncake's
// StorageBackendAdaptor). Writes go to a temp file, then fdatasync + rename,
// so a crash never leaves a torn object. Eviction unlinks whole files; an
// in-flight read keeps working because its open fd outlives the unlink.
class FilePerKeyBackend final : public DiskBackend {
 public:
  explicit FilePerKeyBackend(DiskConfig config) : DiskBackend(std::move(config)) {}
  const char* name() const override { return "file_per_key"; }

  Status Open() override;
  Status Write(const ObjectKey& key, const void* data, size_t len) override;
  Status Read(const ObjectKey& key, void* buf, size_t len, size_t* size) override;
  Status SizeOf(const ObjectKey& key, uint64_t* size) override;
  Status Remove(const ObjectKey& key) override;
  void ForEach(const std::function<void(const ObjectKey&, uint64_t)>& fn) override;
  size_t num_objects() const override;
  uint64_t used_bytes() const override;

 private:
  struct Entry {
    std::string file;
    uint64_t size = 0;        // value length
    uint64_t file_bytes = 0;  // header + key + value
    uint64_t rank = 0;        // eviction order (insert seq, or last access for LRU)
  };
  std::string FileFor(const ObjectKey& key) const;
  void Touch(const ObjectKey& key, Entry& e);  // LRU bookkeeping; mu_ held

  disk::DirLock lock_;
  mutable std::mutex mu_;
  std::unordered_map<ObjectKey, Entry> index_;
  std::unordered_map<std::string, ObjectKey> files_;  // detects hash collisions
  std::map<uint64_t, ObjectKey> order_;               // rank -> key: front = next victim
  std::unordered_set<ObjectKey> writing_;             // reserved, not yet durable
  uint64_t next_rank_ = 1;
  uint64_t used_ = 0;      // durable bytes
  uint64_t reserved_ = 0;  // bytes of writes in progress
};

}  // namespace sunlight::store
