#include "store/disk/disk_backend.h"

#include "store/disk/bucket_backend.h"
#include "store/disk/file_per_key_backend.h"

namespace sunlight::store {

std::vector<Status> DiskBackend::WriteBatch(const std::vector<Item>& items) {
  std::vector<Status> out;
  out.reserve(items.size());
  for (const Item& it : items) out.push_back(Write(it.key, it.data, it.len));
  return out;
}

std::unique_ptr<DiskBackend> MakeDiskBackend(const DiskConfig& config) {
  if (config.backend == "bucket") return std::make_unique<BucketBackend>(config);
  if (config.backend == "file_per_key") return std::make_unique<FilePerKeyBackend>(config);
  return nullptr;
}

}  // namespace sunlight::store
