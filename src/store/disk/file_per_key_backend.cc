#include "store/disk/file_per_key_backend.h"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <vector>

namespace sunlight::store {

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kMagic = 0x4B444C53;  // "SLDK"
constexpr uint32_t kVersion = 1;

struct FileHeader {
  uint32_t magic = kMagic;
  uint32_t version = kVersion;
  uint32_t key_len = 0;
  uint32_t crc = 0;  // CRC-32C over key then value
  uint64_t value_len = 0;
};
static_assert(sizeof(FileHeader) == 24);

uint64_t Fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

}  // namespace

std::string FilePerKeyBackend::FileFor(const ObjectKey& key) const {
  char name[32];
  const uint64_t h = Fnv1a(key);
  std::snprintf(name, sizeof(name), "%02x/%016llx.obj", static_cast<unsigned>(h >> 56),
                static_cast<unsigned long long>(h));
  return config_.path + "/" + name;  // 256 subdirectories: no huge flat directory
}

void FilePerKeyBackend::Touch(const ObjectKey& key, Entry& e) {
  if (config_.eviction != "lru") return;
  order_.erase(e.rank);
  e.rank = next_rank_++;
  order_[e.rank] = key;
}

// ---- open / recover -------------------------------------------------------------------

Status FilePerKeyBackend::Open() {
  Status s = lock_.Acquire(config_.path);
  if (!s.ok()) return s;
  struct Found {
    fs::file_time_type mtime;
    std::string file;
    ObjectKey key;
    uint64_t size, file_bytes;
  };
  std::vector<Found> found;
  std::error_code ec;
  for (auto it = fs::recursive_directory_iterator(config_.path, ec);
       !ec && it != fs::recursive_directory_iterator(); it.increment(ec)) {
    if (!it->is_regular_file()) continue;
    const std::string p = it->path().string();
    const std::string name = it->path().filename().string();
    if (disk::IsTempName(name)) {  // a crash mid-write: never committed
      fs::remove(it->path(), ec);
      continue;
    }
    if (it->path().extension() != ".obj") continue;
    const int fd = open(p.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) continue;
    FileHeader h;
    std::string key;
    const uint64_t fsize = it->file_size();
    bool ok = disk::PreadFully(fd, &h, sizeof(h), 0) && h.magic == kMagic &&
              h.version == kVersion && fsize == sizeof(h) + h.key_len + h.value_len;
    if (ok) {
      key.resize(h.key_len);
      ok = disk::PreadFully(fd, key.data(), key.size(), sizeof(h));
    }
    close(fd);
    if (!ok) {  // not ours, or damaged: don't serve it
      fs::remove(it->path(), ec);
      continue;
    }
    found.push_back({it->last_write_time(), p, std::move(key), h.value_len, fsize});
  }
  // FIFO order survives a restart: oldest files first.
  std::sort(found.begin(), found.end(),
            [](const Found& a, const Found& b) { return a.mtime < b.mtime; });
  std::lock_guard lock(mu_);
  for (auto& f : found) {
    Entry e{f.file, f.size, f.file_bytes, next_rank_++};
    order_[e.rank] = f.key;
    files_[f.file] = f.key;
    used_ += f.file_bytes;
    index_.emplace(std::move(f.key), std::move(e));
  }
  return Status::OK();
}

// ---- write -------------------------------------------------------------------------------

Status FilePerKeyBackend::Write(const ObjectKey& key, const void* data, size_t len) {
  if (key.empty() || key.size() > UINT32_MAX) return Status::InvalidArgument("bad key");
  const std::string file = FileFor(key);
  const uint64_t need = sizeof(FileHeader) + key.size() + len;
  std::vector<std::pair<ObjectKey, std::string>> victims;
  {
    std::lock_guard lock(mu_);
    if (index_.count(key) != 0 || writing_.count(key) != 0) {
      return Status::AlreadyExists("already on disk: " + key);
    }
    if (auto f = files_.find(file); f != files_.end() && f->second != key) {
      return Status::Internal("hash collision between '" + key + "' and '" + f->second + "'");
    }
    const uint64_t cap = config_.capacity_bytes;
    if (cap != 0 && need > cap) return Status::ResourceExhausted("object larger than the disk tier");
    // Phase 1 of eviction: pick victims and drop them from the index.
    while (cap != 0 && used_ + reserved_ + need > cap) {
      if (config_.eviction == "none" || order_.empty()) {
        return Status::ResourceExhausted("disk tier full");
      }
      auto victim = order_.begin();
      const ObjectKey vkey = victim->second;
      Entry& e = index_.at(vkey);
      victims.emplace_back(vkey, e.file);
      used_ -= e.file_bytes;
      files_.erase(e.file);
      order_.erase(victim);
      index_.erase(vkey);
    }
    writing_.insert(key);
    reserved_ += need;
    files_[file] = key;
  }
  // Phase 2: tell the Master first, then delete.
  if (!victims.empty()) {
    if (on_evict_) {
      std::vector<ObjectKey> keys;
      for (auto& v : victims) keys.push_back(v.first);
      on_evict_(keys);
    }
    std::error_code ec;
    for (auto& v : victims) fs::remove(v.second, ec);
  }

  // Durable write: temp file -> fdatasync -> rename (atomic) -> fsync dir.
  const std::string dir = fs::path(file).parent_path().string();
  std::error_code ec;
  fs::create_directories(dir, ec);
  const std::string tmp = file + disk::TempSuffix();
  FileHeader h;
  h.key_len = static_cast<uint32_t>(key.size());
  h.value_len = len;
  h.crc = disk::Crc32c(data, len, disk::Crc32c(key.data(), key.size()));
  bool ok = false;
  const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  if (fd >= 0) {
    ok = disk::WriteFully(fd, &h, sizeof(h)) && disk::WriteFully(fd, key.data(), key.size()) &&
         disk::WriteFully(fd, data, len) && fdatasync(fd) == 0;
    close(fd);
    ok = ok && rename(tmp.c_str(), file.c_str()) == 0;
    if (!ok) unlink(tmp.c_str());
  }
  if (ok) disk::FsyncDir(dir);

  std::lock_guard lock(mu_);
  writing_.erase(key);
  reserved_ -= need;
  if (!ok) {
    files_.erase(file);
    return Status::Internal("disk write failed for " + key + ": " + std::strerror(errno));
  }
  Entry e{file, len, need, next_rank_++};
  order_[e.rank] = key;
  used_ += need;
  index_.emplace(key, std::move(e));
  return Status::OK();
}

// ---- read / remove ------------------------------------------------------------------------

Status FilePerKeyBackend::Read(const ObjectKey& key, void* buf, size_t len, size_t* size) {
  std::string file;
  {
    std::lock_guard lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) return Status::NotFound("not on disk: " + key);
    *size = it->second.size;
    if (it->second.size > len) return Status::InvalidArgument("buffer too small for " + key);
    file = it->second.file;
    Touch(key, it->second);
  }
  const int fd = open(file.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return Status::NotFound("evicted or removed: " + key);  // raced with removal
  FileHeader h;
  std::string stored_key;
  bool ok = disk::PreadFully(fd, &h, sizeof(h), 0) && h.magic == kMagic &&
            h.value_len == *size && h.key_len == key.size();
  if (ok) {
    stored_key.resize(h.key_len);
    ok = disk::PreadFully(fd, stored_key.data(), h.key_len, sizeof(h)) && stored_key == key &&
         disk::PreadFully(fd, buf, *size, sizeof(h) + h.key_len);
  }
  close(fd);
  if (!ok || disk::Crc32c(buf, *size, disk::Crc32c(key.data(), key.size())) != h.crc) {
    return Status::Internal("disk object corrupt or truncated: " + key);
  }
  return Status::OK();
}

Status FilePerKeyBackend::SizeOf(const ObjectKey& key, uint64_t* size) {
  std::lock_guard lock(mu_);
  auto it = index_.find(key);
  if (it == index_.end()) return Status::NotFound("not on disk: " + key);
  *size = it->second.size;
  return Status::OK();
}

Status FilePerKeyBackend::Remove(const ObjectKey& key) {
  std::string file;
  {
    std::lock_guard lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) return Status::NotFound("not on disk: " + key);
    file = it->second.file;
    used_ -= it->second.file_bytes;
    order_.erase(it->second.rank);
    files_.erase(file);
    index_.erase(it);
  }
  unlink(file.c_str());  // a reader holding the fd still finishes
  return Status::OK();
}

void FilePerKeyBackend::ForEach(const std::function<void(const ObjectKey&, uint64_t)>& fn) {
  std::vector<std::pair<ObjectKey, uint64_t>> all;
  {
    std::lock_guard lock(mu_);
    for (const auto& [k, e] : index_) all.emplace_back(k, e.size);
  }
  for (const auto& [k, s] : all) fn(k, s);
}

size_t FilePerKeyBackend::num_objects() const {
  std::lock_guard lock(mu_);
  return index_.size();
}

uint64_t FilePerKeyBackend::used_bytes() const {
  std::lock_guard lock(mu_);
  return used_;
}

}  // namespace sunlight::store
