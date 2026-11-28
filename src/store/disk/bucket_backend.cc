#include "store/disk/bucket_backend.h"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <thread>
#include <tuple>

namespace sunlight::store {

namespace fs = std::filesystem;

namespace {

constexpr uint32_t kMetaMagic = 0x4D424C53;  // "SLBM"
constexpr uint32_t kMetaVersion = 1;

// .meta layout: [magic u32][version u32][count u32]
//               count x {key_len u32, dead u8, size u64, offset u64, crc u32, key}
//               [crc32c of everything before it u32]
void PutU32(std::string* s, uint32_t v) { s->append(reinterpret_cast<const char*>(&v), 4); }
void PutU64(std::string* s, uint64_t v) { s->append(reinterpret_cast<const char*>(&v), 8); }

struct Reader {
  const std::string& s;
  size_t pos = 0;
  bool ok = true;
  template <typename T>
  T Get() {
    T v{};
    if (pos + sizeof(T) > s.size()) {
      ok = false;
      return v;
    }
    std::memcpy(&v, s.data() + pos, sizeof(T));
    pos += sizeof(T);
    return v;
  }
  std::string Bytes(size_t n) {
    if (pos + n > s.size()) {
      ok = false;
      return {};
    }
    std::string out = s.substr(pos, n);
    pos += n;
    return out;
  }
};

}  // namespace

BucketBackend::~BucketBackend() {
  for (auto& [id, b] : buckets_) {
    if (b->fd >= 0) close(b->fd);
  }
}

std::string BucketBackend::DataPath(uint64_t id) const {
  char n[40];
  std::snprintf(n, sizeof(n), "/%016llu.bucket", static_cast<unsigned long long>(id));
  return config_.path + n;
}

std::string BucketBackend::MetaPath(uint64_t id) const {
  char n[40];
  std::snprintf(n, sizeof(n), "/%016llu.meta", static_cast<unsigned long long>(id));
  return config_.path + n;
}

bool BucketBackend::WriteMeta(uint64_t id, const std::vector<Entry>& entries,
                              uint64_t* bytes) const {
  std::string m;
  PutU32(&m, kMetaMagic);
  PutU32(&m, kMetaVersion);
  PutU32(&m, static_cast<uint32_t>(entries.size()));
  for (const Entry& e : entries) {
    PutU32(&m, static_cast<uint32_t>(e.key.size()));
    m.push_back(e.dead ? 1 : 0);
    PutU64(&m, e.size);
    PutU64(&m, e.offset);
    PutU32(&m, e.crc);
    m.append(e.key);
  }
  PutU32(&m, disk::Crc32c(m.data(), m.size()));
  const std::string path = MetaPath(id), tmp = path + disk::TempSuffix();
  const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  if (fd < 0) return false;
  bool ok = disk::WriteFully(fd, m.data(), m.size()) && fdatasync(fd) == 0;
  close(fd);
  ok = ok && rename(tmp.c_str(), path.c_str()) == 0;  // the commit point
  if (!ok) {
    unlink(tmp.c_str());
    return false;
  }
  disk::FsyncDir(config_.path);
  if (bytes != nullptr) *bytes = m.size();
  return true;
}

bool BucketBackend::LoadBucket(uint64_t id, BucketPtr* out) const {
  std::error_code ec;
  const auto meta_size = fs::file_size(MetaPath(id), ec);
  if (ec) return false;
  std::string m(meta_size, '\0');
  const int mfd = open(MetaPath(id).c_str(), O_RDONLY | O_CLOEXEC);
  if (mfd < 0) return false;
  const bool read_ok = disk::PreadFully(mfd, m.data(), m.size(), 0);
  close(mfd);
  if (!read_ok || m.size() < 16) return false;
  uint32_t stored_crc;
  std::memcpy(&stored_crc, m.data() + m.size() - 4, 4);
  if (disk::Crc32c(m.data(), m.size() - 4) != stored_crc) return false;  // torn .meta

  Reader r{m};
  if (r.Get<uint32_t>() != kMetaMagic || r.Get<uint32_t>() != kMetaVersion) return false;
  const uint32_t count = r.Get<uint32_t>();
  auto b = std::make_shared<Bucket>();
  b->id = id;
  const auto data_size = fs::file_size(DataPath(id), ec);
  if (ec) return false;
  for (uint32_t i = 0; i < count && r.ok; ++i) {
    Entry e;
    const uint32_t klen = r.Get<uint32_t>();
    e.dead = r.Get<uint8_t>() != 0;
    e.size = r.Get<uint64_t>();
    e.offset = r.Get<uint64_t>();
    e.crc = r.Get<uint32_t>();
    e.key = r.Bytes(klen);
    if (e.offset + e.size > data_size) return false;  // .bucket shorter than promised
    if (!e.dead) ++b->live;
    b->entries.push_back(std::move(e));
  }
  if (!r.ok) return false;
  b->fd = open(DataPath(id).c_str(), O_RDONLY | O_CLOEXEC);
  if (b->fd < 0) return false;
  b->bytes = data_size + meta_size;
  *out = std::move(b);
  return true;
}

// ---- open / recover ---------------------------------------------------------------------

Status BucketBackend::Open() {
  Status s = lock_.Acquire(config_.path);
  if (!s.ok()) return s;
  std::error_code ec;
  std::vector<uint64_t> ids;
  for (const auto& de : fs::directory_iterator(config_.path, ec)) {
    const std::string name = de.path().filename().string();
    if (disk::IsTempName(name)) {  // crash mid-write
      fs::remove(de.path(), ec);
      continue;
    }
    if (de.path().extension() == ".bucket") ids.push_back(std::stoull(de.path().stem().string()));
  }
  std::sort(ids.begin(), ids.end());
  std::lock_guard lock(mu_);
  for (uint64_t id : ids) {
    next_id_ = std::max(next_id_, id + 1);
    BucketPtr b;
    if (!LoadBucket(id, &b) || b->live == 0) {
      // No valid .meta = never committed (or nothing left alive): discard.
      if (b && b->fd >= 0) close(b->fd);
      fs::remove(MetaPath(id), ec);
      fs::remove(DataPath(id), ec);
      continue;
    }
    for (size_t i = 0; i < b->entries.size(); ++i) {
      if (!b->entries[i].dead) index_[b->entries[i].key] = {b, i};
    }
    used_ += b->bytes;
    buckets_[id] = std::move(b);
  }
  return Status::OK();
}

// ---- eviction -----------------------------------------------------------------------------

bool BucketBackend::PickVictims(uint64_t need, std::vector<BucketPtr>* victims) {
  const uint64_t cap = config_.capacity_bytes;
  while (cap != 0 && used_ + reserved_ + need > cap) {
    if (config_.eviction == "none" || buckets_.empty()) return false;
    auto victim = buckets_.begin();  // FIFO: oldest id
    if (config_.eviction == "lru") {
      victim = std::min_element(buckets_.begin(), buckets_.end(), [](const auto& a, const auto& b) {
        return std::tie(a.second->last_access, a.first) < std::tie(b.second->last_access, b.first);
      });
    }
    BucketPtr b = victim->second;
    for (const Entry& e : b->entries) {
      if (!e.dead) index_.erase(e.key);
    }
    used_ -= b->bytes;
    buckets_.erase(victim);
    victims->push_back(std::move(b));
  }
  return true;
}

void BucketBackend::Retire(const std::vector<BucketPtr>& victims, bool notify) {
  if (victims.empty()) return;
  if (notify && on_evict_) {  // Master first: no reader is sent here any more
    std::vector<ObjectKey> keys;
    for (const auto& b : victims) {
      for (const Entry& e : b->entries) {
        if (!e.dead) keys.push_back(e.key);
      }
    }
    if (!keys.empty()) on_evict_(keys);
  }
  for (const auto& b : victims) {
    // Readers that already looked the object up finish first (<= 10 s).
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (b->inflight.load() > 0 && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    unlink(MetaPath(b->id).c_str());  // .meta first: a crash now can't resurrect it
    int fd;
    {
      std::lock_guard lock(mu_);  // Remove() checks fd under mu_
      fd = b->fd;
      b->fd = -1;
    }
    if (fd >= 0) close(fd);
    unlink(DataPath(b->id).c_str());
  }
  disk::FsyncDir(config_.path);
}

// ---- write -----------------------------------------------------------------------------------

Status BucketBackend::Write(const ObjectKey& key, const void* data, size_t len) {
  return WriteBatch({{key, data, len}})[0];
}

std::vector<Status> BucketBackend::WriteBatch(const std::vector<Item>& items) {
  std::vector<Status> st(items.size(), Status::OK());
  std::vector<const Item*> group;
  std::vector<Status*> group_st;
  uint64_t group_bytes = 0;
  auto flush = [&] {
    if (!group.empty()) WriteOneBucket(group, group_st);
    group.clear();
    group_st.clear();
    group_bytes = 0;
  };
  for (size_t i = 0; i < items.size(); ++i) {
    if (items[i].key.empty() || items[i].data == nullptr || items[i].len == 0) {
      st[i] = Status::InvalidArgument("bad item");
      continue;
    }
    if (!group.empty() && (group.size() >= config_.bucket_max_keys ||
                           group_bytes + items[i].len > config_.bucket_max_bytes)) {
      flush();
    }
    group.push_back(&items[i]);
    group_st.push_back(&st[i]);
    group_bytes += items[i].len;
  }
  flush();
  return st;
}

void BucketBackend::WriteOneBucket(const std::vector<const Item*>& group,
                                   std::vector<Status*>& statuses) {
  // 1. Reserve: drop duplicates, make room, take an id.
  std::vector<const Item*> items;
  std::vector<Status*> item_st;
  uint64_t need = 0, id = 0;
  std::vector<BucketPtr> victims;
  {
    std::lock_guard lock(mu_);
    std::unordered_set<ObjectKey> seen;
    for (size_t i = 0; i < group.size(); ++i) {
      const ObjectKey& k = group[i]->key;
      if (index_.count(k) || writing_.count(k) || !seen.insert(k).second) {
        *statuses[i] = Status::AlreadyExists("already on disk: " + k);
        continue;
      }
      items.push_back(group[i]);
      item_st.push_back(statuses[i]);
      need += group[i]->len + k.size() + 25;  // value + meta entry
    }
    if (items.empty()) return;
    if (config_.capacity_bytes != 0 && need > config_.capacity_bytes) {
      for (Status* s : item_st) *s = Status::ResourceExhausted("bucket larger than the disk tier");
      return;
    }
    if (!PickVictims(need, &victims)) {
      // Can't fit even after evicting everything evictable. Buckets already
      // taken out of the index are still retired below.
      for (Status* s : item_st) *s = Status::ResourceExhausted("disk tier full");
    } else {
      for (const Item* it : items) writing_.insert(it->key);
      reserved_ += need;
      id = next_id_++;
    }
  }
  Retire(victims, /*notify=*/true);
  if (id == 0) return;

  // 2. Data file: values back to back, then fdatasync.
  std::vector<Entry> entries;
  bool ok = false;
  const std::string data_path = DataPath(id);
  const int fd = open(data_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
  if (fd >= 0) {
    ok = true;
    uint64_t off = 0;
    for (const Item* it : items) {
      Entry e;
      e.key = it->key;
      e.offset = off;
      e.size = it->len;
      e.crc = disk::Crc32c(it->data, it->len);
      if (!disk::WriteFully(fd, it->data, it->len)) {
        ok = false;
        break;
      }
      off += it->len;
      entries.push_back(std::move(e));
    }
    ok = ok && fdatasync(fd) == 0;
    close(fd);
  }
  // 3. Commit: the .meta. Until it exists the bucket doesn't.
  uint64_t meta_bytes = 0;
  ok = ok && WriteMeta(id, entries, &meta_bytes);
  BucketPtr b;
  if (ok) {
    b = std::make_shared<Bucket>();
    b->id = id;
    b->fd = open(data_path.c_str(), O_RDONLY | O_CLOEXEC);
    ok = b->fd >= 0;
  }
  if (!ok) unlink(data_path.c_str());

  std::lock_guard lock(mu_);
  for (const Item* it : items) writing_.erase(it->key);
  reserved_ -= need;
  if (!ok) {
    for (Status* s : item_st) *s = Status::Internal("disk write failed");
    return;
  }
  std::error_code ec;
  b->bytes = fs::file_size(data_path, ec) + meta_bytes;
  b->entries = std::move(entries);
  b->live = b->entries.size();
  for (size_t i = 0; i < b->entries.size(); ++i) index_[b->entries[i].key] = {b, i};
  used_ += b->bytes;
  buckets_[id] = std::move(b);
}

// ---- read / remove --------------------------------------------------------------------------

Status BucketBackend::Read(const ObjectKey& key, void* buf, size_t len, size_t* size) {
  BucketPtr b;
  Entry e;
  {
    std::lock_guard lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) return Status::NotFound("not on disk: " + key);
    b = it->second.first;
    e = b->entries[it->second.second];
    *size = e.size;
    if (e.size > len) return Status::InvalidArgument("buffer too small for " + key);
    b->inflight.fetch_add(1);  // eviction waits for us before closing fd
    b->last_access = access_clock_++;
  }
  int fd;
  {
    std::lock_guard lock(mu_);  // stable: Retire can't close it while inflight > 0
    fd = b->fd;
  }
  const bool ok = fd >= 0 && disk::PreadFully(fd, buf, e.size, e.offset) &&
                  disk::Crc32c(buf, e.size) == e.crc;
  b->inflight.fetch_sub(1);
  return ok ? Status::OK() : Status::Internal("disk object corrupt or truncated: " + key);
}

Status BucketBackend::SizeOf(const ObjectKey& key, uint64_t* size) {
  std::lock_guard lock(mu_);
  auto it = index_.find(key);
  if (it == index_.end()) return Status::NotFound("not on disk: " + key);
  *size = it->second.first->entries[it->second.second].size;
  return Status::OK();
}

Status BucketBackend::Remove(const ObjectKey& key) {
  BucketPtr b;
  bool last = false;
  {
    std::lock_guard lock(mu_);
    auto it = index_.find(key);
    if (it == index_.end()) return Status::NotFound("not on disk: " + key);
    b = it->second.first;
    b->entries[it->second.second].dead = true;
    index_.erase(it);
    last = --b->live == 0;
    if (last) {
      used_ -= b->bytes;
      buckets_.erase(b->id);
    }
  }
  if (last) {
    Retire({b}, /*notify=*/false);  // the caller asked for it: no Master notice
    return Status::OK();
  }
  // Persist the tombstone so the object stays dead across a restart.
  std::lock_guard ml(b->meta_mu);
  std::vector<Entry> snapshot;
  {
    std::lock_guard lock(mu_);
    if (b->fd < 0) return Status::OK();  // evicted meanwhile: nothing to persist
    snapshot = b->entries;
  }
  WriteMeta(b->id, snapshot, nullptr);
  return Status::OK();
}

void BucketBackend::ForEach(const std::function<void(const ObjectKey&, uint64_t)>& fn) {
  std::vector<std::pair<ObjectKey, uint64_t>> all;
  {
    std::lock_guard lock(mu_);
    for (const auto& [k, loc] : index_) all.emplace_back(k, loc.first->entries[loc.second].size);
  }
  for (const auto& [k, s] : all) fn(k, s);
}

size_t BucketBackend::num_objects() const {
  std::lock_guard lock(mu_);
  return index_.size();
}

uint64_t BucketBackend::used_bytes() const {
  std::lock_guard lock(mu_);
  return used_;
}

size_t BucketBackend::num_buckets() const {
  std::lock_guard lock(mu_);
  return buckets_.size();
}

}  // namespace sunlight::store
