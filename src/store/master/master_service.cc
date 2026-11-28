#include "store/master/master_service.h"

#include <algorithm>
#include <functional>
#include <tuple>

namespace sunlight::store {

MasterService::MasterService(MasterConfig config)
    : config_(std::move(config)) {
  strategy_ = MakeAllocationStrategy(config_.allocation_strategy, config_.seed);
  if (!strategy_) strategy_ = MakeAllocationStrategy("random", config_.seed);  // unknown name
  if (config_.eviction_interval_ms > 0) {
    eviction_thread_ = std::thread(&MasterService::EvictionLoop, this);
  }
}

MasterService::~MasterService() {
  {
    std::lock_guard lock(loop_mu_);
    stopping_ = true;
  }
  loop_cv_.notify_all();
  if (eviction_thread_.joinable()) eviction_thread_.join();
  // Segments (and their allocators) are destroyed after this; nothing else
  // runs, so remaining allocations simply vanish with them.
}

void MasterService::EvictionLoop() {
  std::unique_lock lock(loop_mu_);
  while (!stopping_) {
    loop_cv_.wait_for(lock, std::chrono::milliseconds(config_.eviction_interval_ms));
    if (stopping_) break;
    lock.unlock();
    ExpireDeadClients();  // first: a dead client's space shouldn't count as "used"
    EvictOnce();
    lock.lock();
  }
}

MasterService::Shard& MasterService::ShardFor(const ObjectKey& key) {
  return shards_[std::hash<ObjectKey>{}(key) % kShards];
}

std::vector<ReplicaDesc> MasterService::Describe(const ObjectMeta& m) {
  std::vector<ReplicaDesc> out;
  out.reserve(m.replicas.size());
  for (const auto& r : m.replicas) {
    out.push_back(r.Desc());
    out.back().size = m.size;  // the object's real length, not the rounded-up allocation
  }
  // Disk copies last: readers try RAM first (S10).
  for (const auto& owner : m.disk_owners) out.push_back({owner, 0, m.size, ReplicaKind::kDisk});
  return out;
}

// ---- segments --------------------------------------------------------------------

Status MasterService::MountSegment(const std::string& name, uint64_t base, uint64_t size) {
  if (name.empty()) return Status::InvalidArgument("segment name is empty");
  if (size == 0) return Status::InvalidArgument("segment size must be > 0");
  std::unique_lock lock(segments_mu_);
  if (segments_.count(name) != 0) return Status::AlreadyExists("segment already mounted: " + name);
  auto seg = std::make_unique<MountedSegment>(name, base, size, config_.alignment);
  segment_view_.push_back(seg.get());
  segments_.emplace(name, std::move(seg));
  std::lock_guard hb(heartbeat_mu_);
  last_seen_ms_[name] = Now();  // mounting counts as a sign of life
  return Status::OK();
}

Status MasterService::UnmountSegment(const std::string& name) { return DoUnmount(name, 0); }

Status MasterService::Heartbeat(const std::string& name) {
  std::lock_guard hb(heartbeat_mu_);
  auto it = last_seen_ms_.find(name);  // present <=> mounted
  if (it == last_seen_ms_.end()) return Status::NotFound("segment not mounted: " + name);
  it->second = Now();
  return Status::OK();
}

size_t MasterService::ExpireDeadClients() {
  if (config_.client_ttl_ms == 0) return 0;
  const uint64_t now = Now();
  if (now < config_.client_ttl_ms) return 0;
  const uint64_t cutoff = now - config_.client_ttl_ms;  // silent since before this = dead
  std::vector<std::string> dead;
  {
    std::lock_guard hb(heartbeat_mu_);
    for (const auto& [name, seen] : last_seen_ms_) {
      if (seen <= cutoff) dead.push_back(name);
    }
  }
  size_t n = 0;
  for (const auto& name : dead) {
    if (DoUnmount(name, cutoff + 1).ok()) ++n;
  }
  return n;
}

Status MasterService::DoUnmount(const std::string& name, uint64_t only_if_silent_since) {
  std::unique_lock lock(segments_mu_);  // no Put/Remove/eviction can be using it now
  auto it = segments_.find(name);
  if (it == segments_.end()) return Status::NotFound("segment not mounted: " + name);
  {
    std::lock_guard hb(heartbeat_mu_);
    if (only_if_silent_since != 0 && last_seen_ms_[name] >= only_if_silent_since) {
      return Status::Busy("segment came back to life: " + name);  // heartbeat raced us
    }
    last_seen_ms_.erase(name);
  }
  MountedSegment* seg = it->second.get();
  auto on_seg = [seg](const ReplicaAllocation& r) { return r.segment == seg; };

  // Forget every replica that lives there. No Free(): the whole allocator is
  // about to be destroyed. An object with no replica left is unreadable, so
  // it goes too (a PROCESSING one's PutEnd will then get NotFound).
  // Its disk copies go too: a disk is only reachable through its owner (S10).
  for (Shard& shard : shards_) {
    std::lock_guard sl(shard.mu);
    for (auto o = shard.objects.begin(); o != shard.objects.end();) {
      auto& reps = o->second.replicas;
      reps.erase(std::remove_if(reps.begin(), reps.end(), on_seg), reps.end());
      auto& disks = o->second.disk_owners;
      disks.erase(std::remove(disks.begin(), disks.end(), name), disks.end());
      o = reps.empty() && disks.empty() ? shard.objects.erase(o) : std::next(o);
    }
  }
  {
    std::lock_guard ol(offload_mu_);
    disk_queues_.erase(name);  // a remounted client re-registers on its next disk heartbeat
  }
  {
    std::lock_guard dl(discarded_mu_);  // zombie space there vanishes too
    for (auto& d : discarded_) {
      d.replicas.erase(std::remove_if(d.replicas.begin(), d.replicas.end(), on_seg),
                       d.replicas.end());
    }
  }
  segment_view_.erase(std::find(segment_view_.begin(), segment_view_.end(), seg));
  segments_.erase(it);
  return Status::OK();
}

// ---- put --------------------------------------------------------------------------

Status MasterService::PutStart(const ObjectKey& key, uint64_t size, const ReplicateConfig& config,
                               std::vector<ReplicaDesc>* replicas) {
  Status s = TryPutStart(key, size, config, replicas);
  if (s.code() != StatusCode::kResourceExhausted) return s;
  // Out of space: make room and try once more (Mooncake does the same).
  EvictOnce(/*force=*/true);
  return TryPutStart(key, size, config, replicas);
}

Status MasterService::TryPutStart(const ObjectKey& key, uint64_t size,
                                  const ReplicateConfig& config,
                                  std::vector<ReplicaDesc>* replicas) {
  if (key.empty()) return Status::InvalidArgument("key is empty");
  std::shared_lock seg_lock(segments_mu_);
  Shard& shard = ShardFor(key);
  std::lock_guard lock(shard.mu);
  const uint64_t now = Now();

  auto existing = shard.objects.find(key);
  if (existing != shard.objects.end()) {
    ObjectMeta& old = existing->second;
    const bool zombie = old.state == ObjectState::kProcessing &&
                        now - old.put_start_ms >= config_.put_start_discard_timeout_ms;
    if (!zombie) return Status::AlreadyExists("key exists (objects are immutable): " + key);
    // Take over a stuck write. Its old writer may still be DMA-ing into the
    // old space, so don't reuse it: park it until the release timeout.
    std::lock_guard dl(discarded_mu_);
    discarded_.push_back(
        {old.put_start_ms + config_.put_start_release_timeout_ms, std::move(old.replicas)});
    shard.objects.erase(existing);
  }

  ObjectMeta meta;
  meta.size = size;
  meta.config = config;
  meta.put_start_ms = now;
  Status s = strategy_->Allocate(segment_view_, size, config, &meta.replicas);
  if (!s.ok()) return s;

  *replicas = Describe(meta);
  shard.objects.emplace(key, std::move(meta));  // PROCESSING: invisible to readers
  return Status::OK();
}

Status MasterService::PutEnd(const ObjectKey& key) {
  Shard& shard = ShardFor(key);
  std::lock_guard lock(shard.mu);
  auto it = shard.objects.find(key);
  if (it == shard.objects.end()) return Status::NotFound("no PutStart for key: " + key);
  if (it->second.state != ObjectState::kProcessing) {
    return Status::InvalidArgument("key is not being written: " + key);
  }
  it->second.state = ObjectState::kComplete;  // from now on readers can see it
  if (it->second.config.soft_pin) it->second.soft_pin_until_ms = Now() + config_.soft_pin_ttl_ms;
  if (config_.offload_mode == "eager") QueueOffloadLocked(key, it->second);
  return Status::OK();
}

Status MasterService::PutRevoke(const ObjectKey& key) {
  std::shared_lock seg_lock(segments_mu_);  // freeing touches segment allocators
  Shard& shard = ShardFor(key);
  std::lock_guard lock(shard.mu);
  auto it = shard.objects.find(key);
  if (it == shard.objects.end()) return Status::NotFound("no PutStart for key: " + key);
  if (it->second.state != ObjectState::kProcessing) {
    return Status::InvalidArgument("only an unfinished Put can be revoked: " + key);
  }
  FreeReplicas(&it->second.replicas);
  shard.objects.erase(it);
  return Status::OK();
}

// ---- read / remove -------------------------------------------------------------------

Status MasterService::GetReplicaList(const ObjectKey& key, std::vector<ReplicaDesc>* replicas) {
  Shard& shard = ShardFor(key);
  std::lock_guard lock(shard.mu);
  auto it = shard.objects.find(key);
  // A PROCESSING object looks exactly like a missing one: never expose
  // half-written bytes.
  if (it == shard.objects.end() || it->second.state != ObjectState::kComplete) {
    return Status::NotFound("no such object: " + key);
  }
  // Lease: the caller is about to read these addresses; keep them valid.
  it->second.lease_until_ms = Now() + config_.lease_ttl_ms;
  *replicas = Describe(it->second);
  return Status::OK();
}

bool MasterService::Exist(const ObjectKey& key) {
  Shard& shard = ShardFor(key);
  std::lock_guard lock(shard.mu);
  auto it = shard.objects.find(key);
  if (it == shard.objects.end() || it->second.state != ObjectState::kComplete) return false;
  it->second.lease_until_ms = Now() + config_.lease_ttl_ms;  // a Get usually follows
  return true;
}

Status MasterService::Remove(const ObjectKey& key, bool force) {
  std::shared_lock seg_lock(segments_mu_);
  Shard& shard = ShardFor(key);
  std::lock_guard lock(shard.mu);
  auto it = shard.objects.find(key);
  if (it == shard.objects.end()) return Status::NotFound("no such object: " + key);
  if (it->second.state != ObjectState::kComplete) {
    return Status::Busy("object is still being written: " + key);
  }
  if (!force && it->second.lease_until_ms > Now()) {
    return Status::Busy("object is leased (being read): " + key);
  }
  QueueDropsLocked(key, it->second);  // its disk copies are deleted lazily by their owners
  FreeReplicas(&it->second.replicas);
  shard.objects.erase(it);
  return Status::OK();
}

size_t MasterService::RemoveAll() {
  std::shared_lock seg_lock(segments_mu_);
  const uint64_t now = Now();
  size_t removed = 0;
  for (Shard& shard : shards_) {
    std::lock_guard lock(shard.mu);
    for (auto it = shard.objects.begin(); it != shard.objects.end();) {
      if (it->second.state == ObjectState::kComplete && it->second.lease_until_ms <= now) {
        QueueDropsLocked(it->first, it->second);
        FreeReplicas(&it->second.replicas);
        it = shard.objects.erase(it);
        ++removed;
      } else {
        ++it;  // mid-Put or being read: leave it alone
      }
    }
  }
  return removed;
}

// ---- eviction ---------------------------------------------------------------------------

size_t MasterService::EvictOnce(bool force) {
  std::lock_guard evict_lock(evict_mu_);
  std::shared_lock seg_lock(segments_mu_);
  const uint64_t now = Now();

  // 1. Zombie space whose old writer has surely stopped: give it back.
  {
    std::lock_guard dl(discarded_mu_);
    for (auto it = discarded_.begin(); it != discarded_.end();) {
      if (it->release_at_ms <= now) {
        FreeReplicas(&it->replicas);
        it = discarded_.erase(it);
      } else {
        ++it;
      }
    }
  }

  // 2. Is eviction needed at all?
  uint64_t capacity = 0, used = 0;
  for (MountedSegment* s : segment_view_) {
    capacity += s->allocator.capacity();
    used += s->allocator.capacity() - s->allocator.free_bytes();
  }
  if (capacity == 0) return 0;
  const bool over = static_cast<double>(used) >=
                    config_.eviction_high_watermark * static_cast<double>(capacity);
  if (!force && !over) return 0;
  const uint64_t target =
      std::max<uint64_t>(1, static_cast<uint64_t>(config_.eviction_ratio *
                                                  static_cast<double>(capacity)));

  // 3. Collect candidates: COMPLETE, unleased, not hard-pinned. Rank:
  //    ordinary before (still active) soft-pinned, then oldest lease first.
  struct Cand {
    bool soft_pinned;
    uint64_t lease_until;
    size_t shard;
    ObjectKey key;
  };
  std::vector<Cand> cands;
  for (size_t i = 0; i < kShards; ++i) {
    std::lock_guard lock(shards_[i].mu);
    for (const auto& [key, m] : shards_[i].objects) {
      if (m.state != ObjectState::kComplete || m.lease_until_ms > now || m.config.hard_pin ||
          m.replicas.empty()) {  // disk-only: no RAM to free
        continue;
      }
      const bool pinned = m.soft_pin_until_ms > now;
      if (pinned && !config_.allow_evict_soft_pinned) continue;
      cands.push_back({pinned, m.lease_until_ms, i, key});
    }
  }
  std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
    return std::tie(a.soft_pinned, a.lease_until) < std::tie(b.soft_pinned, b.lease_until);
  });

  // 4. Evict in that order until enough is freed. Re-check each one under
  // its lock: it may have been read, removed or replaced since step 3.
  uint64_t freed = 0;
  size_t evicted = 0;
  for (const Cand& c : cands) {
    if (freed >= target) break;
    Shard& shard = shards_[c.shard];
    std::lock_guard lock(shard.mu);
    auto it = shard.objects.find(c.key);
    if (it == shard.objects.end() || it->second.state != ObjectState::kComplete ||
        it->second.lease_until_ms > now || it->second.config.hard_pin ||
        it->second.replicas.empty()) {
      continue;
    }
    ObjectMeta& m = it->second;
    const bool on_disk = !m.disk_owners.empty();
    if (!on_disk && config_.offload_mode == "on_evict" && QueueOffloadLocked(c.key, m)) {
      // Save it to SSD first; a later pass frees the RAM once it's there.
      continue;
    }
    for (const auto& r : m.replicas) freed += r.alloc.size;
    FreeReplicas(&m.replicas);  // metadata only: no bytes move
    if (on_disk) {
      ++memory_only_evictions_;  // still readable from SSD
    } else {
      shard.objects.erase(it);
    }
    ++evicted;
  }
  evicted_total_ += evicted;
  return evicted;
}

// ---- SSD tier (S10) -----------------------------------------------------------------------

bool MasterService::QueueOffloadLocked(const ObjectKey& key, const ObjectMeta& m) {
  std::lock_guard ol(offload_mu_);
  for (const auto& r : m.replicas) {
    auto q = disk_queues_.find(r.segment->name);
    if (q == disk_queues_.end()) continue;  // that segment's owner has no disk
    if (q->second.queued.insert(key).second) q->second.offload.push_back(key);
    return true;
  }
  return false;
}

void MasterService::QueueDropsLocked(const ObjectKey& key, const ObjectMeta& m) {
  if (m.disk_owners.empty()) return;
  std::lock_guard ol(offload_mu_);
  for (const auto& owner : m.disk_owners) {
    auto q = disk_queues_.find(owner);
    if (q != disk_queues_.end()) q->second.drop.push_back(key);
  }
}

Status MasterService::DiskHeartbeat(const std::string& owner, size_t max_tasks,
                                    DiskTasks* tasks) {
  if (owner.empty()) return Status::InvalidArgument("owner is empty");
  std::vector<ObjectKey> keys;
  {
    std::lock_guard ol(offload_mu_);
    DiskQueue& q = disk_queues_[owner];  // first call registers the owner as disk-capable
    while (!q.offload.empty() && keys.size() < max_tasks) {
      keys.push_back(std::move(q.offload.front()));
      q.offload.pop_front();
      q.queued.erase(keys.back());
    }
    tasks->drop = std::move(q.drop);
    q.drop.clear();
  }
  tasks->offload.clear();
  const uint64_t now = Now();
  for (const ObjectKey& key : keys) {
    Shard& shard = ShardFor(key);
    std::lock_guard lock(shard.mu);
    auto it = shard.objects.find(key);
    if (it == shard.objects.end() || it->second.state != ObjectState::kComplete) continue;
    ObjectMeta& m = it->second;
    if (std::find(m.disk_owners.begin(), m.disk_owners.end(), owner) != m.disk_owners.end()) {
      continue;  // already there
    }
    for (const auto& r : m.replicas) {
      if (r.segment->name != owner) continue;
      tasks->offload.push_back({key, r.segment->base + r.alloc.offset, m.size});
      // Lease: the RAM copy must not be evicted/reused while the owner copies it.
      m.lease_until_ms = std::max(m.lease_until_ms, now + config_.lease_ttl_ms);
      break;
    }
  }
  return Status::OK();
}

Status MasterService::NotifyOffloaded(const std::string& owner, const std::vector<ObjectKey>& keys,
                                      const std::vector<uint64_t>& sizes, bool recovery) {
  if (keys.size() != sizes.size()) return Status::InvalidArgument("keys/sizes length mismatch");
  for (size_t i = 0; i < keys.size(); ++i) {
    const ObjectKey& key = keys[i];
    Shard& shard = ShardFor(key);
    std::lock_guard lock(shard.mu);
    auto it = shard.objects.find(key);
    bool keep = false;
    if (it != shard.objects.end()) {
      ObjectMeta& m = it->second;
      // Same key + same size = the same bytes (keys name content).
      if (m.state == ObjectState::kComplete && m.size == sizes[i]) {
        if (std::find(m.disk_owners.begin(), m.disk_owners.end(), owner) == m.disk_owners.end()) {
          m.disk_owners.push_back(owner);
        }
        keep = true;
      }
    } else if (recovery) {
      // A restarted client found this on its disk: readable again.
      ObjectMeta m;
      m.state = ObjectState::kComplete;
      m.size = sizes[i];
      m.put_start_ms = Now();
      m.disk_owners.push_back(owner);
      shard.objects.emplace(key, std::move(m));
      keep = true;
    }
    if (!keep) {  // removed or replaced meanwhile: the disk copy is garbage
      std::lock_guard ol(offload_mu_);
      disk_queues_[owner].drop.push_back(key);
    }
  }
  return Status::OK();
}

Status MasterService::DiskEvicted(const std::string& owner, const std::vector<ObjectKey>& keys) {
  for (const ObjectKey& key : keys) {
    Shard& shard = ShardFor(key);
    std::lock_guard lock(shard.mu);
    auto it = shard.objects.find(key);
    if (it == shard.objects.end()) continue;
    auto& d = it->second.disk_owners;
    d.erase(std::remove(d.begin(), d.end(), owner), d.end());
    if (it->second.replicas.empty() && d.empty()) shard.objects.erase(it);  // last copy gone
  }
  return Status::OK();
}

MasterService::Stats MasterService::GetStats() const {
  Stats st;
  std::shared_lock seg_lock(segments_mu_);
  st.segments = segments_.size();
  for (const auto& [name, seg] : segments_) {
    st.capacity += seg->allocator.capacity();
    st.used += seg->allocator.capacity() - seg->allocator.free_bytes();
  }
  for (const Shard& shard : shards_) {
    std::lock_guard lock(shard.mu);
    st.objects += shard.objects.size();
    for (const auto& [k, m] : shard.objects) st.on_disk += m.disk_owners.empty() ? 0 : 1;
  }
  st.evicted_total = evicted_total_.load();
  st.memory_only_evictions = memory_only_evictions_.load();
  return st;
}

}  // namespace sunlight::store
