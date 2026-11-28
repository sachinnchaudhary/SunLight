#include "store/client/disk_tier.h"

#include <chrono>
#include <cstdlib>
#include <cstring>

#include "store/rpc/rpc.h"

namespace sunlight::store {

using rpc::Json;

DiskTier::DiskTier(std::string owner, DiskTierOptions opt, MasterApi* master,
                   transfer::TransferEngine* engine, metadata::MetadataStore* metadata,
                   uint8_t* segment, uint64_t segment_size)
    : owner_(std::move(owner)),
      opt_(std::move(opt)),
      master_(master),
      engine_(engine),
      metadata_(metadata),
      segment_(segment),
      segment_size_(segment_size) {}

DiskTier::~DiskTier() {
  {
    std::lock_guard lock(mu_);
    stop_ = true;
  }
  cv_.notify_all();
  if (thread_.joinable()) thread_.join();
  if (server_) {
    metadata_->Remove(EndpointKey(owner_));
    server_->Stop();
  }
  if (serve_ != nullptr) {
    engine_->UnregisterLocalMemory(serve_);
    std::free(serve_);
  }
}

Status DiskTier::Start() {
  backend_ = MakeDiskBackend(opt_.disk);
  if (!backend_) return Status::InvalidArgument("unknown disk backend: " + opt_.disk.backend);
  // Two-phase eviction, phase "tell the Master": readers stop coming here
  // before the backend deletes anything.
  backend_->SetEvictHandler([this](const std::vector<ObjectKey>& keys) {
    master_->DiskEvicted(owner_, keys);
  });
  Status s = backend_->Open();  // takes the directory lock, recovers contents
  if (!s.ok()) return s;

  // Serve buffer: registered (remote-readable) so peers can TE-READ from it.
  serve_ = static_cast<uint8_t*>(std::aligned_alloc(4096, (opt_.serve_buffer_size + 4095) & ~4095ull));
  if (serve_ == nullptr) return Status::ResourceExhausted("cannot allocate disk serve buffer");
  std::memset(serve_, 0, opt_.serve_buffer_size);
  s = engine_->RegisterLocalMemory(serve_, opt_.serve_buffer_size, "cpu:0");
  if (!s.ok()) return s;
  serve_alloc_ = std::make_unique<OffsetAllocator>(opt_.serve_buffer_size);

  server_ = std::make_unique<rpc::RpcServer>();
  s = server_->Start(opt_.listen_host, 0, [this](const std::string& m, const Json& a, Status* st) -> Json {
    if (m == "Load") {
      uint64_t addr = 0, lease = 0;
      *st = Load(a.at("key").get<std::string>(), a.at("size").get<uint64_t>(), &addr, &lease);
      return {{"addr", addr}, {"lease", lease}};
    }
    if (m == "Release") {
      Release(a.at("lease").get<uint64_t>());
      return nullptr;
    }
    *st = Status::InvalidArgument("unknown method: " + m);
    return nullptr;
  });
  if (!s.ok()) return s;
  s = metadata_->Put(EndpointKey(owner_), opt_.listen_host + ":" + std::to_string(server_->port()));
  if (!s.ok()) return s;

  Reregister();  // what survived a restart is readable again
  thread_ = std::thread(&DiskTier::Loop, this);
  return Status::OK();
}

void DiskTier::Reregister() {
  std::vector<ObjectKey> keys;
  std::vector<uint64_t> sizes;
  backend_->ForEach([&](const ObjectKey& k, uint64_t s) {
    keys.push_back(k);
    sizes.push_back(s);
  });
  for (size_t i = 0; i < keys.size(); i += 1000) {
    const size_t n = std::min<size_t>(1000, keys.size() - i);
    master_->NotifyOffloaded(owner_, {keys.begin() + i, keys.begin() + i + n},
                             {sizes.begin() + i, sizes.begin() + i + n}, /*recovery=*/true);
  }
  DiskTasks ignored;  // registers us as disk-capable right away
  master_->DiskHeartbeat(owner_, 0, &ignored);
  for (const auto& k : ignored.drop) backend_->Remove(k);
}

void DiskTier::Loop() {
  std::unique_lock lock(mu_);
  while (!stop_) {
    cv_.wait_for(lock, std::chrono::milliseconds(opt_.heartbeat_interval_ms));
    if (stop_) break;
    lock.unlock();
    RunOnce();
    lock.lock();
  }
}

void DiskTier::RunOnce() {
  ExpireLeases();
  DiskTasks t;
  if (!master_->DiskHeartbeat(owner_, opt_.batch, &t).ok()) return;  // Master away: retry later

  for (const auto& k : t.drop) backend_->Remove(k);  // removed objects: free the SSD

  // RAM -> SSD. The data is in OUR segment: a plain memory read, no network.
  std::vector<DiskBackend::Item> items;
  const uint64_t base = reinterpret_cast<uint64_t>(segment_);
  for (const auto& o : t.offload) {
    if (o.addr < base || o.size > segment_size_ || o.addr - base > segment_size_ - o.size) {
      continue;  // not in our segment (stale task): skip
    }
    items.push_back({o.key, segment_ + (o.addr - base), o.size});
  }
  if (items.empty()) return;
  const auto st = backend_->WriteBatch(items);
  std::vector<ObjectKey> keys;
  std::vector<uint64_t> sizes;
  for (size_t i = 0; i < items.size(); ++i) {
    // AlreadyExists: an earlier copy of this same immutable object is there.
    // Still check it's THERE: writing item 5 may have evicted item 1 of this
    // very batch, whose eviction notice reached the Master before this
    // notify would. Only this thread writes, so nothing evicts in between.
    uint64_t on_disk = 0;
    if ((st[i].ok() || st[i].code() == StatusCode::kAlreadyExists) &&
        backend_->SizeOf(items[i].key, &on_disk).ok()) {
      keys.push_back(items[i].key);
      sizes.push_back(items[i].len);
    }
  }
  if (!keys.empty() && master_->NotifyOffloaded(owner_, keys, sizes, false).ok()) {
    offloaded_ += keys.size();
  }
}

Status DiskTier::ReadLocal(const ObjectKey& key, void* buf, size_t len, size_t* size) {
  return backend_->Read(key, buf, len, size);
}

// ---- serving peers ----------------------------------------------------------------------

Status DiskTier::Load(const ObjectKey& key, uint64_t size, uint64_t* addr, uint64_t* lease_id) {
  uint64_t on_disk = 0;
  Status s = backend_->SizeOf(key, &on_disk);
  if (!s.ok()) return s;
  if (on_disk != size) return Status::NotFound("size mismatch for " + key);
  Allocation a;
  s = serve_alloc_->Allocate(size, &a);
  if (!s.ok()) return Status::Busy("disk serve buffer full; retry: " + s.message());
  size_t got = 0;
  s = backend_->Read(key, serve_ + a.offset, size, &got);
  if (!s.ok()) {
    serve_alloc_->Free(a);
    return s;
  }
  std::lock_guard lock(leases_mu_);
  *lease_id = next_lease_++;
  leases_[*lease_id] = {a, NowMs() + opt_.serve_lease_ms};
  *addr = reinterpret_cast<uint64_t>(serve_) + a.offset;
  return Status::OK();
}

void DiskTier::Release(uint64_t lease_id) {
  std::lock_guard lock(leases_mu_);
  auto it = leases_.find(lease_id);
  if (it == leases_.end()) return;
  serve_alloc_->Free(it->second.alloc);
  leases_.erase(it);
}

void DiskTier::ExpireLeases() {
  // A peer that crashed between Load and Release must not leak the buffer.
  const uint64_t now = NowMs();
  std::lock_guard lock(leases_mu_);
  for (auto it = leases_.begin(); it != leases_.end();) {
    if (it->second.expires_ms <= now) {
      serve_alloc_->Free(it->second.alloc);
      it = leases_.erase(it);
    } else {
      ++it;
    }
  }
}

}  // namespace sunlight::store
