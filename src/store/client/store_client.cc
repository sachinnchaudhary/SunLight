#include "store/client/store_client.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

#include "store/rpc/rpc.h"
#include "transfer/transport/local/local_transport.h"
#include "transfer/transport/tcp/tcp_transport.h"
#ifdef SUNLIGHT_WITH_RDMA
#include "transfer/transport/rdma/rdma_transport.h"
#endif

namespace sunlight::store {

using transfer::OpCode;
using transfer::SegmentID;
using transfer::TransferRequest;
using transfer::TransferState;
using transfer::TransferStatus;

namespace {

constexpr size_t kPageSize = 4096;

uint8_t* AllocPages(size_t len) {
  const size_t rounded = (len + kPageSize - 1) / kPageSize * kPageSize;
  auto* p = static_cast<uint8_t*>(std::aligned_alloc(kPageSize, rounded));
  if (p != nullptr) std::memset(p, 0, rounded);  // touch: pages really exist before RDMA pins
  return p;
}

}  // namespace

StoreClient::StoreClient(ClientConfig config, MasterApi* master,
                         metadata::MetadataStore* metadata)
    : config_(std::move(config)),
      master_(master),
      metadata_(metadata) {}

StoreClient::~StoreClient() {
  // 0. Stop heartbeating, or the thread could re-mount us right after step 1.
  {
    std::lock_guard lock(hb_mu_);
    hb_stop_ = true;
  }
  hb_cv_.notify_all();
  if (heartbeat_thread_.joinable()) heartbeat_thread_.join();
  // 0b. Stop the SSD tier (it uses our segment, engine and the Master).
  disk_.reset();
  {
    std::lock_guard lock(disk_peers_mu_);
    disk_peers_.clear();
  }
  // 1. Tell the Master first: no new Put lands in our memory after this.
  if (mounted_) master_->UnmountSegment(config_.name);
  // 2. Stop the engine (its transports drain in-flight transfers)...
  engine_.reset();
  // 3. ...and only then free the memory they may have been touching.
  std::free(segment_);
  std::free(staging_);
}

// ---- setup -----------------------------------------------------------------------------

Status StoreClient::Init() {
  if (engine_) return Status::AlreadyExists("client already initialized");
  if (config_.name.empty()) return Status::InvalidArgument("client name is empty");
  engine_ = std::make_unique<transfer::TransferEngine>(config_.name, metadata_);

  // Transports, in routing order: same process first, then the network.
  Status s = Status::OK();
  if (config_.use_local_transport) {
    s = engine_->InstallTransport(std::make_unique<transfer::LocalTransport>());
    if (!s.ok()) return s;
  }
#ifdef SUNLIGHT_WITH_RDMA
  if (config_.transport == "rdma") {
    transfer::RdmaTransportConfig rc;
    rc.listen_host = config_.listen_host;
    s = engine_->InstallTransport(std::make_unique<transfer::RdmaTransport>(rc));
    if (!s.ok()) return s;
  }
#else
  if (config_.transport == "rdma") return Status::InvalidArgument("built without RDMA");
#endif
  transfer::TcpTransportConfig tc;
  tc.listen_host = config_.listen_host;
  s = engine_->InstallTransport(std::make_unique<transfer::TcpTransport>(tc));
  if (!s.ok()) return s;

  // Storage hat: donate memory, register it (peers may read/write it), and
  // only then tell the Master it exists.
  if (config_.global_segment_size > 0) {
    segment_ = AllocPages(config_.global_segment_size);
    if (segment_ == nullptr) return Status::ResourceExhausted("cannot allocate segment");
    s = RegisterBuffer(segment_, config_.global_segment_size);
    if (!s.ok()) return s;
    s = master_->MountSegment(config_.name, reinterpret_cast<uint64_t>(segment_),
                              config_.global_segment_size);
    if (!s.ok()) return s;
    mounted_ = true;
    // SSD tier: only a client that donates RAM has something to offload.
    if (!config_.disk.disk.path.empty()) {
      DiskTierOptions dopt = config_.disk;
      dopt.listen_host = config_.listen_host;
      disk_ = std::make_unique<DiskTier>(config_.name, dopt, master_, engine_.get(), metadata_,
                                         segment_, config_.global_segment_size);
      s = disk_->Start();
      if (!s.ok()) return s;
    }
    if (config_.heartbeat_interval_ms > 0) {
      heartbeat_thread_ = std::thread(&StoreClient::HeartbeatLoop, this);
    }
  } else if (!config_.disk.disk.path.empty()) {
    return Status::InvalidArgument("the SSD tier needs a donated segment (global_segment_size)");
  }
  // User hat: a staging area for unregistered caller buffers. Local-only:
  // no peer ever addresses it.
  if (config_.local_buffer_size > 0) {
    staging_ = AllocPages(config_.local_buffer_size);
    if (staging_ == nullptr) return Status::ResourceExhausted("cannot allocate staging buffer");
    s = engine_->RegisterLocalMemory(staging_, config_.local_buffer_size, "cpu:0",
                                     /*remote_accessible=*/false);
    if (!s.ok()) return s;
    std::lock_guard lock(mu_);
    registered_.emplace_back(reinterpret_cast<uintptr_t>(staging_), config_.local_buffer_size);
    staging_alloc_ = std::make_unique<OffsetAllocator>(config_.local_buffer_size);
  }
  return Status::OK();
}

Status StoreClient::RegisterBuffer(void* addr, size_t len) {
  if (!engine_) return Status::InvalidArgument("call Init() first");
  Status s = engine_->RegisterLocalMemory(addr, len, "cpu:0");
  if (!s.ok()) return s;
  std::lock_guard lock(mu_);
  registered_.emplace_back(reinterpret_cast<uintptr_t>(addr), len);
  return Status::OK();
}

Status StoreClient::UnregisterBuffer(void* addr) {
  if (!engine_) return Status::InvalidArgument("call Init() first");
  Status s = engine_->UnregisterLocalMemory(addr);
  if (!s.ok()) return s;
  std::lock_guard lock(mu_);
  const auto a = reinterpret_cast<uintptr_t>(addr);
  registered_.erase(std::remove_if(registered_.begin(), registered_.end(),
                                   [a](const auto& r) { return r.first == a; }),
                    registered_.end());
  return Status::OK();
}

// ---- local buffers ---------------------------------------------------------------------

bool StoreClient::IsRegistered(const void* p, size_t len) {
  const auto a = reinterpret_cast<uintptr_t>(p);
  std::lock_guard lock(mu_);
  return std::any_of(registered_.begin(), registered_.end(), [&](const auto& r) {
    return a >= r.first && len <= r.second && a - r.first <= r.second - len;
  });
}

Status StoreClient::Stage(size_t len, Local* out) {
  if (!staging_alloc_) {
    return Status::InvalidArgument(
        "buffer is not registered and the client has no staging buffer (local_buffer_size=0)");
  }
  Status s = staging_alloc_->Allocate(len, &out->stage);
  if (!s.ok()) return Status::ResourceExhausted("staging buffer full: " + s.message());
  out->ptr = staging_ + out->stage.offset;
  return Status::OK();
}

void StoreClient::Unstage(Local* l) {
  if (l->stage.valid()) staging_alloc_->Free(l->stage);
  l->stage = Allocation{};
}

// ---- transfer helpers -------------------------------------------------------------------

Status StoreClient::OpenSegment(const std::string& name, SegmentID* id) {
  {
    std::lock_guard lock(mu_);
    auto it = segments_.find(name);
    if (it != segments_.end()) {
      *id = it->second;
      return Status::OK();
    }
  }
  Status s = engine_->OpenSegment(name, id);
  if (!s.ok()) return s;
  std::lock_guard lock(mu_);
  segments_.emplace(name, *id);  // if another thread won the race, keep theirs
  *id = segments_.at(name);
  return Status::OK();
}

void StoreClient::ForgetSegment(const std::string& name) {
  // After a failure the peer may have restarted with new memory: re-read its
  // description next time instead of trusting the cached one.
  std::lock_guard lock(mu_);
  auto it = segments_.find(name);
  if (it == segments_.end()) return;
  engine_->CloseSegment(it->second);
  segments_.erase(it);
}

Status StoreClient::RunBatch(const std::vector<TransferRequest>& reqs, std::vector<bool>* ok) {
  ok->assign(reqs.size(), false);
  if (reqs.empty()) return Status::OK();
  transfer::BatchID b;
  Status s = engine_->AllocateBatchID(reqs.size(), &b);
  if (!s.ok()) return s;
  s = engine_->SubmitTransfer(b, reqs);
  if (!s.ok()) {
    engine_->FreeBatchID(b);
    return s;
  }
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(config_.transfer_timeout_ms);
  TransferStatus st;
  do {
    engine_->GetBatchTransferStatus(b, &st);
    if (st.state != TransferState::kWaiting) break;
    std::this_thread::yield();
  } while (std::chrono::steady_clock::now() < deadline);
  if (st.state == TransferState::kWaiting) {
    // Can't free a batch with transfers in flight; leak it rather than crash.
    return Status::TransportError("transfer timed out");
  }
  for (size_t i = 0; i < reqs.size(); ++i) {
    TransferStatus t;
    (*ok)[i] = engine_->GetTransferStatus(b, i, &t).ok() && t.state == TransferState::kCompleted;
  }
  engine_->FreeBatchID(b);
  return Status::OK();
}

// ---- put ---------------------------------------------------------------------------------

Status StoreClient::Put(const ObjectKey& key, const void* data, size_t len,
                        const ReplicateConfig& cfg) {
  return BatchPut({{key, data, len}}, cfg)[0];
}

std::vector<Status> StoreClient::BatchPut(const std::vector<PutItem>& items,
                                          const ReplicateConfig& cfg) {
  std::vector<Status> result(items.size(), Status::OK());
  if (!engine_) {
    result.assign(items.size(), Status::InvalidArgument("call Init() first"));
    return result;
  }
  struct Job {
    std::vector<ReplicaDesc> replicas;
    Local src;
    bool started = false;  // PutStart succeeded: must end in PutEnd or PutRevoke
  };
  std::vector<Job> jobs(items.size());
  std::vector<TransferRequest> reqs;
  std::vector<size_t> owner;  // reqs[i] belongs to items[owner[i]]

  // 1. Reserve space on the Master and build one WRITE per replica.
  for (size_t i = 0; i < items.size(); ++i) {
    const PutItem& it = items[i];
    if (it.len == 0 || it.data == nullptr) {
      result[i] = Status::InvalidArgument("empty value for key " + it.key);
      continue;
    }
    Job& j = jobs[i];
    if (IsRegistered(it.data, it.len)) {
      j.src.ptr = static_cast<uint8_t*>(const_cast<void*>(it.data));  // zero copy
    } else {
      result[i] = Stage(it.len, &j.src);
      if (!result[i].ok()) continue;
      std::memcpy(j.src.ptr, it.data, it.len);
    }
    result[i] = master_->PutStart(it.key, it.len, cfg, &j.replicas);
    if (!result[i].ok()) continue;
    j.started = true;
    for (const ReplicaDesc& r : j.replicas) {
      SegmentID id;
      Status s = OpenSegment(r.segment, &id);
      if (!s.ok()) {
        result[i] = s;
        break;
      }
      reqs.push_back({OpCode::kWrite, j.src.ptr, id, r.addr, it.len});
      owner.push_back(i);
    }
  }

  // 2. Move every replica of every object in one batch.
  std::vector<bool> ok;
  Status bs = RunBatch(reqs, &ok);
  for (size_t r = 0; r < reqs.size(); ++r) {
    if (bs.ok() && ok[r]) continue;
    Status& res = result[owner[r]];
    if (res.ok()) res = bs.ok() ? Status::TransportError("replica write failed") : bs;
  }

  // 3. Publish or cancel. An object is readable only if EVERY replica landed:
  // a reader may pick any of them.
  for (size_t i = 0; i < items.size(); ++i) {
    Job& j = jobs[i];
    if (j.started) {
      if (result[i].ok()) {
        result[i] = master_->PutEnd(items[i].key);
      } else {
        master_->PutRevoke(items[i].key);
        for (const auto& r : j.replicas) ForgetSegment(r.segment);
      }
    }
    Unstage(&j.src);
  }
  return result;
}

// ---- get ---------------------------------------------------------------------------------

Status StoreClient::Get(const ObjectKey& key, void* buf, size_t len, size_t* size) {
  std::vector<GetItem> items{{key, buf, len}};
  Status s = BatchGet(&items)[0];
  if (size != nullptr) *size = items[0].size;
  return s;
}

Status StoreClient::Get(const ObjectKey& key, std::vector<uint8_t>* out) {
  std::vector<ReplicaDesc> reps;
  Status s = master_->GetReplicaList(key, &reps);  // learn the size first
  if (!s.ok()) return s;
  out->resize(reps.empty() ? 0 : reps[0].size);
  size_t got = 0;
  s = Get(key, out->data(), out->size(), &got);
  out->resize(got);
  return s;
}

std::vector<Status> StoreClient::BatchGet(std::vector<GetItem>* items) {
  std::vector<Status> result(items->size(), Status::OK());
  if (!engine_) {
    result.assign(items->size(), Status::InvalidArgument("call Init() first"));
    return result;
  }
  struct Job {
    std::vector<ReplicaDesc> replicas;  // in the order we'll try them
    size_t next = 0;
    Local dst;
    uint64_t leased_at = 0;
    bool from_disk = false;  // checksummed SSD read: the RAM lease doesn't apply
  };
  std::vector<Job> jobs(items->size());

  // 1. Ask the Master where each object is (this also leases it).
  for (size_t i = 0; i < items->size(); ++i) {
    GetItem& it = (*items)[i];
    Job& j = jobs[i];
    j.leased_at = Now();
    result[i] = master_->GetReplicaList(it.key, &j.replicas);
    if (!result[i].ok()) continue;
    if (j.replicas.empty()) {
      result[i] = Status::NotFound("object has no replica: " + it.key);
      continue;
    }
    it.size = j.replicas[0].size;
    if (it.size > it.len) {
      result[i] = Status::InvalidArgument("buffer too small for " + it.key + ": need " +
                                          std::to_string(it.size));
      continue;
    }
    // Try order: RAM before SSD; within each, our own first (no network).
    std::stable_sort(j.replicas.begin(), j.replicas.end(),
                     [this](const ReplicaDesc& a, const ReplicaDesc& b) {
                       return std::make_pair(a.kind == ReplicaKind::kDisk, a.segment != config_.name) <
                              std::make_pair(b.kind == ReplicaKind::kDisk, b.segment != config_.name);
                     });
    if (IsRegistered(it.buf, it.size)) {
      j.dst.ptr = static_cast<uint8_t*>(it.buf);  // zero copy
    } else {
      result[i] = Stage(it.size, &j.dst);
    }
  }

  // 2. Read. Round 1 tries each object's first replica, all in one batch;
  // objects whose read failed retry their next replica in the next round.
  std::vector<size_t> pending;
  for (size_t i = 0; i < items->size(); ++i) {
    if (result[i].ok()) pending.push_back(i);
  }
  while (!pending.empty()) {
    std::vector<TransferRequest> reqs;
    std::vector<size_t> owner;
    std::vector<bool> done(items->size(), false);
    for (size_t i : pending) {
      Job& j = jobs[i];
      const ReplicaDesc& r = j.replicas[j.next];
      if (r.kind == ReplicaKind::kDisk) {  // S10: SSD copy, read it now
        if (ReadDiskReplica(r, (*items)[i].key, j.dst.ptr, (*items)[i].size).ok()) {
          done[i] = true;
          j.from_disk = true;
        }
        continue;
      }
      SegmentID id;
      Status s = OpenSegment(r.segment, &id);
      if (!s.ok()) continue;  // unreachable: not "done", so the loop below moves on
      reqs.push_back({OpCode::kRead, j.dst.ptr, id, r.addr, (*items)[i].size});
      owner.push_back(i);
    }
    std::vector<bool> ok;
    Status bs = RunBatch(reqs, &ok);
    std::vector<size_t> again;
    for (size_t r = 0; r < reqs.size(); ++r) {
      if (bs.ok() && ok[r]) done[owner[r]] = true;
    }
    for (size_t i : pending) {
      Job& j = jobs[i];
      if (done[i]) continue;
      if (j.next < j.replicas.size() && j.replicas[j.next].kind == ReplicaKind::kMemory) {
        ForgetSegment(j.replicas[j.next].segment);
      }
      if (++j.next < j.replicas.size()) {
        again.push_back(i);
      } else {
        result[i] = Status::TransportError("all replicas failed for " + (*items)[i].key);
      }
    }
    pending = std::move(again);
  }

  // 3. Trust the bytes only if the lease outlived the read: after it
  // expires the Master may have evicted the object and reused the space.
  for (size_t i = 0; i < items->size(); ++i) {
    Job& j = jobs[i];
    if (result[i].ok() && !j.from_disk && Now() - j.leased_at >= config_.lease_ttl_ms) {
      result[i] = Status::Busy("lease expired during read of " + (*items)[i].key + "; retry");
    }
    if (result[i].ok() && j.dst.stage.valid()) {
      std::memcpy((*items)[i].buf, j.dst.ptr, (*items)[i].size);
    }
    Unstage(&j.dst);
  }
  return result;
}

// ---- SSD replicas (S10) ----------------------------------------------------------------

rpc::RpcClient* StoreClient::DiskPeer(const std::string& owner) {
  std::lock_guard lock(disk_peers_mu_);
  auto it = disk_peers_.find(owner);
  if (it != disk_peers_.end()) return it->second.get();
  std::string endpoint;
  if (!metadata_->Get(DiskTier::EndpointKey(owner), &endpoint).ok()) return nullptr;
  auto c = std::make_unique<rpc::RpcClient>(endpoint, static_cast<int>(config_.transfer_timeout_ms));
  rpc::RpcClient* raw = c.get();
  disk_peers_.emplace(owner, std::move(c));
  return raw;
}

Status StoreClient::ReadDiskReplica(const ReplicaDesc& r, const ObjectKey& key, uint8_t* dst,
                                    size_t size) {
  // Our own disk: no network at all.
  if (r.segment == config_.name) {
    if (!disk_) return Status::NotFound("no local disk tier");
    size_t got = 0;
    return disk_->ReadLocal(key, dst, size, &got);
  }
  // A peer's disk: it loads the object into its serve buffer, we READ it.
  rpc::RpcClient* peer = DiskPeer(r.segment);
  if (peer == nullptr) return Status::NotFound("disk owner " + r.segment + " not reachable");
  rpc::Json res;
  Status s = peer->Call("Load", {{"key", key}, {"size", size}}, &res);
  if (!s.ok()) {
    if (s.code() == StatusCode::kTransportError) {  // owner restarted: new endpoint next time
      std::lock_guard lock(disk_peers_mu_);
      disk_peers_.erase(r.segment);
    }
    return s;
  }
  const uint64_t addr = res.at("addr").get<uint64_t>();
  const uint64_t lease = res.at("lease").get<uint64_t>();
  // Our cached description of the owner's segment may predate its serve
  // buffer (registered after we first opened it): on failure, re-read once.
  bool done = false;
  for (int attempt = 0; attempt < 2 && !done; ++attempt) {
    SegmentID id;
    s = OpenSegment(r.segment, &id);
    std::vector<bool> ok;
    if (s.ok()) s = RunBatch({{OpCode::kRead, dst, id, addr, size}}, &ok);
    done = s.ok() && ok[0];
    if (!done) ForgetSegment(r.segment);
  }
  peer->Call("Release", {{"lease", lease}}, nullptr);  // the owner's buffer is free again
  if (!done) {
    return s.ok() ? Status::TransportError("read from " + r.segment + "'s serve buffer failed") : s;
  }
  return Status::OK();
}

// ---- liveness (S8) --------------------------------------------------------------------

void StoreClient::HeartbeatLoop() {
  std::unique_lock lock(hb_mu_);
  while (!hb_stop_) {
    hb_cv_.wait_for(lock, std::chrono::milliseconds(config_.heartbeat_interval_ms));
    if (hb_stop_) break;
    lock.unlock();
    Status s = master_->Heartbeat(config_.name);
    if (s.code() == StatusCode::kNotFound) {
      // The Master declared us dead (we were slow, partitioned, or it
      // restarted) and dropped our segment with everything on it. Offer the
      // same memory again, as a fresh empty segment.
      Status m = master_->MountSegment(config_.name, reinterpret_cast<uint64_t>(segment_),
                                       config_.global_segment_size);
      if (m.ok()) {
        ++remounts_;
        // It also forgot our disk copies: offer them again.
        if (disk_) disk_->Reregister();
      }
    }
    // TransportError (Master unreachable): just keep trying next period.
    lock.lock();
  }
}

// ---- misc --------------------------------------------------------------------------------

bool StoreClient::Exist(const ObjectKey& key) { return master_->Exist(key); }

Status StoreClient::Remove(const ObjectKey& key, bool force) { return master_->Remove(key, force); }

}  // namespace sunlight::store
