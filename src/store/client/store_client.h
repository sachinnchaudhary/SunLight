#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <thread>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/status.h"
#include "metadata/metadata_store.h"
#include "store/allocator/offset_allocator.h"
#include "store/client/disk_tier.h"
#include "store/clock.h"
#include "store/master/master_api.h"
#include "store/types.h"
#include "transfer/engine.h"

namespace sunlight::store {

namespace rpc {
class RpcClient;
}

struct ClientConfig {
  std::string name;  // unique: our segment name and our TransferEngine name
  // Storage hat: bytes of our RAM donated to the cluster pool (0 = none).
  uint64_t global_segment_size = 0;
  // User hat: registered staging RAM for Put/Get on buffers the caller did
  // not register (0 = caller must use RegisterBuffer'd memory).
  uint64_t local_buffer_size = 0;
  // Data path to other clients: "tcp" (anywhere) or "rdma" (NICs; TCP fallback).
  // Same-process segments always use the zero-copy LocalTransport.
  std::string transport = "tcp";
  // Several clients in ONE process (store_bench --role=all) use an in-process
  // memcpy; turn this off to force their traffic through the network transport.
  bool use_local_transport = true;
  std::string listen_host = "127.0.0.1";
  // Must match the Master's: a read that outlives the lease is not trusted.
  uint64_t lease_ttl_ms = 10'000;
  uint64_t transfer_timeout_ms = 30'000;
  // Storage hat: tell the Master we're alive this often (must be well under
  // the Master's client_ttl_ms). 0 = never (the Master will drop us).
  uint64_t heartbeat_interval_ms = 1'000;

  // ---- SSD tier (S10): set disk.disk.path to enable (storage hat only) ----
  // Objects the Master picks are copied from our RAM to this local SSD; a
  // Get that finds no RAM copy reads them back from here.
  DiskTierOptions disk;
};

// The Store library an application links: the "Client" of Mooncake Store.
//
//   Put(key, bytes):  Master.PutStart -> TE WRITE to every replica
//                     -> Master.PutEnd (or PutRevoke if any write failed)
//   Get(key, buf):    Master.GetReplicaList (grants a lease) -> pick a replica
//                     (our own segment first) -> TE READ -> lease still valid?
//
// The Master only sees metadata; bytes go client-to-client. Thread-safe.
class StoreClient {
 public:
  // master and metadata (for the Transfer Engine) are not owned.
  StoreClient(ClientConfig config, MasterApi* master, metadata::MetadataStore* metadata);
  ~StoreClient();  // unmounts our segment first, so nobody gets sent here again
  StoreClient(const StoreClient&) = delete;
  StoreClient& operator=(const StoreClient&) = delete;

  // Transfer Engine + transports, donated segment (mounted on the Master),
  // staging buffer. Call once before anything else.
  Status Init();

  // Zero-copy: Put/Get on memory inside a registered buffer skips staging.
  Status RegisterBuffer(void* addr, size_t len);
  Status UnregisterBuffer(void* addr);

  Status Put(const ObjectKey& key, const void* data, size_t len, const ReplicateConfig& cfg = {});
  // Reads into buf (len bytes available); *size = object length.
  Status Get(const ObjectKey& key, void* buf, size_t len, size_t* size);
  Status Get(const ObjectKey& key, std::vector<uint8_t>* out);  // convenience
  bool Exist(const ObjectKey& key);
  Status Remove(const ObjectKey& key, bool force = false);

  // Batches share one Transfer Engine batch, so N objects move in parallel.
  struct PutItem {
    ObjectKey key;
    const void* data;
    size_t len;
  };
  std::vector<Status> BatchPut(const std::vector<PutItem>& items, const ReplicateConfig& cfg = {});
  struct GetItem {
    ObjectKey key;
    void* buf;
    size_t len;
    size_t size = 0;  // out: object length
  };
  std::vector<Status> BatchGet(std::vector<GetItem>* items);

  const std::string& name() const { return config_.name; }
  // How often the Master had dropped us and we mounted again (S8).
  uint64_t remounts() const { return remounts_.load(); }
  transfer::TransferEngine* engine() { return engine_.get(); }
  DiskTier* disk() { return disk_.get(); }  // nullptr unless the SSD tier is on

 private:
  // A caller pointer we can hand to the TE: either inside registered memory
  // already, or a staging copy.
  struct Local {
    uint8_t* ptr = nullptr;
    Allocation stage;  // valid() = staged; must be freed
  };
  bool IsRegistered(const void* p, size_t len);
  Status Stage(size_t len, Local* out);
  void Unstage(Local* l);
  Status OpenSegment(const std::string& name, transfer::SegmentID* id);
  void ForgetSegment(const std::string& name);
  // Run requests as one TE batch; per-request success.
  Status RunBatch(const std::vector<transfer::TransferRequest>& reqs, std::vector<bool>* ok);
  uint64_t Now() const { return NowMs(); }
  void HeartbeatLoop();
  // A replica that lives on an SSD: ours (local read) or a peer's (RPC Load
  // into its serve buffer -> TE READ -> RPC Release). dst is registered.
  Status ReadDiskReplica(const ReplicaDesc& r, const ObjectKey& key, uint8_t* dst, size_t size);
  rpc::RpcClient* DiskPeer(const std::string& owner);

  ClientConfig config_;
  MasterApi* master_;
  metadata::MetadataStore* metadata_;
  std::unique_ptr<transfer::TransferEngine> engine_;

  uint8_t* segment_ = nullptr;  // donated memory
  bool mounted_ = false;

  // Heartbeat thread (storage hat only).
  std::thread heartbeat_thread_;
  std::mutex hb_mu_;
  std::condition_variable hb_cv_;
  bool hb_stop_ = false;
  std::atomic<uint64_t> remounts_{0};
  uint8_t* staging_ = nullptr;
  std::unique_ptr<OffsetAllocator> staging_alloc_;

  std::mutex mu_;  // guards the two maps below
  std::vector<std::pair<uintptr_t, size_t>> registered_;  // [start, len)
  std::unordered_map<std::string, transfer::SegmentID> segments_;

  std::unique_ptr<DiskTier> disk_;  // S10
  std::mutex disk_peers_mu_;
  std::unordered_map<std::string, std::unique_ptr<rpc::RpcClient>> disk_peers_;
};

}  // namespace sunlight::store
