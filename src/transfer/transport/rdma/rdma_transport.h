#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <vector>

#include "transfer/topology/topology.h"
#include "transfer/transport/rdma/rdma_context.h"
#include "transfer/transport/transport.h"

namespace sunlight::transfer {

struct RdmaTransportConfig {
  std::vector<std::string> devices;       // empty = every RDMA device on the machine
  int gid_index = -1;                     // -1 = auto
  size_t slice_size = 64 * 1024;          // Used Mooncake's default. 
  int max_wr = 256;                       // outstanding work requests per QP
  std::string listen_host = "127.0.0.1";  // handshake server
  uint16_t listen_port = 0;               // 0 = any free port
  std::string topology_json;              // empty = discover from /sys
};

class RdmaTransport final : public Transport {
 public:
  explicit RdmaTransport(RdmaTransportConfig config = {});
  ~RdmaTransport() override;
  RdmaTransport(const RdmaTransport&) = delete;
  RdmaTransport& operator=(const RdmaTransport&) = delete;

  const char* name() const override { return "rdma"; }
  Status Start(const TransportContext& ctx) override;
  bool CanReach(const SegmentDesc& target) const override;  // peer published RDMA info?
  size_t preferred_slice_size() const override { return config_.slice_size; }
  Status SubmitSlices(const std::vector<Slice*>& slices) override;
  Status OnRegisterMemory(const BufferDesc& buf) override;
  void OnUnregisterMemory(uint64_t addr) override;

  uint16_t port() const { return port_; }
  std::vector<std::string> devices() const;

 private:
  struct WorkItem;

  // A registered local buffer: one memory region per NIC.
  struct LocalMr {
    size_t length = 0;
    std::string location;
    bool remote = true;                 // publish its rkeys to peers?
    std::map<std::string, ibv_mr*> mr;  // NIC name -> MR
  };
  struct RemoteBuf {
    size_t length = 0;
    std::map<std::string, uint32_t> rkey;  // NIC name -> rkey
  };
  struct PeerInfo {
    std::string endpoint;
    std::vector<std::string> nics;
    std::map<uint64_t, RemoteBuf> buffers;  // by start address
    const RemoteBuf* Find(uint64_t addr, size_t len) const;
  };
  // Our end of an RC queue pair to one (peer, local NIC, peer NIC).
  struct Connection {
    std::string peer;
    RdmaContext* ctx = nullptr;
    ibv_qp* qp = nullptr;
    std::mutex mu;
    int inflight = 0;                // posted, completion not yet seen
    std::deque<WorkItem*> waiting;   // over max_wr: posted as completions free slots
    bool broken = false;             // QP hit an error: never used again
  };
  struct WorkItem {
    Slice* slice;
    Connection* conn;
    uint32_t lkey;
    uint32_t rkey;
  };

  Status Publish();
  Status GetPeer(const std::string& segment, bool refresh,
                 std::shared_ptr<const PeerInfo>* out) const;
  void ForgetPeer(const std::string& segment) const;
  Status GetConnection(const std::string& peer, const std::string& endpoint, RdmaContext* ctx,
                       const std::string& peer_nic, Connection** out);
  RdmaContext* ContextFor(const std::string& nic) const;

  void Route(Slice* slice);                     // choose NICs/keys/QP, then Post
  void Post(Connection* c, WorkItem* w);        // flow control
  bool PostNow(Connection* c, WorkItem* w);     // ibv_post_send; c->mu held
  void Finish(Slice* slice, bool ok);           // report + outstanding_--
  void PollLoop(RdmaContext* ctx);
  void AcceptLoop();
  void ServeHandshake(int fd);
  bool WaitIdle(int timeout_ms);

  RdmaTransportConfig config_;
  const LocalSegment* local_ = nullptr;
  metadata::MetadataStore* store_ = nullptr;
  Topology topology_;
  std::vector<std::unique_ptr<RdmaContext>> contexts_;

  mutable std::shared_mutex mrs_mu_;
  std::map<uint64_t, LocalMr> mrs_;  // by start address

  mutable std::mutex peers_mu_;
  mutable std::map<std::string, std::shared_ptr<const PeerInfo>> peers_;

  std::mutex conns_mu_;
  std::map<std::string, Connection*> conns_;            // "peer|lnic|rnic" -> live QP
  std::vector<std::unique_ptr<Connection>> all_conns_;  // owns all, broken ones too
  std::mutex passive_mu_;
  std::vector<ibv_qp*> passive_qps_;  // QPs we created for peers' handshakes

  std::atomic<size_t> outstanding_{0};  // slices accepted, not yet reported
  std::atomic<size_t> next_hint_{0};
  std::atomic<bool> stop_pollers_{false};
  std::vector<std::thread> pollers_;    // one per NIC, busy-polls its CQ

  std::atomic<bool> stopping_{false};
  int listen_fd_ = -1;
  uint16_t port_ = 0;
  std::thread accept_thread_;
  bool started_ = false;
};

std::string RdmaKey(const std::string& segment); 

}  
