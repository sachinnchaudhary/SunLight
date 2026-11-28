#include "transfer/transport/rdma/rdma_transport.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <limits>
#include <random>

#include <nlohmann/json.hpp>

#include "metadata/metadata_store.h"
#include "transfer/transport/tcp/wire.h"  // SendAll / RecvAll

namespace sunlight::transfer {

namespace {

constexpr uint32_t kHandshakeMagic = 0x534C5248;  // "SLRH"
constexpr int kHandshakeTimeoutMs = 3000;

// Initiator -> peer: "make a QP on your NIC `nic` and connect it to mine".
struct HandshakeRequest {
  uint32_t magic = kHandshakeMagic;
  char nic[64] = {};
  QpInfo qp;
};
// Peer -> initiator: status 0 + the peer QP's info, or an error code.
struct HandshakeReply {
  uint32_t status = 0;  // 0 ok, 1 unknown NIC, 2 QP setup failed
  QpInfo qp;
};
static_assert(sizeof(HandshakeRequest) == 96 && sizeof(HandshakeReply) == 32);

uint32_t RandomPsn() {
  static thread_local std::mt19937 rng{std::random_device{}()};
  return rng() & 0xffffff;  // PSNs are 24 bits
}

void SetTimeouts(int fd, int ms) {
  timeval tv{ms / 1000, (ms % 1000) * 1000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

bool ParseEndpoint(const std::string& ep, sockaddr_in* out) {
  const size_t colon = ep.rfind(':');
  if (colon == std::string::npos) return false;
  *out = sockaddr_in{};
  out->sin_family = AF_INET;
  try {
    out->sin_port = htons(static_cast<uint16_t>(std::stoi(ep.substr(colon + 1))));
  } catch (...) {
    return false;
  }
  return inet_pton(AF_INET, ep.substr(0, colon).c_str(), &out->sin_addr) == 1;
}

// Client side of the handshake: one short TCP exchange.
Status Handshake(const std::string& endpoint, const std::string& peer_nic, const QpInfo& mine,
                 QpInfo* theirs) {
  sockaddr_in addr{};
  const int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return Status::TransportError("socket failed");
  SetTimeouts(fd, kHandshakeTimeoutMs);

  HandshakeRequest req;
  std::memcpy(req.nic, peer_nic.data(), peer_nic.size());
  req.qp = mine;
  HandshakeReply rep;
  const bool io_ok = connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0 &&
                     SendAll(fd, &req, sizeof(req)) && RecvAll(fd, &rep, sizeof(rep));
  close(fd);
  if (!io_ok) return Status::TransportError("RDMA handshake with " + endpoint + " failed");
  if (rep.status != 0) {
    return Status::TransportError("peer refused handshake on " + peer_nic +
                                  " (code " + std::to_string(rep.status) + ")");
  }
  *theirs = rep.qp;
  return Status::OK();
}

} 

std::string RdmaKey(const std::string& segment) { return "sunlight/rdma/" + segment; }

const RdmaTransport::RemoteBuf* RdmaTransport::PeerInfo::Find(uint64_t addr, size_t len) const {
  auto it = buffers.upper_bound(addr);
  if (it == buffers.begin()) return nullptr;
  --it;  // last buffer starting at or before addr
  const uint64_t off = addr - it->first;
  return (off <= it->second.length && len <= it->second.length - off) ? &it->second : nullptr;
}

RdmaTransport::RdmaTransport(RdmaTransportConfig config) : config_(std::move(config)) {}

//lifecycle

Status RdmaTransport::Start(const TransportContext& ctx) {
  if (started_) return Status::AlreadyExists("rdma transport already started");
  local_ = ctx.local;
  store_ = ctx.store;

  // 1. Open the NICs.
  std::vector<std::string> names = config_.devices;
  if (names.empty()) {
    int n = 0;
    if (ibv_device** list = ibv_get_device_list(&n)) {
      for (int i = 0; i < n; ++i) names.emplace_back(ibv_get_device_name(list[i]));
      ibv_free_device_list(list);
    }
  }
  if (names.empty()) return Status::TransportError("no RDMA device on this machine");
  Status last = Status::OK();
  for (const std::string& name : names) {
    std::unique_ptr<RdmaContext> c;
    RdmaContext::Options opt;
    opt.gid_index = config_.gid_index;
    opt.max_wr = config_.max_wr;
    last = RdmaContext::Open(name, opt, &c);
    if (last.ok()) contexts_.push_back(std::move(c));
  }
  if (contexts_.empty()) return last;  // none usable: report why the last one failed

  // 2. Topology (Step 10): which NIC is close to which memory. Best effort:
  // an empty topology just means "any NIC".
  if (!config_.topology_json.empty()) {
    Status s = Topology::Parse(config_.topology_json, &topology_);
    if (!s.ok()) return s;
  } else {
    Topology::Discover("/sys", &topology_);
  }
  PublishTopology(store_, local_->name(), topology_);

  // 3. Handshake server.
  sockaddr_in addr{};
  if (!ParseEndpoint(config_.listen_host + ":" + std::to_string(config_.listen_port), &addr)) {
    return Status::InvalidArgument("bad listen_host " + config_.listen_host);
  }
  listen_fd_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  const int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      listen(listen_fd_, 64) != 0) {
    const std::string err = std::strerror(errno);
    close(listen_fd_);
    listen_fd_ = -1;
    return Status::TransportError("rdma handshake bind/listen: " + err);
  }
  socklen_t len = sizeof(addr);
  getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
  port_ = ntohs(addr.sin_port);

  // 4. Threads. started_ first so the destructor knows to stop them.
  started_ = true;
  for (auto& c : contexts_) pollers_.emplace_back(&RdmaTransport::PollLoop, this, c.get());
  accept_thread_ = std::thread(&RdmaTransport::AcceptLoop, this);
  return Publish();
}

bool RdmaTransport::WaitIdle(int timeout_ms) {
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  while (outstanding_.load() != 0) {
    if (std::chrono::steady_clock::now() > deadline) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  return true;
}

RdmaTransport::~RdmaTransport() {
  if (started_) {
   
    stopping_ = true;
    shutdown(listen_fd_, SHUT_RDWR); 
    accept_thread_.join();
    close(listen_fd_);

    if (!WaitIdle(5000)) {
      std::lock_guard lock(conns_mu_);
      for (auto& c : all_conns_) {
        ibv_qp_attr a{};
        a.qp_state = IBV_QPS_ERR;
        ibv_modify_qp(c->qp, &a, IBV_QP_STATE);
      }
    }
    WaitIdle(5000);
    stop_pollers_ = true;
    for (auto& t : pollers_) t.join();

    for (auto& c : all_conns_) ibv_destroy_qp(c->qp);
    for (ibv_qp* qp : passive_qps_) ibv_destroy_qp(qp);
    store_->Remove(RdmaKey(local_->name()));
  }
  for (auto& [addr, m] : mrs_) {
    for (auto& [nic, mr] : m.mr) ibv_dereg_mr(mr);
  }
  contexts_.clear();  // ~RdmaContext: CQ, PD, device
}

std::vector<std::string> RdmaTransport::devices() const {
  std::vector<std::string> out;
  for (const auto& c : contexts_) out.push_back(c->name());
  return out;
}

RdmaContext* RdmaTransport::ContextFor(const std::string& nic) const {
  for (const auto& c : contexts_) {
    if (c->name() == nic) return c.get();
  }
  return nullptr;
}

//memory registration

Status RdmaTransport::OnRegisterMemory(const BufferDesc& buf) {
  LocalMr m;
  m.length = buf.length;
  m.location = buf.location;
  m.remote = buf.remote_accessible;
  void* ptr = reinterpret_cast<void*>(static_cast<uintptr_t>(buf.addr));
  for (auto& c : contexts_) {
    ibv_mr* mr = nullptr;
    Status s = c->RegisterMemory(ptr, buf.length, buf.remote_accessible, &mr);
    if (!s.ok()) {
      for (auto& [nic, done] : m.mr) ibv_dereg_mr(done);
      return s;
    }
    m.mr[c->name()] = mr;
  }
  {
    std::unique_lock lock(mrs_mu_);
    mrs_[buf.addr] = std::move(m);
  }
  return Publish();
}

void RdmaTransport::OnUnregisterMemory(uint64_t addr) {
  {
    std::unique_lock lock(mrs_mu_);
    auto it = mrs_.find(addr);
    if (it == mrs_.end()) return;
    for (auto& [nic, mr] : it->second.mr) ibv_dereg_mr(mr);
    mrs_.erase(it);
  }
  Publish();
}

Status RdmaTransport::Publish() {
  if (!started_) return Status::OK();  // Start() publishes once it's ready
  nlohmann::json j;
  j["endpoint"] = config_.listen_host + ":" + std::to_string(port_);
  j["nics"] = devices();
  j["buffers"] = nlohmann::json::array();
  {
    std::shared_lock lock(mrs_mu_);
    for (const auto& [addr, m] : mrs_) {
      // Local-only buffers still get MRs (we need their lkey as a source)
      // but no published rkey: peers have nothing to address them with.
      if (!m.remote) continue;
      nlohmann::json keys = nlohmann::json::object();
      for (const auto& [nic, mr] : m.mr) keys[nic] = mr->rkey;
      j["buffers"].push_back({{"addr", addr}, {"length", m.length}, {"rkey", keys}});
    }
  }
  return store_->Put(RdmaKey(local_->name()), j.dump());
}

// ---- peers ----------------------------------------------------------------------

Status RdmaTransport::GetPeer(const std::string& segment, bool refresh,
                              std::shared_ptr<const PeerInfo>* out) const {
  if (!refresh) {
    std::lock_guard lock(peers_mu_);
    auto it = peers_.find(segment);
    if (it != peers_.end()) {
      *out = it->second;
      return Status::OK();
    }
  }
  std::string text;
  Status s = store_->Get(RdmaKey(segment), &text);
  if (!s.ok()) return s;

  const nlohmann::json j = nlohmann::json::parse(text, nullptr, /*allow_exceptions=*/false);
  auto p = std::make_shared<PeerInfo>();
  try {
    p->endpoint = j.at("endpoint").get<std::string>();
    p->nics = j.at("nics").get<std::vector<std::string>>();
    for (const auto& b : j.at("buffers")) {
      RemoteBuf rb;
      rb.length = b.at("length").get<size_t>();
      rb.rkey = b.at("rkey").get<std::map<std::string, uint32_t>>();
      p->buffers[b.at("addr").get<uint64_t>()] = std::move(rb);
    }
  } catch (const nlohmann::json::exception& e) {
    return Status::InvalidArgument("bad rdma metadata for " + segment + ": " + e.what());
  }
  if (p->nics.empty()) return Status::InvalidArgument(segment + " published no RDMA NICs");

  std::lock_guard lock(peers_mu_);
  peers_[segment] = p;
  *out = std::move(p);
  return Status::OK();
}

void RdmaTransport::ForgetPeer(const std::string& segment) const {
  std::lock_guard lock(peers_mu_);
  peers_.erase(segment);
}

bool RdmaTransport::CanReach(const SegmentDesc& target) const {
  std::shared_ptr<const PeerInfo> p;
  return GetPeer(target.name, false, &p).ok();
}

// ---- connections ------------------------------------------------------------

Status RdmaTransport::GetConnection(const std::string& peer, const std::string& endpoint,
                                    RdmaContext* ctx, const std::string& peer_nic,
                                    Connection** out) {
  const std::string key = peer + "|" + ctx->name() + "|" + peer_nic;
  std::lock_guard lock(conns_mu_);
  if (auto it = conns_.find(key); it != conns_.end()) {
    std::lock_guard cl(it->second->mu);
    if (!it->second->broken) {
      *out = it->second;
      return Status::OK();
    }
  }

  auto c = std::make_unique<Connection>();
  c->peer = peer;
  c->ctx = ctx;
  Status s = ctx->CreateQp(&c->qp);
  if (!s.ok()) return s;
  const uint32_t psn = RandomPsn();
  QpInfo theirs;
  s = Handshake(endpoint, peer_nic, ctx->Describe(c->qp, psn), &theirs);
  if (s.ok()) s = ctx->Connect(c->qp, theirs, psn);
  if (!s.ok()) {
    ibv_destroy_qp(c->qp);
    return s;
  }
  conns_[key] = c.get();
  *out = c.get();
  all_conns_.push_back(std::move(c));
  return Status::OK();
}

void RdmaTransport::AcceptLoop() {
  while (!stopping_) {
    const int fd = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return;  // shutdown() from the destructor, or a fatal error
    }
    SetTimeouts(fd, kHandshakeTimeoutMs);
    ServeHandshake(fd);  // short: a QP setup, no data
    close(fd);
  }
}

void RdmaTransport::ServeHandshake(int fd) {
  HandshakeRequest req;
  if (!RecvAll(fd, &req, sizeof(req)) || req.magic != kHandshakeMagic) return;
  req.nic[sizeof(req.nic) - 1] = '\0';  // never trust the peer to terminate it

  HandshakeReply rep;
  RdmaContext* ctx = ContextFor(req.nic);
  ibv_qp* qp = nullptr;
  if (ctx == nullptr) {
    rep.status = 1;
  } else if (!ctx->CreateQp(&qp).ok()) {
    rep.status = 2;
  } else {
    const uint32_t psn = RandomPsn();
    // Connect BEFORE replying: our QP must be ready to receive by the time
    // the initiator starts sending.
    if (ctx->Connect(qp, req.qp, psn).ok()) {
      rep.qp = ctx->Describe(qp, psn);
      std::lock_guard lock(passive_mu_);
      passive_qps_.push_back(qp);
    } else {
      ibv_destroy_qp(qp);
      rep.status = 2;
    }
  }
  SendAll(fd, &rep, sizeof(rep));
}

// ---- data path ----------------------------------------------------------------

Status RdmaTransport::SubmitSlices(const std::vector<Slice*>& slices) {
  outstanding_ += slices.size();
  for (Slice* s : slices) Route(s);
  return Status::OK();
}

void RdmaTransport::Finish(Slice* slice, bool ok) {
  ok ? slice->MarkSuccess() : slice->MarkFailed();  // last touch of the slice
  outstanding_.fetch_sub(1);
}

void RdmaTransport::Route(Slice* s) {
  if (s->length > std::numeric_limits<uint32_t>::max()) return Finish(s, false);  // sge limit
  const std::string& peer_name = s->task->target->name;
  const size_t hint = next_hint_.fetch_add(1, std::memory_order_relaxed);

  // 1. Remote side: the peer's rkey for the target range.
  std::shared_ptr<const PeerInfo> peer;
  if (!GetPeer(peer_name, false, &peer).ok()) return Finish(s, false);
  const RemoteBuf* rb = peer->Find(s->target_addr, s->length);
  if (rb == nullptr) {  // maybe registered after we cached: look again once
    if (!GetPeer(peer_name, true, &peer).ok()) return Finish(s, false);
    rb = peer->Find(s->target_addr, s->length);
    if (rb == nullptr) return Finish(s, false);
  }

  // 2. Local side: our MR for the source range, and which NIC to use.
  RdmaContext* ctx = nullptr;
  uint32_t lkey = 0;
  {
    std::shared_lock lock(mrs_mu_);
    const uint64_t addr = reinterpret_cast<uint64_t>(s->source);
    auto it = mrs_.upper_bound(addr);
    if (it == mrs_.begin()) return Finish(s, false);
    --it;
    const uint64_t off = addr - it->first;
    if (off > it->second.length || s->length > it->second.length - off) return Finish(s, false);

    std::string nic;
    if (topology_.SelectNic(it->second.location, 0, hint, &nic).ok()) ctx = ContextFor(nic);
    if (ctx == nullptr) ctx = contexts_[hint % contexts_.size()].get();  // not in topology
    lkey = it->second.mr.at(ctx->name())->lkey;
  }

  // 3. Peer NIC: the same name if it has one (same machine / symmetric
  // nodes), otherwise spread across its NICs.
  const std::string& rnic =
      std::find(peer->nics.begin(), peer->nics.end(), ctx->name()) != peer->nics.end()
          ? ctx->name()
          : peer->nics[hint % peer->nics.size()];
  auto rk = rb->rkey.find(rnic);
  if (rk == rb->rkey.end()) return Finish(s, false);  // not remote-accessible

  Connection* c = nullptr;
  if (!GetConnection(peer_name, peer->endpoint, ctx, rnic, &c).ok()) return Finish(s, false);
  Post(c, new WorkItem{s, c, lkey, rk->second});
}

void RdmaTransport::Post(Connection* c, WorkItem* w) {
  std::unique_lock lock(c->mu);
  if (!c->broken) {
    if (c->inflight >= c->ctx->max_wr()) {  // send queue full: wait for a completion
      c->waiting.push_back(w);
      return;
    }
    if (PostNow(c, w)) return;
    c->broken = true;
  }
  lock.unlock();
  Finish(w->slice, false);
  delete w;
}

bool RdmaTransport::PostNow(Connection* c, WorkItem* w) {
  const Slice* s = w->slice;
  ibv_sge sge{};
  sge.addr = reinterpret_cast<uint64_t>(s->source);
  sge.length = static_cast<uint32_t>(s->length);
  sge.lkey = w->lkey;

  ibv_send_wr wr{};
  ibv_send_wr* bad = nullptr;
  wr.wr_id = reinterpret_cast<uint64_t>(w);  // comes back in the completion
  wr.sg_list = &sge;
  wr.num_sge = 1;
  // One-sided: WRITE pushes our bytes into peer memory, READ pulls them.
  wr.opcode = s->opcode == OpCode::kWrite ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ;
  wr.send_flags = IBV_SEND_SIGNALED;  // we want a completion for every slice
  wr.wr.rdma.remote_addr = s->target_addr;
  wr.wr.rdma.rkey = w->rkey;
  if (ibv_post_send(c->qp, &wr, &bad) != 0) return false;
  ++c->inflight;
  return true;
}

void RdmaTransport::PollLoop(RdmaContext* ctx) {
  ibv_wc wc[64];
  std::vector<WorkItem*> failed;
  while (!stop_pollers_.load(std::memory_order_relaxed)) {
    const int n = ibv_poll_cq(ctx->cq(), 64, wc);
    if (n <= 0) {
      std::this_thread::yield();  // busy-poll: lowest latency, costs one core
      continue;
    }
    for (int i = 0; i < n; ++i) {
      auto* w = reinterpret_cast<WorkItem*>(wc[i].wr_id);
      Connection* c = w->conn;
      const bool ok = wc[i].status == IBV_WC_SUCCESS;
      {
        std::lock_guard lock(c->mu);
        --c->inflight;
        if (!ok) c->broken = true;  // an RC QP in error is dead for good
        while (!c->broken && !c->waiting.empty() && c->inflight < c->ctx->max_wr()) {
          WorkItem* next = c->waiting.front();
          c->waiting.pop_front();
          if (!PostNow(c, next)) {
            c->broken = true;
            failed.push_back(next);
          }
        }
        if (c->broken) {  // nothing more will be posted here
          failed.insert(failed.end(), c->waiting.begin(), c->waiting.end());
          c->waiting.clear();
        }
      }
      // Errors like a bad rkey mean our cached view of the peer is stale.
      if (!ok) ForgetPeer(c->peer);
      Finish(w->slice, ok);
      delete w;
      for (WorkItem* f : failed) {
        Finish(f->slice, false);
        delete f;
      }
      failed.clear();
    }
  }
}

}  // namespace sunlight::transfer
