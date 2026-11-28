#include "transfer/transport/tcp/tcp_transport.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cstring>

#include "transfer/transport/tcp/wire.h"

namespace sunlight::transfer {

namespace {

std::string RpcKey(const std::string& segment) { return "sunlight/rpc/" + segment; }

void* ToPtr(uint64_t addr) { return reinterpret_cast<void*>(static_cast<uintptr_t>(addr)); }

// "127.0.0.1:5000" -> sockaddr_in. IPv4 only for now.
bool ParseEndpoint(const std::string& ep, sockaddr_in* out) {
  const size_t colon = ep.rfind(':');
  if (colon == std::string::npos) return false;
  unsigned port = 0;
  const char* first = ep.data() + colon + 1;
  const char* last = ep.data() + ep.size();
  auto [ptr, ec] = std::from_chars(first, last, port);
  if (ec != std::errc() || ptr != last || port == 0 || port > 65535) return false;

  std::memset(out, 0, sizeof(*out));
  out->sin_family = AF_INET;
  out->sin_port = htons(static_cast<uint16_t>(port));
  const std::string host = ep.substr(0, colon);
  return inet_pton(AF_INET, host.c_str(), &out->sin_addr) == 1;
}

void SetNoDelay(int fd) {
  int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

void SetTimeouts(int fd, int ms) {
  timeval tv{};
  tv.tv_sec = ms / 1000;
  tv.tv_usec = (ms % 1000) * 1000;
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

}  

TcpTransport::TcpTransport(TcpTransportConfig config) : config_(std::move(config)) {}

//lifecycle

Status TcpTransport::Start(const TransportContext& ctx) {
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(config_.listen_port);
  if (inet_pton(AF_INET, config_.listen_host.c_str(), &addr.sin_addr) != 1) {
    return Status::InvalidArgument("bad listen_host: " + config_.listen_host);
  }

  int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return Status::TransportError(std::string("socket: ") + std::strerror(errno));
  int one = 1;
  setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (bind(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      listen(fd, 128) != 0) {
    const std::string err = std::strerror(errno);
    close(fd);
    return Status::TransportError("bind/listen: " + err);
  }
  // With port 0 the kernel chose one: ask which.
  socklen_t len = sizeof(addr);
  getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);
  port_ = ntohs(addr.sin_port);

  local_ = ctx.local;
  store_ = ctx.store;
  rpc_key_ = RpcKey(local_->name());
  Status s = store_->Put(rpc_key_, config_.listen_host + ":" + std::to_string(port_));
  if (!s.ok()) {
    close(fd);
    return s;
  }

  listen_fd_ = fd;
  accept_thread_ = std::thread(&TcpTransport::AcceptLoop, this);
  const size_t n = std::max<size_t>(1, config_.num_workers);
  std::lock_guard lock(mu_);  // SubmitSlices reads workers_ under mu_
  for (size_t i = 0; i < n; ++i) workers_.emplace_back(&TcpTransport::WorkerLoop, this);
  return Status::OK();
}

TcpTransport::~TcpTransport() {
  {
    std::lock_guard lock(mu_);
    stopping_ = true;
  }
  cv_.notify_all();
  for (std::thread& t : workers_) t.join();
  for (Slice* s : queue_) s->MarkFailed();
  queue_.clear();

  if (listen_fd_ < 0) return; 

  {
    std::lock_guard lock(conns_mu_);
    server_stopping_ = true;
    for (int fd : server_fds_) shutdown(fd, SHUT_RDWR);
  }
  shutdown(listen_fd_, SHUT_RDWR);
  accept_thread_.join();  
  close(listen_fd_);

  std::vector<std::thread> threads;
  {
    std::lock_guard lock(conns_mu_);
    threads.swap(server_threads_);
  }
  for (std::thread& t : threads) t.join();
  (void)store_->Remove(rpc_key_);
}

//client side 

Status TcpTransport::SubmitSlices(const std::vector<Slice*>& slices) {
  {
    std::lock_guard lock(mu_);
    if (workers_.empty()) return Status::TransportError("tcp transport not started");
    if (stopping_) return Status::TransportError("tcp transport is shutting down");
    queue_.insert(queue_.end(), slices.begin(), slices.end());
  }
  cv_.notify_all();
  return Status::OK();
}

void TcpTransport::WorkerLoop() {
  // Connection pool OWNED by this thread: endpoint -> socket. No locking
  // needed, and one socket is never used by two threads at once.
  std::unordered_map<std::string, int> conns;
  while (true) {
    Slice* slice = nullptr;
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [this] { return stopping_ || !queue_.empty(); });
      if (stopping_) break;
      slice = queue_.front();
      queue_.pop_front();
    }
    if (Execute(slice, &conns)) {
      slice->MarkSuccess();
    } else {
      slice->MarkFailed();
    }
  }
  for (auto& [endpoint, fd] : conns) close(fd);
}

bool TcpTransport::Execute(Slice* slice, std::unordered_map<std::string, int>* conns) {
  const std::string& peer = slice->task->target->name;
  std::string endpoint;
  if (!ResolveEndpoint(peer, &endpoint).ok()) return false;

  int fd = -1;
  auto it = conns->find(endpoint);
  if (it != conns->end()) {
    fd = it->second;
  } else {
    fd = Connect(endpoint);
    if (fd < 0) {
      ForgetEndpoint(peer);  // maybe it restarted on a new port: re-resolve next time
      return false;
    }
    conns->emplace(endpoint, fd);
  }

  if (DoRequest(fd, *slice)) return true;
  // Any failure leaves the stream in an unknown position: drop the connection.
  close(fd);
  conns->erase(endpoint);
  return false;
}

bool TcpTransport::DoRequest(int fd, const Slice& s) {
  WireRequest req;
  req.opcode = static_cast<uint8_t>(s.opcode);
  req.addr = s.target_addr;
  req.length = s.length;
  if (!SendAll(fd, &req, sizeof(req))) return false;

  uint8_t status = kWireBadRequest;
  if (s.opcode == OpCode::kWrite) {
    // header, payload  ->  status
    return SendAll(fd, s.source, s.length) && RecvAll(fd, &status, 1) && status == kWireOk;
  }
  // header  ->  status, payload (straight into our registered buffer)
  return RecvAll(fd, &status, 1) && status == kWireOk && RecvAll(fd, s.source, s.length);
}

Status TcpTransport::ResolveEndpoint(const std::string& segment, std::string* endpoint) {
  {
    std::lock_guard lock(endpoints_mu_);
    auto it = endpoints_.find(segment);
    if (it != endpoints_.end()) {
      *endpoint = it->second;
      return Status::OK();
    }
  }
  std::string value;  // metadata lookup WITHOUT the lock (may be a network call)
  Status s = store_->Get(RpcKey(segment), &value);
  if (!s.ok()) return s;
  std::lock_guard lock(endpoints_mu_);
  endpoints_[segment] = value;
  *endpoint = value;
  return Status::OK();
}

void TcpTransport::ForgetEndpoint(const std::string& segment) {
  std::lock_guard lock(endpoints_mu_);
  endpoints_.erase(segment);
}

int TcpTransport::Connect(const std::string& endpoint) const {
  sockaddr_in addr;
  if (!ParseEndpoint(endpoint, &addr)) return -1;
  int fd = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd < 0) return -1;
  SetTimeouts(fd, config_.io_timeout_ms);
  SetNoDelay(fd);
  if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

void TcpTransport::AcceptLoop() {
  while (true) {
    int fd = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return;  
    }
    SetNoDelay(fd);
    std::lock_guard lock(conns_mu_);
    if (server_stopping_) {
      close(fd);
      return;
    }
    server_fds_.push_back(fd);
    server_threads_.emplace_back(&TcpTransport::ServeConnection, this, fd);
  }
}

void TcpTransport::ServeConnection(int fd) {
  while (ServeOne(fd)) {
  }
  {
    std::lock_guard lock(conns_mu_);
    server_fds_.erase(std::find(server_fds_.begin(), server_fds_.end(), fd));
  }
  close(fd);
}

// Handles one request. Returns false to close the connection.
bool TcpTransport::ServeOne(int fd) {
  WireRequest req;
  if (!RecvAll(fd, &req, sizeof(req))) return false;  

  uint8_t status = kWireOk;
  if (req.magic != kWireMagic || req.opcode > static_cast<uint8_t>(OpCode::kWrite)) {
    status = kWireBadRequest;
  } else if (!local_->Contains(ToPtr(req.addr), req.length)) {
    status = kWireOutOfRange;
  }
  if (status != kWireOk) {
    SendAll(fd, &status, 1);
    return false;
  }

  void* mem = ToPtr(req.addr);
  bool ok;
  if (static_cast<OpCode>(req.opcode) == OpCode::kWrite) {
    // recv directly into the registered buffer: no staging copy.
    ok = RecvAll(fd, mem, req.length) && SendAll(fd, &status, 1);
  } else {
    ok = SendAll(fd, &status, 1) && SendAll(fd, mem, req.length);
  }
  return ok;
}

} 
