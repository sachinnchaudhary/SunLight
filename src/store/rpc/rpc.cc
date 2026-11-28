#include "store/rpc/rpc.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cstring>

#include "transfer/transport/tcp/wire.h"  // SendAll / RecvAll

namespace sunlight::store::rpc {

using transfer::RecvAll;
using transfer::SendAll;

namespace {

bool ParseEndpoint(const std::string& ep, sockaddr_in* out) {
  const size_t colon = ep.rfind(':');
  if (colon == std::string::npos) return false;
  *out = sockaddr_in{};
  out->sin_family = AF_INET;
  try {
    const int port = std::stoi(ep.substr(colon + 1));
    if (port < 0 || port > 65535) return false;
    out->sin_port = htons(static_cast<uint16_t>(port));
  } catch (...) {
    return false;
  }
  return inet_pton(AF_INET, ep.substr(0, colon).c_str(), &out->sin_addr) == 1;
}

void SetTimeouts(int fd, int ms) {
  timeval tv{ms / 1000, (ms % 1000) * 1000};
  setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void NoDelay(int fd) {  // small request/reply messages: don't wait to batch them
  const int one = 1;
  setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

// ---- framing -----------------------------------------------------------------------

bool WriteFrame(int fd, const std::string& body) {
  if (body.size() > kMaxFrameBytes) return false;
  const uint32_t len = htonl(static_cast<uint32_t>(body.size()));
  return SendAll(fd, &len, sizeof(len)) && SendAll(fd, body.data(), body.size());
}

bool ReadFrame(int fd, std::string* body) {
  uint32_t len = 0;
  if (!RecvAll(fd, &len, sizeof(len))) return false;
  len = ntohl(len);
  if (len > kMaxFrameBytes) return false;  // garbage or hostile: drop the connection
  body->resize(len);
  return len == 0 || RecvAll(fd, body->data(), len);
}

}  // namespace

// ---- server ---------------------------------------------------------------------------

RpcServer::~RpcServer() { Stop(); }

Status RpcServer::Start(const std::string& host, uint16_t port, Handler handler) {
  if (listen_fd_ >= 0) return Status::AlreadyExists("rpc server already started");
  sockaddr_in addr{};
  if (!ParseEndpoint(host + ":" + std::to_string(port), &addr)) {
    return Status::InvalidArgument("bad listen address " + host);
  }
  handler_ = std::move(handler);
  listen_fd_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  const int one = 1;
  setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  if (bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      listen(listen_fd_, 128) != 0) {
    const std::string err = std::strerror(errno);
    close(listen_fd_);
    listen_fd_ = -1;
    return Status::TransportError("rpc bind/listen: " + err);
  }
  socklen_t len = sizeof(addr);
  getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len);
  port_ = ntohs(addr.sin_port);
  stopping_ = false;
  accept_thread_ = std::thread(&RpcServer::AcceptLoop, this);
  return Status::OK();
}

void RpcServer::Stop() {
  if (listen_fd_ < 0) return;
  stopping_ = true;
  shutdown(listen_fd_, SHUT_RDWR);  // wakes accept()
  accept_thread_.join();
  close(listen_fd_);
  listen_fd_ = -1;
  {
    // Wake every connection thread blocked in recv(). Only fds still open
    // (fd >= 0) are touched: a thread sets fd = -1 under this lock BEFORE
    // closing, so we can never shut down a reused fd number.
    std::lock_guard lock(conns_mu_);
    for (Conn& c : conns_) {
      if (c.fd >= 0) shutdown(c.fd, SHUT_RDWR);
    }
  }
  for (Conn& c : conns_) c.thread.join();  // accept thread is gone: list is stable
  conns_.clear();
}

void RpcServer::ReapFinished() {
  std::lock_guard lock(conns_mu_);
  for (auto it = conns_.begin(); it != conns_.end();) {
    if (it->done) {
      it->thread.join();
      it = conns_.erase(it);
    } else {
      ++it;
    }
  }
}

void RpcServer::AcceptLoop() {
  while (!stopping_) {
    const int fd = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR || errno == ECONNABORTED) continue;
      return;  // shutdown() from Stop()
    }
    NoDelay(fd);
    ReapFinished();  // keep a long-running server from piling up dead threads
    std::lock_guard lock(conns_mu_);
    Conn& c = conns_.emplace_back();
    c.fd = fd;
    c.thread = std::thread(&RpcServer::Serve, this, &c);
  }
}

void RpcServer::Serve(Conn* c) {
  int fd;
  {
    std::lock_guard lock(conns_mu_);
    fd = c->fd;
  }
  std::string body;
  while (!stopping_ && ReadFrame(fd, &body)) {
    Json reply;
    const Json req = Json::parse(body, nullptr, /*allow_exceptions=*/false);
    if (!req.is_object() || !req.contains("method") || !req["method"].is_string()) {
      reply = {{"code", static_cast<int>(StatusCode::kInvalidArgument)},
               {"msg", "malformed request"},
               {"result", nullptr}};
    } else {
      Status st = Status::OK();
      Json result;
      try {
        result = handler_(req["method"].get<std::string>(),
                          req.contains("args") ? req["args"] : Json::object(), &st);
      } catch (const std::exception& e) {  // e.g. a missing/mistyped argument
        st = Status::InvalidArgument(std::string("bad arguments: ") + e.what());
      }
      reply = {{"code", static_cast<int>(st.code())}, {"msg", st.message()}, {"result", result}};
    }
    if (!WriteFrame(fd, reply.dump())) break;
  }
  {
    std::lock_guard lock(conns_mu_);
    c->fd = -1;  // Stop() must not shutdown() this number any more
  }
  close(fd);
  c->done = true;
}

// ---- client ---------------------------------------------------------------------------

RpcClient::RpcClient(std::string endpoint, int timeout_ms)
    : endpoint_(std::move(endpoint)), timeout_ms_(timeout_ms) {}

RpcClient::~RpcClient() { Close(); }

void RpcClient::Close() {
  if (fd_ >= 0) close(fd_);
  fd_ = -1;
}

Status RpcClient::Connect() {
  sockaddr_in addr{};
  if (!ParseEndpoint(endpoint_, &addr)) return Status::InvalidArgument("bad endpoint " + endpoint_);
  fd_ = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
  if (fd_ < 0) return Status::TransportError("socket failed");
  SetTimeouts(fd_, timeout_ms_);
  NoDelay(fd_);
  if (connect(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    const std::string err = std::strerror(errno);
    Close();
    return Status::TransportError("connect " + endpoint_ + ": " + err);
  }
  return Status::OK();
}

Status RpcClient::Call(const std::string& method, const Json& args, Json* result) {
  std::lock_guard lock(mu_);
  if (fd_ >= 0) {
    pollfd p{fd_, POLLIN, 0};
    if (poll(&p, 1, 0) != 0) Close();
  }
  if (fd_ < 0) {
    Status s = Connect();
    if (!s.ok()) return s;
  }

  const Json req = {{"method", method}, {"args", args}};
  std::string body;
  if (!WriteFrame(fd_, req.dump()) || !ReadFrame(fd_, &body)) {
    Close();  // the stream is out of sync now; next call reconnects
    return Status::TransportError("rpc " + method + " to " + endpoint_ + " failed");
  }
  const Json rep = Json::parse(body, nullptr, /*allow_exceptions=*/false);
  if (!rep.is_object() || !rep.contains("code")) {
    Close();
    return Status::TransportError("malformed rpc reply");
  }
  const auto code = static_cast<StatusCode>(rep["code"].get<int>());
  if (code != StatusCode::kOk) return Status(code, rep.value("msg", ""));
  if (result != nullptr) *result = rep.contains("result") ? rep["result"] : Json();
  return Status::OK();
}

}
