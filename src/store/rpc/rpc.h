#pragma once

// Tiny request/response RPC over TCP, used by the Store's control plane
// (client <-> Master). Data never goes through here; only small metadata.
//
// Wire format, both directions: [4-byte big-endian length][JSON body]
//   request : {"method": "PutStart", "args": {...}}
//   response: {"code": <StatusCode>, "msg": "...", "result": {...}}
// One connection carries many requests, one at a time (request, then reply).
//
// Internal header: it exposes nlohmann::json, so only .cc files include it.

#include <atomic>
#include <cstdint>
#include <functional>
#include <list>
#include <mutex>
#include <string>
#include <thread>

#include <nlohmann/json.hpp>

#include "common/status.h"

namespace sunlight::store::rpc {

using Json = nlohmann::json;

inline constexpr uint32_t kMaxFrameBytes = 64u << 20;  // reject absurd lengths

// Returns the result to send back; sets *status on failure.
using Handler = std::function<Json(const std::string& method, const Json& args, Status* status)>;

class RpcServer {
 public:
  RpcServer() = default;
  ~RpcServer();  // Stop()
  RpcServer(const RpcServer&) = delete;
  RpcServer& operator=(const RpcServer&) = delete;

  // port 0 = any free port; see port() afterwards.
  Status Start(const std::string& host, uint16_t port, Handler handler);
  void Stop();  // closes every connection; waits for all threads
  uint16_t port() const { return port_; }

 private:
  struct Conn {
    int fd = -1;  // -1 once the connection thread has closed it
    std::thread thread;
    std::atomic<bool> done{false};
  };
  void AcceptLoop();
  void Serve(Conn* c);
  void ReapFinished();  // join connection threads that already ended

  Handler handler_;
  int listen_fd_ = -1;
  uint16_t port_ = 0;
  std::atomic<bool> stopping_{false};
  std::thread accept_thread_;
  std::mutex conns_mu_;
  std::list<Conn> conns_;  // list: Conn* stays valid while others come and go
};

// One persistent connection to a server, used by one call at a time
// (callers are serialized). Reconnects transparently if the server closed
// the idle connection (e.g. it restarted).
class RpcClient {
 public:
  explicit RpcClient(std::string endpoint, int timeout_ms = 5000);
  ~RpcClient();
  RpcClient(const RpcClient&) = delete;
  RpcClient& operator=(const RpcClient&) = delete;

  // Transport problems -> TransportError; otherwise the server's Status.
  Status Call(const std::string& method, const Json& args, Json* result);

 private:
  Status Connect();
  void Close();

  std::string endpoint_;
  int timeout_ms_;
  std::mutex mu_;
  int fd_ = -1;
};

}  // namespace sunlight::store::rpc
