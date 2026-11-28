#include "metadata/metadata_server.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>

#include "metadata/http.h"

namespace sunlight::metadata {

namespace {

constexpr size_t kMaxValue = 16 * 1024 * 1024;  
constexpr const char* kPrefix = "/metadata?key=";

const char* Reason(int code) {
  switch (code) {
    case 200: return "OK";
    case 400: return "Bad Request";
    case 404: return "Not Found";
    case 405: return "Method Not Allowed";
    default: return "Internal Server Error";
  }
}

}  

MetadataServer::~MetadataServer() { Stop(); }

Status MetadataServer::Start(const std::string& host, uint16_t port) {
  if (listen_fd_ >= 0) return Status::AlreadyExists("metadata server already running");

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
    return Status::InvalidArgument("bad host: " + host);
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
  socklen_t len = sizeof(addr);
  getsockname(fd, reinterpret_cast<sockaddr*>(&addr), &len);

  host_ = host;
  port_ = ntohs(addr.sin_port);
  listen_fd_ = fd;
  accept_thread_ = std::thread(&MetadataServer::AcceptLoop, this);
  return Status::OK();
}

void MetadataServer::Stop() {
  if (listen_fd_ < 0) return;
  shutdown(listen_fd_, SHUT_RDWR);  // wakes accept()
  accept_thread_.join();
  close(listen_fd_);
  listen_fd_ = -1;
}

void MetadataServer::AcceptLoop() {
  while (true) {
    int fd = accept4(listen_fd_, nullptr, nullptr, SOCK_CLOEXEC);
    if (fd < 0) {
      if (errno == EINTR) continue;
      return;  
    }
    timeval tv{};
    tv.tv_sec = 2;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    ServeConnection(fd);
    close(fd);
  }
}

void MetadataServer::ServeConnection(int fd) {
  http::Message req;
  int code = 400;
  std::string body;
  if (http::ReadMessage(fd, kMaxValue, &req)) {
    Handle(req.start_line, req.body, &code, &body);
  }
  const std::string resp = "HTTP/1.1 " + std::to_string(code) + " " + Reason(code) +
                           "\r\nContent-Length: " + std::to_string(body.size()) +
                           "\r\nConnection: close\r\n\r\n" + body;
  http::WriteAll(fd, resp);
}

void MetadataServer::Handle(const std::string& start_line, const std::string& body,
                            int* code, std::string* out) {
  // "METHOD TARGET HTTP/1.1"
  const size_t sp1 = start_line.find(' ');
  const size_t sp2 = start_line.find(' ', sp1 + 1);
  if (sp1 == std::string::npos || sp2 == std::string::npos) {
    *code = 400;
    return;
  }
  const std::string method = start_line.substr(0, sp1);
  const std::string target = start_line.substr(sp1 + 1, sp2 - sp1 - 1);

  std::string key;
  if (target.rfind(kPrefix, 0) != 0 ||
      !http::UrlDecode(std::string_view(target).substr(std::strlen(kPrefix)), &key) ||
      key.empty()) {
    *code = target.rfind("/metadata", 0) == 0 ? 400 : 404;
    return;
  }

  if (method == "GET") {
    *code = store_.Get(key, out).ok() ? 200 : 404;
  } else if (method == "PUT") {
    *code = store_.Put(key, body).ok() ? 200 : 500;
  } else if (method == "DELETE") {
    *code = store_.Remove(key).ok() ? 200 : 404;
  } else {
    *code = 405;
  }
}

}  
