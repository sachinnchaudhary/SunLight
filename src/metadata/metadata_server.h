#pragma once

#include <cstdint>
#include <string>
#include <thread>

#include "common/status.h"
#include "metadata/metadata_store.h"
 

namespace sunlight::metadata {  
    class MetadataServer {  
        public:  
        MetadataServer() = default; 
        ~MetadataServer();  

        MetadataServer(const MetadataServer&) = delete;  
        MetadataServer& operator=(const MetadataServer&) = delete; 

        Status Start(const std::string& host, uint16_t port);  
        void Stop();  
        uint16_t port() const {return port_;}  
        std::string endpoint() const {return host_ + ":" + std::to_string(port_);  }
        
        private:   
        void AcceptLoop();  
        void ServeConnection(int fd);  

        void Handle(const std::string& start_line, const std::string& body, int* code, std::string* out);  
        InMemoryMetadataStore store_;  
        std::string host_;  
        uint16_t port_ = 0;  
        int listen_fd_ = -1;  
        std::thread accept_thread_;    
    };  
}

