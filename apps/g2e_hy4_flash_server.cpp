// SPDX-License-Identifier: Apache-2.0
// Dedicated Tencent Hy4.1-flash (220B-A12B, PP-2 Dual-Gaudi2 + Host RAM Engram + Card-1 DFly2.1)
// OpenAI-compatible HTTP server.
#include "server/common.hpp"

int main(int argc, char** argv) {
    g2e::server::Options opt;
    opt.port = 8009;
    opt.reasoning_parser = "hy4";
    if (int rc = g2e::server::parse_server_options(argc, argv, opt)) return rc;
    return g2e::server::run_http_server(g2e::server::make_hy4_flash_backend(std::move(opt)));
}
