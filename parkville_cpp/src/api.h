#pragma once

#include "config.h"

namespace pk {

// Starts the HTTP API (all /api/* endpoints, SSE stream + cancel).
// Blocks until the server stops. Returns process exit code.
int run_api_server(const Settings& settings);

}  // namespace pk
