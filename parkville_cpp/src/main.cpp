// parkville-agent entry point.
// Loads .env + environment config, warns on missing required DB
// settings, then serves the API. llama-server is managed externally
// by scripts/start.sh (one command starts both).

#include "api.h"
#include "config.h"
#include "llama_client.h"
#include "models.h"
#include "repository.h"
#include "util.h"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int missing_required(const pk::Settings& s) {
    int n = 0;
    if (s.effective_db_host().empty()) {
        std::fprintf(stderr, "[parkville-agent] WARNING: DB_HOST not set\n");
        ++n;
    }
    if (s.effective_db_name().empty()) {
        std::fprintf(stderr, "[parkville-agent] WARNING: DB_NAME not set\n");
        ++n;
    }
    if (s.effective_db_user().empty()) {
        std::fprintf(stderr, "[parkville-agent] WARNING: DB_USER not set\n");
        ++n;
    }
    return n;
}

}  // namespace

int main(int argc, char** argv) {
    std::string env_file;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--env" && i + 1 < argc)
            env_file = argv[++i];

    pk::Settings s = pk::load_settings(env_file);

    std::fprintf(stderr,
                 "[parkville-agent] %s | env=%s | api=: %d | llm=%s\n",
                 s.app_name.c_str(), s.app_env.c_str(), s.api_port,
                 s.llm_base_url.c_str());

    int missing = missing_required(s);
    if (missing)
        std::fprintf(stderr,
                     "[parkville-agent] %d required DB setting(s) missing; "
                     "falling back to in-memory repository\n", missing);

    auto health = pk::check_llm_health();
    if (health.value("ok", false))
        std::fprintf(stderr, "[parkville-agent] llama-server reachable at %s\n",
                     s.llm_base_url.c_str());
    else
        std::fprintf(stderr,
                     "[parkville-agent] WARNING: llama-server not reachable "
                     "at %s (%s) - start it with scripts/start.sh\n",
                     s.llm_base_url.c_str(),
                     health.value("error", "unknown").c_str());

    return pk::run_api_server(s);
}
