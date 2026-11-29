#include "router.cu"

// The historical router owns both the graph and its executable. Give the
// rollout a bounded capture cache without altering the scorer/branch library.
extern "C" int pi05_graph_destroy(RoutedGraph* state) {
    auto rc = cudaGraphExecDestroy(state->exec);
    auto graph_rc = cudaGraphDestroy(state->graph);
    delete state;
    return rc == cudaSuccess ? graph_rc : rc;
}
