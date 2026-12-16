// The SYCL context (one in-order queue), shared by rsycl.cpp and blocks.cpp. SYCL builds only.
#pragma once
#ifndef RSYCL_STUB
#include <sycl/sycl.hpp>
struct rsycl_ctx {
    sycl::queue q;
};
#endif
