#include <sycl/sycl.hpp>
#include <iostream>
namespace ex = sycl::ext::oneapi::experimental;
int main() {
    for (auto& p : sycl::platform::get_platforms())
        for (auto& d : p.get_devices()) {
            if (!d.is_gpu()) continue;
            std::cout << d.get_info<sycl::info::device::name>() << " / " << p.get_info<sycl::info::platform::name>() << "\n";
            try {
                auto combos = d.get_info<ex::info::device::matrix_combinations>();
                for (auto& c : combos)
                    std::cout << "  M" << c.msize << " N" << c.nsize << " K" << c.ksize << " A" << (int)c.atype << " B" << (int)c.btype << " C" << (int)c.ctype << " D" << (int)c.dtype << "\n";
                if (combos.empty()) std::cout << "  no matrix combinations\n";
            } catch (std::exception& e) { std::cout << "  err " << e.what() << "\n"; }
        }
}
