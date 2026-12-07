// Minimal self-checking tests (no framework needed). Exit code 0 = all passed.
#include <cmath>
#include <cstdio>
#include <vector>

#include "sabr.hpp"

static int failures = 0;
#define CHECK(cond, msg)                                    \
    do {                                                    \
        if (!(cond)) { std::printf("FAIL: %s\n", msg); ++failures; } \
        else std::printf("ok:   %s\n", msg);                \
    } while (0)

int main() {
    // 1. ATM, beta = 1, T -> 0: implied vol equals alpha
    {
        const vsl::SabrParams p{0.5, 1.0, -0.3, 0.8};
        CHECK(std::abs(vsl::hagan_vol(100.0, 100.0, 1e-8, p) - 0.5) < 1e-9, "ATM short-maturity vol == alpha");
    }
    // 2. calibration recovers known parameters exactly
    {
        const double F = 50000.0, T = 30.0 / 365.0;
        const vsl::SabrParams truth{0.6, 1.0, -0.3, 1.4};
        std::vector<double> K, v;
        for (int i = 0; i < 15; ++i) {
            const double k = -0.35 + 0.05 * i;
            K.push_back(F * std::exp(k));
            v.push_back(vsl::hagan_vol(F, K.back(), T, truth));
        }
        const vsl::SabrFit fit = vsl::calibrate(F, T, K, v, 1.0);
        CHECK(fit.rmse < 1e-8, "calibration rmse ~ 0 on model-generated smile");
        CHECK(std::abs(fit.params.alpha - 0.6) < 1e-5, "alpha recovered");
        CHECK(std::abs(fit.params.rho + 0.3) < 1e-4, "rho recovered");
        CHECK(std::abs(fit.params.nu - 1.4) < 1e-4, "nu recovered");
    }
    // 3. noisy smile: fit stays sensible, |rho| < 1, nu > 0
    {
        const double F = 100.0, T = 0.25;
        const vsl::SabrParams truth{0.45, 1.0, -0.5, 2.0};
        std::vector<double> K, v;
        for (int i = 0; i < 11; ++i) {
            K.push_back(F * std::exp(-0.5 + 0.1 * i));
            v.push_back(vsl::hagan_vol(F, K.back(), T, truth) + ((i % 2) ? 0.003 : -0.003));
        }
        const vsl::SabrFit fit = vsl::calibrate(F, T, K, v, 1.0);
        CHECK(fit.rmse < 0.004, "noisy smile fitted to the noise level");
        CHECK(std::abs(fit.params.rho) < 1.0 && fit.params.nu > 0.0, "parameters stay valid");
    }
    std::printf(failures ? "%d FAILED\n" : "all passed\n", failures);
    return failures ? 1 : 0;
}
