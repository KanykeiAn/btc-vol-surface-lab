// C interface so Python can call the library through ctypes (no build-time Python dependency).
#include <vector>

#include "sabr.hpp"

extern "C" {

// Implied vols for n strikes.
void vsl_sabr_vols(double F, double T, double alpha, double beta, double rho, double nu,
                   const double* K, double* out, int n) {
    const vsl::SabrParams p{alpha, beta, rho, nu};
    for (int i = 0; i < n; ++i) out[i] = vsl::hagan_vol(F, K[i], T, p);
}

// Calibrate many expiries in one call.
// Slice s uses quotes [offsets[s], offsets[s+1]) of K and vols.
// out has 5 doubles per slice: alpha, rho, nu, rmse, iterations. Returns 0 on success.
int vsl_sabr_calibrate_batch(int n_slices, const double* F, const double* T, const int* offsets,
                             const double* K, const double* vols, double beta, double* out) {
    try {
        for (int s = 0; s < n_slices; ++s) {
            const int a = offsets[s], b = offsets[s + 1];
            std::vector<double> k(K + a, K + b), v(vols + a, vols + b);
            const vsl::SabrFit fit = vsl::calibrate(F[s], T[s], k, v, beta);
            out[5 * s + 0] = fit.params.alpha;
            out[5 * s + 1] = fit.params.rho;
            out[5 * s + 2] = fit.params.nu;
            out[5 * s + 3] = fit.rmse;
            out[5 * s + 4] = fit.iterations;
        }
    } catch (...) {
        return 1;
    }
    return 0;
}

}  // extern "C"
