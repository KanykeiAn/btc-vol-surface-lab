// SABR (Hagan et al. 2002) lognormal implied volatility and per-expiry calibration.
//
// Calibration fits (alpha, rho, nu) with beta fixed, by Levenberg-Marquardt on the
// unconstrained parameters  alpha = exp(x0), rho = tanh(x1), nu = exp(x2),
// so every iterate is a valid SABR model without box constraints.
#pragma once

#include <cstddef>
#include <vector>

namespace vsl {

struct SabrParams {
    double alpha;
    double beta;
    double rho;
    double nu;
};

struct SabrFit {
    SabrParams params;
    double rmse;        // root-mean-square error in implied-vol units
    int iterations;
    bool converged;
};

// Hagan lognormal implied vol for one strike.
double hagan_vol(double F, double K, double T, const SabrParams& p);

// Fit one expiry. K and vols must have the same length (>= 3).
SabrFit calibrate(double F, double T, const std::vector<double>& K,
                  const std::vector<double>& vols, double beta = 1.0,
                  int max_iter = 200, double tol = 1e-12);

}  // namespace vsl
