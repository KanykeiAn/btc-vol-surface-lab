#include "sabr.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vsl {

double hagan_vol(double F, double K, double T, const SabrParams& p) {
    const double eps = 1e-7;
    const double one_b = 1.0 - p.beta;
    const double fk = F * K;
    const double log_fk = std::log(F / K);
    const double fk_pow = std::pow(fk, one_b / 2.0);

    const double z = (p.nu / p.alpha) * fk_pow * log_fk;
    double zx = 1.0;  // z / x(z) -> 1 at the money
    if (std::abs(z) >= eps) {
        const double s = std::sqrt(1.0 - 2.0 * p.rho * z + z * z);
        const double x = std::log((s + z - p.rho) / (1.0 - p.rho));
        if (std::abs(x) >= eps) zx = z / x;
    }
    const double l2 = log_fk * log_fk;
    const double denom = fk_pow * (1.0 + one_b * one_b / 24.0 * l2
                                   + std::pow(one_b, 4) / 1920.0 * l2 * l2);
    const double corr = 1.0 + T * (one_b * one_b / 24.0 * p.alpha * p.alpha / std::pow(fk, one_b)
                                   + p.rho * p.beta * p.nu * p.alpha / (4.0 * fk_pow)
                                   + (2.0 - 3.0 * p.rho * p.rho) / 24.0 * p.nu * p.nu);
    return p.alpha / denom * zx * corr;
}

namespace {

using Vec3 = std::array<double, 3>;

SabrParams to_params(const Vec3& x, double beta) {
    return {std::exp(x[0]), beta, std::tanh(x[1]), std::exp(x[2])};
}

// residuals r_i = model_i - market_i
void residuals(const Vec3& x, double beta, double F, double T, const std::vector<double>& K,
               const std::vector<double>& v, std::vector<double>& r) {
    const SabrParams p = to_params(x, beta);
    for (std::size_t i = 0; i < K.size(); ++i) r[i] = hagan_vol(F, K[i], T, p) - v[i];
}

double sumsq(const std::vector<double>& r) {
    double s = 0.0;
    for (double e : r) s += e * e;
    return s;
}

// Solve the 3x3 system A d = b (A symmetric positive definite after damping).
bool solve3(std::array<std::array<double, 3>, 3> A, Vec3 b, Vec3& d) {
    for (int c = 0; c < 3; ++c) {
        int piv = c;
        for (int r = c + 1; r < 3; ++r)
            if (std::abs(A[r][c]) > std::abs(A[piv][c])) piv = r;
        if (std::abs(A[piv][c]) < 1e-300) return false;
        std::swap(A[c], A[piv]);
        std::swap(b[c], b[piv]);
        for (int r = c + 1; r < 3; ++r) {
            const double f = A[r][c] / A[c][c];
            for (int k = c; k < 3; ++k) A[r][k] -= f * A[c][k];
            b[r] -= f * b[c];
        }
    }
    for (int r = 2; r >= 0; --r) {
        double s = b[r];
        for (int k = r + 1; k < 3; ++k) s -= A[r][k] * d[k];
        d[r] = s / A[r][r];
    }
    return true;
}

}  // namespace

SabrFit calibrate(double F, double T, const std::vector<double>& K, const std::vector<double>& vols,
                  double beta, int max_iter, double tol) {
    const std::size_t n = K.size();
    if (n < 3 || vols.size() != n) throw std::invalid_argument("need >= 3 strikes and matching vols");

    // start: alpha from the vol nearest the money, mild negative skew, moderate vol-of-vol
    std::size_t atm = 0;
    for (std::size_t i = 1; i < n; ++i)
        if (std::abs(std::log(K[i] / F)) < std::abs(std::log(K[atm] / F))) atm = i;
    Vec3 x = {std::log(vols[atm] * std::pow(F, 1.0 - beta)), std::atanh(-0.1), std::log(1.0)};

    std::vector<double> r(n), r_try(n), Jcol(3 * n);
    residuals(x, beta, F, T, K, vols, r);
    double cost = sumsq(r);
    double lambda = 1e-3;
    int it = 0;
    bool converged = false;

    for (; it < max_iter; ++it) {
        // forward-difference Jacobian, column-major in Jcol
        for (int j = 0; j < 3; ++j) {
            Vec3 xh = x;
            const double h = 1e-7 * std::max(1.0, std::abs(x[j]));
            xh[j] += h;
            residuals(xh, beta, F, T, K, vols, r_try);
            for (std::size_t i = 0; i < n; ++i) Jcol[j * n + i] = (r_try[i] - r[i]) / h;
        }
        std::array<std::array<double, 3>, 3> JtJ{};
        Vec3 Jtr{};
        for (int a = 0; a < 3; ++a) {
            for (int b = 0; b < 3; ++b) {
                double s = 0.0;
                for (std::size_t i = 0; i < n; ++i) s += Jcol[a * n + i] * Jcol[b * n + i];
                JtJ[a][b] = s;
            }
            double s = 0.0;
            for (std::size_t i = 0; i < n; ++i) s += Jcol[a * n + i] * r[i];
            Jtr[a] = -s;
        }

        bool improved = false;
        for (int tries = 0; tries < 20 && !improved; ++tries) {
            auto A = JtJ;
            for (int a = 0; a < 3; ++a) A[a][a] *= (1.0 + lambda);
            Vec3 d{};
            if (!solve3(A, Jtr, d)) { lambda *= 10; continue; }
            Vec3 xn = {x[0] + d[0], x[1] + d[1], x[2] + d[2]};
            xn[1] = std::clamp(xn[1], -6.0, 6.0);          // |rho| < 0.99999
            residuals(xn, beta, F, T, K, vols, r_try);
            const double cn = sumsq(r_try);
            if (std::isfinite(cn) && cn < cost) {
                const double rel = (cost - cn) / std::max(cost, 1e-300);
                x = xn;
                r.swap(r_try);
                cost = cn;
                lambda = std::max(lambda / 10, 1e-12);
                improved = true;
                if (rel < tol || cost < 1e-24) converged = true;
            } else {
                lambda *= 10;
            }
        }
        if (!improved || converged) { converged = converged || !improved; break; }
    }
    return {to_params(x, beta), std::sqrt(cost / static_cast<double>(n)), it, converged};
}

}  // namespace vsl
