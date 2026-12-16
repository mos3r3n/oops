/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_QUANTILECONSERVINGUPDATE_H_
#define OOPS_ASSIMILATION_QUANTILECONSERVINGUPDATE_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace oops {
namespace qceff {

/// Quantile-conserving update of the prior ensemble of one observed quantity
/// (Anderson 2022, MWR 150, 1061-1074, Part I; Part III for the point mass at a bound).
///
/// A continuous prior PDF is fitted to the prior ensemble and multiplied by a normal
/// likelihood N(yo, r). Each member keeps its prior quantile: y_a = F_a^-1(F_b(y_b)).
/// For a normal prior the closed form is used, which is the EAKF. For the other priors the
/// prior and posterior CDFs are computed by quadrature in u = ln(y - bound), which resolves
/// the gamma density near the bound for any shape parameter, on nodes uniform in u merged
/// with nodes uniform in y around the observation.
///
/// With a point mass at the bound (e.g. zero precipitation, clear-air reflectivity), the
/// prior is p0 delta(bound) + (1 - p0) f(y), p0 = fraction of members at the bound. The
/// posterior point mass is p0 L(bound) normalised with the continuous mass. Members at the
/// bound take the prior quantiles p0 (r + 0.5) / n0, r = 0..n0-1 in member order, and stay
/// at the bound when their quantile is below the posterior point mass.

enum class Prior {Normal, Gamma, Lognormal};

struct Distribution {
  Prior prior = Prior::Normal;
  double bound = 0.0;            ///< lower bound (gamma, lognormal)
  bool pointMass = false;        ///< point mass at the bound
  double boundTolerance = 0.0;   ///< members <= bound + tolerance are at the bound
};

enum class Status {Updated = 0, NoSpread, AllAtBound, Fallback, NStatus};

inline std::string statusName(const Status st) {
  switch (st) {
    case Status::Updated: return "updated";
    case Status::NoSpread: return "no prior spread (unchanged)";
    case Status::AllAtBound: return "all members at the bound (unchanged)";
    case Status::Fallback: return "member below the bound or degenerate fit (normal used)";
    default: return "unknown";
  }
}

inline Prior priorFromString(const std::string & name) {
  if (name == "normal") return Prior::Normal;
  if (name == "gamma") return Prior::Gamma;
  if (name == "lognormal") return Prior::Lognormal;
  throw std::runtime_error("qceff: unknown prior '" + name +
                           "' (normal, gamma or lognormal)");
}

namespace detail {

/// EAKF (normal prior, normal likelihood), unbiased sample variance
inline Status normalUpdate(const std::vector<double> & yb, const double yo, const double r,
                           std::vector<double> & ya) {
  const size_t n = yb.size();
  const double mean = std::accumulate(yb.begin(), yb.end(), 0.0) / n;
  double var = 0.0;
  for (const double y : yb) var += (y - mean) * (y - mean);
  var /= (n - 1);
  ya = yb;
  if (!(var > 0.0)) return Status::NoSpread;
  const double gain = var / (var + r);
  const double scale = std::sqrt(1.0 - gain);
  const double meanA = mean + gain * (yo - mean);
  for (size_t i = 0; i < n; ++i) ya[i] = meanA + scale * (yb[i] - mean);
  return Status::Updated;
}

/// Trapezoid cumulative integral of w over u (cum[0] = 0)
inline void cumulative(const std::vector<double> & u, const std::vector<double> & w,
                       std::vector<double> & cum) {
  cum.assign(u.size(), 0.0);
  for (size_t j = 1; j < u.size(); ++j) {
    cum[j] = cum[j - 1] + 0.5 * (w[j] + w[j - 1]) * (u[j] - u[j - 1]);
  }
}

/// Linear interpolation of cum (normalised by its last value) at uq
inline double cdfAt(const std::vector<double> & u, const std::vector<double> & cum,
                    const double uq) {
  const double total = cum.back();
  if (uq <= u.front()) return 0.0;
  if (uq >= u.back()) return 1.0;
  const size_t j = std::upper_bound(u.begin(), u.end(), uq) - u.begin();
  const double t = (uq - u[j - 1]) / (u[j] - u[j - 1]);
  return (cum[j - 1] + t * (cum[j] - cum[j - 1])) / total;
}

/// Inverse of the normalised cumulative cum at probability p (u where cdf = p)
inline double inverseCdf(const std::vector<double> & u, const std::vector<double> & cum,
                         const double p) {
  const double target = std::min(std::max(p, 0.0), 1.0) * cum.back();
  if (target <= cum.front()) return u.front();
  if (target >= cum.back()) return u.back();
  const size_t j = std::lower_bound(cum.begin(), cum.end(), target) - cum.begin();
  const double dc = cum[j] - cum[j - 1];
  const double t = dc > 0.0 ? (target - cum[j - 1]) / dc : 0.0;
  return u[j - 1] + t * (u[j] - u[j - 1]);
}

}  // namespace detail

/// Updates the full prior members \p yb (one observed quantity) to \p ya.
/// \p r is the observation error variance; \p nquad the number of quadrature nodes.
inline Status update(const std::vector<double> & yb, const double yo, const double r,
                     const Distribution & dist, std::vector<double> & ya,
                     const size_t nquad = 2000) {
  const size_t n = yb.size();
  ya = yb;
  if (n < 2) return Status::NoSpread;
  if (dist.prior == Prior::Normal) return detail::normalUpdate(yb, yo, r, ya);

  // members at the bound and the continuous part, x = y - bound > 0
  const double b = dist.bound;
  std::vector<size_t> atBound;
  std::vector<double> xc;
  for (size_t i = 0; i < n; ++i) {
    const double x = yb[i] - b;
    if (x <= dist.boundTolerance) {
      if (!dist.pointMass) return detail::normalUpdate(yb, yo, r, ya) == Status::Updated ?
                                  Status::Fallback : Status::NoSpread;
      atBound.push_back(i);
    } else {
      xc.push_back(x);
    }
  }
  const size_t n0 = atBound.size();
  const size_t nc = xc.size();
  if (nc == 0) {
    return Status::AllAtBound;   // no continuous part to fit: an ensemble cannot create it
  }
  const double p0 = static_cast<double>(n0) / n;

  // fit the continuous prior: log density in u = ln x (log f(x) + ln x), up to a constant
  const double mc = std::accumulate(xc.begin(), xc.end(), 0.0) / nc;
  double vc = 0.0;
  for (const double x : xc) vc += (x - mc) * (x - mc);
  vc = nc > 1 ? vc / (nc - 1) : 0.0;

  double shape = 1.0, scale = mc, mu = 0.0, sig = 0.0;   // gamma; lognormal
  double ulo, uhi;
  const double xmin = *std::min_element(xc.begin(), xc.end());
  const double xmax = *std::max_element(xc.begin(), xc.end());
  Prior prior = dist.prior;
  double su = 0.0, su2 = 0.0;
  if (prior == Prior::Lognormal) {
    for (const double x : xc) su += std::log(x);
    mu = su / nc;
    for (const double x : xc) su2 += (std::log(x) - mu) * (std::log(x) - mu);
    sig = nc > 1 ? std::sqrt(su2 / (nc - 1)) : 0.0;
    if (!(sig > 0.0)) prior = Prior::Gamma;   // exponential below, or normal fallback
  }
  if (prior == Prior::Gamma) {
    if (nc > 1 && vc > 0.0) {
      shape = mc * mc / vc;
      scale = vc / mc;
    } else if (n0 == 0) {
      // identical members and no point mass: no spread
      return detail::normalUpdate(yb, yo, r, ya) == Status::Updated ? Status::Fallback :
                                                                      Status::NoSpread;
    }   // else continuous members all equal (or a single one) beside a point mass:
        // exponential with their mean
    // mass below x is about (x / scale)^shape / Gamma(shape + 1): 1e-12 below ulo
    ulo = std::log(scale) + std::log(1.0e-12) / std::max(shape, 0.02);
    uhi = std::log(scale * (shape + 12.0 * std::sqrt(shape) + 40.0));
  } else {
    ulo = mu - 10.0 * sig;
    uhi = mu + 10.0 * sig;
  }
  const double sd = std::sqrt(r);
  const double xo = yo - b;
  ulo = std::max(std::min({ulo, std::log(xmin) - 2.3}), std::log(xmin) - 700.0);
  uhi = std::max({uhi, std::log(xmax) + 0.1, std::log(std::max(xo + 8.0 * sd, 0.0) + xmin)});

  // nodes: uniform in u, plus uniform in x over the likelihood (obs +- 8 sd)
  std::vector<double> u;
  u.reserve(nquad + nquad / 2 + 2);
  for (size_t j = 0; j < nquad; ++j) u.push_back(ulo + (uhi - ulo) * j / (nquad - 1));
  const double xl0 = std::max(xo - 8.0 * sd, std::exp(ulo));
  const double xl1 = std::min(xo + 8.0 * sd, std::exp(uhi));
  if (xl1 > xl0) {
    const size_t nl = nquad / 2;
    for (size_t j = 0; j < nl; ++j) u.push_back(std::log(xl0 + (xl1 - xl0) * j / (nl - 1)));
  }
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());

  // log prior and log posterior densities in u
  const size_t m = u.size();
  std::vector<double> lp(m), lq(m);
  for (size_t j = 0; j < m; ++j) {
    const double x = std::exp(u[j]);
    if (prior == Prior::Gamma) {
      lp[j] = shape * u[j] - x / scale;
    } else {
      lp[j] = -0.5 * (u[j] - mu) * (u[j] - mu) / (sig * sig);   // ln f + ln x
    }
    lq[j] = lp[j] - 0.5 * (b + x - yo) * (b + x - yo) / r;
  }
  const double lpmax = *std::max_element(lp.begin(), lp.end());
  const double lqmax = *std::max_element(lq.begin(), lq.end());
  std::vector<double> wp(m), wq(m), cp, cq;
  for (size_t j = 0; j < m; ++j) {
    wp[j] = std::exp(lp[j] - lpmax);
    wq[j] = std::exp(lq[j] - lqmax);
  }
  detail::cumulative(u, wp, cp);
  detail::cumulative(u, wq, cq);
  if (!(cp.back() > 0.0) || !(cq.back() > 0.0)) {
    return detail::normalUpdate(yb, yo, r, ya) == Status::Updated ? Status::Fallback :
                                                                    Status::NoSpread;
  }

  // posterior point mass: p0 L(b) against (1 - p0) * int f L / int f
  double p0a = 0.0;
  if (n0 > 0) {
    const double logP0 = std::log(p0) - 0.5 * (b - yo) * (b - yo) / r;
    const double logC = std::log1p(-p0) + std::log(cq.back()) + lqmax
                        - std::log(cp.back()) - lpmax;
    p0a = 1.0 / (1.0 + std::exp(logC - logP0));
  }

  // quantile-conserving update of each member
  size_t rank0 = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = yb[i] - b;
    double q;
    if (x <= dist.boundTolerance) {
      q = p0 * (rank0 + 0.5) / n0;
      ++rank0;
    } else {
      q = p0 + (1.0 - p0) * detail::cdfAt(u, cp, std::log(x));
    }
    if (q < p0a) {
      ya[i] = b;
    } else {
      const double pc = p0a < 1.0 ? (q - p0a) / (1.0 - p0a) : 0.0;
      ya[i] = b + std::exp(detail::inverseCdf(u, cq, pc));
    }
  }
  return Status::Updated;
}

}  // namespace qceff
}  // namespace oops

#endif  // OOPS_ASSIMILATION_QUANTILECONSERVINGUPDATE_H_
