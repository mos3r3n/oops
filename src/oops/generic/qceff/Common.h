/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_GENERIC_QCEFF_COMMON_H_
#define OOPS_GENERIC_QCEFF_COMMON_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace oops {
namespace qceff {

// Priors, settings and the normal-distribution helpers of the quantile-conserving filters.


enum class Prior {Normal, Gamma, Lognormal, RankHistogram, Kde, Beta, Uniform};

struct Distribution {
  Prior prior = Prior::RankHistogram;
  bool hasBound = false;         ///< lower bound given (always for gamma, lognormal)
  double bound = 0.0;            ///< lower bound
  bool pointMass = false;        ///< point mass at the bound (gamma, lognormal; for the
                                 ///< rank histogram, members at the bound always form one)
  bool exactLikelihood = false;  ///< rank histogram: exact normal likelihood instead of the
                                 ///< DART approximation (likelihood at the members)
  double boundTolerance = 0.0;   ///< members <= bound + tolerance are at the bound
  double upperBound = 1.0;       ///< upper bound (beta, uniform: on [bound, upperBound])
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
  if (name == "rank histogram" || name == "rhf") return Prior::RankHistogram;
  if (name == "kde") return Prior::Kde;
  if (name == "beta") return Prior::Beta;
  if (name == "uniform") return Prior::Uniform;
  throw std::runtime_error("qceff: unknown prior '" + name +
                           "' (rank histogram, kde, normal, gamma, lognormal, beta or uniform)");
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

/// Standard normal CDF and its complement, accurate in the tails
inline double normCdf(const double z) {return 0.5 * std::erfc(-z / std::sqrt(2.0));}
inline double normPdf(const double z) {
  return std::exp(-0.5 * z * z) / std::sqrt(2.0 * 3.14159265358979323846);
}

/// Inverse standard normal CDF (Acklam's rational approximation and one Halley step)
inline double normInv(const double p) {
  if (p <= 0.0) return -std::numeric_limits<double>::infinity();
  if (p >= 1.0) return std::numeric_limits<double>::infinity();
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
    -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
    -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
    -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
    2.445134137142996e+00, 3.754408661907416e+00};
  double x;
  if (p < 0.02425) {
    const double q = std::sqrt(-2.0 * std::log(p));
    x = (((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
        ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
  } else if (p > 1.0 - 0.02425) {
    const double q = std::sqrt(-2.0 * std::log1p(-p));
    x = -(((((c[0]*q+c[1])*q+c[2])*q+c[3])*q+c[4])*q+c[5]) /
        ((((d[0]*q+d[1])*q+d[2])*q+d[3])*q+1.0);
  } else {
    const double q = p - 0.5, r = q * q;
    x = (((((a[0]*r+a[1])*r+a[2])*r+a[3])*r+a[4])*r+a[5])*q /
        (((((b[0]*r+b[1])*r+b[2])*r+b[3])*r+b[4])*r+1.0);
  }
  const double e = normCdf(x) - p;   // Halley refinement
  const double u = e * std::sqrt(2.0 * 3.14159265358979323846) * std::exp(0.5 * x * x);
  return x - u / (1.0 + 0.5 * x * u);
}

/// Probability of N(0,1) in [za, zb], computed on the side that keeps relative accuracy
inline double normMass(const double za, const double zb) {
  if (zb <= za) return 0.0;
  if (za >= 0.0) return normCdf(-za) - normCdf(-zb);
  return normCdf(zb) - normCdf(za);
}

/// z in [za, zb] where the mass of N(0,1) in [za, z] is the fraction t of that in [za, zb]
inline double normInvWithin(const double za, const double zb, const double t) {
  if (za >= 0.0) {   // upper side: work with the complement
    const double qa = normCdf(-za), qb = normCdf(-zb);
    return -normInv(qa - t * (qa - qb));
  }
  const double pa = normCdf(za), pb = normCdf(zb);
  return normInv(pa + t * (pb - pa));
}

}  // namespace detail


}  // namespace qceff
}  // namespace oops

#endif  // OOPS_GENERIC_QCEFF_COMMON_H_
