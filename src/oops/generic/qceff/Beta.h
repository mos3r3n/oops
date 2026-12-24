/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_GENERIC_QCEFF_BETA_H_
#define OOPS_GENERIC_QCEFF_BETA_H_

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "oops/generic/qceff/Common.h"

namespace oops {
namespace qceff {

// Beta and uniform distributions on [lower, upper] for quantities bounded on both sides
// (fractions, concentrations), after DART beta_distribution_mod and probit_transform_mod
// (to_probit_beta, to_probit_uniform). DART supports the standard beta on [0, 1] only; here
// the bounds are any lower < upper (x scaled to t = (x - lower) / (upper - lower)).

namespace detail {

/// ln B(a, b)
inline double logBeta(const double a, const double b) {
  return std::lgamma(a) + std::lgamma(b) - std::lgamma(a + b);
}

/// Regularized incomplete beta I_t(a, b) by the continued fraction (DART incomplete_beta,
/// Numerical Recipes betacf), for the side where it converges fast
inline double incompleteBetaCF(const double a, const double b, const double t) {
  const double tiny = 1.0e-30, stop = 1.0e-14;
  const double front = std::exp(std::log(t) * a + std::log1p(-t) * b - logBeta(a, b)) / a;
  double f = 1.0, c = 1.0, d = 0.0;
  for (int iter = 0; iter <= 300; ++iter) {
    const int m = iter / 2;
    double num;
    if (iter == 0) {
      num = 1.0;
    } else if (iter % 2 == 0) {
      num = (m * (b - m) * t) / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
    } else {
      num = -((a + m) * (a + b + m) * t) / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
    }
    d = 1.0 + num * d;
    if (std::abs(d) < tiny) d = tiny;
    d = 1.0 / d;
    c = 1.0 + num / c;
    if (std::abs(c) < tiny) c = tiny;
    const double cd = c * d;
    f *= cd;
    if (std::abs(1.0 - cd) < stop) return front * (f - 1.0);
  }
  throw std::runtime_error("qceff: incomplete beta did not converge");
}

}  // namespace detail

/// CDF of the standard beta(a, b) at t in [0, 1] (DART beta_cdf)
inline double betaCdf(const double t, const double a, const double b) {
  if (!(a > 0.0) || !(b > 0.0)) throw std::runtime_error("qceff: beta parameters must be > 0");
  if (t <= 0.0) return 0.0;
  if (t >= 1.0) return 1.0;
  if (t > (a + 1.0) / (a + b + 2.0)) return 1.0 - detail::incompleteBetaCF(b, a, 1.0 - t);
  return detail::incompleteBetaCF(a, b, t);
}

/// Complement 1 - CDF, accurate near t = 1
inline double betaSf(const double t, const double a, const double b) {
  return betaCdf(1.0 - t, b, a);
}

/// Inverse CDF of the standard beta(a, b): t with betaCdf(t) = q, by bisection and Newton
/// on [0, 1] (bracketed, so always in [0, 1]; to about machine precision)
inline double betaInvCdf(const double q, const double a, const double b) {
  if (q <= 0.0) return 0.0;
  if (q >= 1.0) return 1.0;
  // work on the side with the smaller probability, for relative accuracy in the tail
  const bool upper = q > 0.5;
  const double qq = upper ? 1.0 - q : q;
  const double aa = upper ? b : a, bb = upper ? a : b;   // t' = 1 - t is beta(b, a)
  double lo = 0.0, hi = 1.0;
  // first guess: the tail approximation I_t(a, b) ~ t^a / (a B(a, b)), or the mean
  double t = std::exp((std::log(qq) + std::log(aa) + detail::logBeta(aa, bb)) / aa);
  if (!(t > 0.0 && t < 1.0)) t = aa / (aa + bb);
  const double lnB = detail::logBeta(aa, bb);
  for (int iter = 0; iter < 200; ++iter) {
    const double f = betaCdf(t, aa, bb) - qq;
    if (f > 0.0) {
      hi = t;
    } else {
      lo = t;
    }
    if (f == 0.0) break;
    // Newton step with the density; bisection if it leaves the bracket
    const double logpdf = (aa - 1.0) * std::log(t) + (bb - 1.0) * std::log1p(-t) - lnB;
    double tn = t - f / std::exp(logpdf);
    if (!(tn > lo && tn < hi)) tn = 0.5 * (lo + hi);
    if (std::abs(tn - t) <= 4.0 * std::numeric_limits<double>::epsilon() * t ||
        hi - lo <= std::numeric_limits<double>::min()) {
      t = tn;
      break;
    }
    t = tn;
  }
  return upper ? 1.0 - t : t;
}

/// Method-of-moments beta(a, b) from members already scaled to [0, 1] (DART beta_alpha_beta);
/// false if the moments admit no beta (no spread, or variance >= mean (1 - mean))
inline bool betaFit(const double * t, const size_t n, double & a, double & b) {
  if (n < 2) return false;
  double mean = 0.0;
  for (size_t i = 0; i < n; ++i) mean += t[i];
  mean /= n;
  double var = 0.0;
  for (size_t i = 0; i < n; ++i) var += (t[i] - mean) * (t[i] - mean);
  var /= (n - 1);
  if (!(var > 0.0) || !(mean > 0.0) || !(mean < 1.0)) return false;
  a = mean * mean * (1.0 - mean) / var - mean;
  b = a * (1.0 / mean - 1.0);
  return a > 0.0 && b > 0.0 && std::isfinite(a) && std::isfinite(b);
}

/// Probit transform with a beta or a uniform distribution on [lower, upper] (DART
/// to_probit_beta / to_probit_uniform and their inverses). The beta parameters are fitted to
/// the prior members by moments; if the moments admit no beta, the transform is the uniform
/// one (fellBack()). Members outside the bounds are taken at the bounds. Quantiles are kept
/// within [1e-16, 1 - 1e-16], so that members at a bound have a finite probit; values map
/// back into [lower, upper].
class BoundedTransform {
 public:
  enum class Kind {Beta, Uniform};

  /// false (inactive) without prior spread
  bool fit(const Kind kind, const double * x, const size_t n, const double lower,
           const double upper) {
    if (!(upper > lower)) throw std::runtime_error("qceff: upper bound must exceed the lower");
    lower_ = lower;
    range_ = upper - lower;
    kind_ = kind;
    fellBack_ = false;
    std::vector<double> t(n);
    for (size_t i = 0; i < n; ++i) t[i] = scaled(x[i]);
    const double tmin = *std::min_element(t.begin(), t.end());
    const double tmax = *std::max_element(t.begin(), t.end());
    if (!(tmax > tmin)) return false;
    if (kind_ == Kind::Beta && !betaFit(t.data(), n, a_, b_)) {
      kind_ = Kind::Uniform;
      fellBack_ = true;
    }
    if (kind_ == Kind::Uniform) {
      a_ = 1.0;
      b_ = 1.0;
    }
    return true;
  }
  bool fellBack() const {return fellBack_;}
  double alpha() const {return a_;}
  double beta() const {return b_;}

  /// Probit of a physical value
  double probit(const double x) const {
    const double t = scaled(x);
    const double qmin = 1.0e-16;
    // the lower tail from the CDF, the upper tail from its complement (accuracy near 1)
    if (t <= 0.5) {
      return detail::normInv(std::max(cdf(t), qmin));
    }
    return -detail::normInv(std::max(sf(t), qmin));
  }
  /// Physical value of a probit
  double value(const double z) const {
    const double t = z <= 0.0 ? invCdf(detail::normCdf(z)) : 1.0 - invSf(detail::normCdf(-z));
    return lower_ + range_ * std::min(std::max(t, 0.0), 1.0);
  }

 private:
  double scaled(const double x) const {
    return std::min(std::max((x - lower_) / range_, 0.0), 1.0);
  }
  double cdf(const double t) const {return kind_ == Kind::Uniform ? t : betaCdf(t, a_, b_);}
  double sf(const double t) const {return kind_ == Kind::Uniform ? 1.0 - t : betaSf(t, a_, b_);}
  double invCdf(const double q) const {
    return kind_ == Kind::Uniform ? q : betaInvCdf(q, a_, b_);
  }
  /// t with sf(t) = q
  double invSf(const double q) const {
    return kind_ == Kind::Uniform ? q : betaInvCdf(q, b_, a_);   // 1 - t is beta(b, a)
  }

  Kind kind_ = Kind::Beta;
  double lower_ = 0.0, range_ = 1.0, a_ = 1.0, b_ = 1.0;
  bool fellBack_ = false;
};

/// Quantile-conserving update of one observed quantity with a beta prior on [lower, upper]
/// (uniform: a = b = 1) and a normal likelihood N(yo, r). Not in DART (which has the beta as
/// a probit transform only): the posterior beta(t) N(yo, r) is integrated by quadrature in the
/// logit u = ln(t / (1 - t)), where the density t^a (1 - t)^b is smooth at both bounds, on
/// nodes uniform in u merged with nodes uniform in t around the observation, as the gamma
/// prior in QuantileConservingUpdate. Members keep their prior quantile, so the posterior
/// members stay within the bounds. Fallback (beta: no beta with the moments): uniform.
inline Status betaUpdate(const std::vector<double> & yb, const double yo, const double r,
                         const bool uniform, const double lower, const double upper,
                         std::vector<double> & ya, const size_t nquad = 2000) {
  const size_t n = yb.size();
  ya = yb;
  if (!(upper > lower)) throw std::runtime_error("qceff: upper bound must exceed the lower");
  const double range = upper - lower;
  std::vector<double> t(n);
  for (size_t i = 0; i < n; ++i) t[i] = std::min(std::max((yb[i] - lower) / range, 0.0), 1.0);
  if (!(*std::max_element(t.begin(), t.end()) > *std::min_element(t.begin(), t.end()))) {
    return Status::NoSpread;
  }
  double a = 1.0, b = 1.0;
  Status st = Status::Updated;
  if (!uniform && !betaFit(t.data(), n, a, b)) {
    a = b = 1.0;
    st = Status::Fallback;
  }
  // quadrature range in u: prior quantiles 1e-12 and 1 - 1e-12, the members and the
  // likelihood (observation +- 8 sd, in t)
  auto logit = [](const double tt) {return std::log(tt) - std::log1p(-tt);};
  const double tmin = 1.0e-300;
  const double tlo = std::max(betaInvCdf(1.0e-12, a, b), tmin);
  const double thi = std::min(1.0 - betaInvCdf(1.0e-12, b, a), 1.0 - 1.0e-16);
  double ulo = logit(tlo), uhi = logit(thi);
  for (const double tt : t) {
    if (tt > 0.0 && tt < 1.0) {
      ulo = std::min(ulo, logit(tt) - 1.0);
      uhi = std::max(uhi, logit(tt) + 1.0);
    }
  }
  const double sd = std::sqrt(r) / range;
  const double to = (yo - lower) / range;
  std::vector<double> u;
  u.reserve(nquad + nquad / 2 + 2);
  for (size_t j = 0; j < nquad; ++j) u.push_back(ulo + (uhi - ulo) * j / (nquad - 1));
  const double tl0 = std::max(to - 8.0 * sd, tlo), tl1 = std::min(to + 8.0 * sd, thi);
  if (tl1 > tl0) {
    const size_t nl = nquad / 2;
    for (size_t j = 0; j < nl; ++j) u.push_back(logit(tl0 + (tl1 - tl0) * j / (nl - 1)));
  }
  std::sort(u.begin(), u.end());
  u.erase(std::unique(u.begin(), u.end()), u.end());
  // log densities in u (prior: a ln t + b ln(1 - t); posterior: times the likelihood)
  const size_t m = u.size();
  std::vector<double> lp(m), lq(m);
  for (size_t j = 0; j < m; ++j) {
    // ln t and ln(1 - t) from u without cancellation
    const double lnt = -std::log1p(std::exp(-u[j]));
    const double ln1t = -std::log1p(std::exp(u[j]));
    const double tt = std::exp(lnt);
    lp[j] = a * lnt + b * ln1t;
    const double dy = lower + range * tt - yo;
    lq[j] = lp[j] - 0.5 * dy * dy / r;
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
  // members: prior quantile, posterior value with that quantile (at a bound: stays there)
  for (size_t i = 0; i < n; ++i) {
    if (t[i] <= 0.0 || t[i] >= 1.0) {
      ya[i] = lower + range * t[i];
      continue;
    }
    const double q = detail::cdfAt(u, cp, logit(t[i]));
    const double ua = detail::inverseCdf(u, cq, q);
    ya[i] = lower + range / (1.0 + std::exp(-ua));
  }
  return st;
}

}  // namespace qceff
}  // namespace oops

#endif  // OOPS_GENERIC_QCEFF_BETA_H_
