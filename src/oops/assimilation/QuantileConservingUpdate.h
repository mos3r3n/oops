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

enum class Prior {Normal, Gamma, Lognormal, RankHistogram};

struct Distribution {
  Prior prior = Prior::RankHistogram;
  bool hasBound = false;         ///< lower bound given (always for gamma, lognormal)
  double bound = 0.0;            ///< lower bound
  bool pointMass = false;        ///< point mass at the bound (gamma, lognormal; always for
                                 ///< the rank histogram when members are at the bound)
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
  if (name == "rank histogram" || name == "rhf") return Prior::RankHistogram;
  throw std::runtime_error("qceff: unknown prior '" + name +
                           "' (rank histogram, normal, gamma or lognormal)");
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

/// Rank histogram prior (Anderson 2010, MWR 138, 4186-4198) with a normal likelihood:
/// the sorted continuous members split the line into nc + 1 intervals of equal prior mass;
/// interior intervals (and the lower tail down to the bound, if any) have uniform density,
/// unbounded tails are normal with the ensemble standard deviation, placed to hold their
/// share. Posterior masses and the inverse posterior CDF are analytic (products of the
/// likelihood with uniform or normal pieces). Members at the bound form a point mass.
inline Status rankHistogramUpdate(const std::vector<double> & yb, const double yo,
                                  const double r, const Distribution & dist,
                                  std::vector<double> & ya) {
  using detail::normCdf; using detail::normPdf; using detail::normInv;
  using detail::normMass; using detail::normInvWithin;
  const size_t n = yb.size();
  ya = yb;
  const double so = std::sqrt(r);

  // members at the bound (point mass) and sorted continuous members
  std::vector<size_t> order(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {return yb[i] < yb[j];});
  std::vector<size_t> atBound, cont;
  for (const size_t i : order) {
    if (dist.hasBound && yb[i] <= dist.bound + dist.boundTolerance) {
      atBound.push_back(i);
    } else {
      cont.push_back(i);
    }
  }
  const size_t n0 = atBound.size(), nc = cont.size();
  if (nc == 0) return Status::AllAtBound;
  const double p0 = static_cast<double>(n0) / n;
  const double b = dist.bound;
  const double x1 = yb[cont.front()], xn = yb[cont.back()];

  // tail standard deviation: of the continuous members, else their distance to the bound
  double sd = 0.0;
  if (nc > 1) {
    double mean = 0.0;
    for (const size_t i : cont) mean += yb[i];
    mean /= nc;
    for (const size_t i : cont) sd += (yb[i] - mean) * (yb[i] - mean);
    sd = std::sqrt(sd / (nc - 1));
  }
  if (!(sd > 0.0)) {
    if (dist.hasBound && x1 > b) {
      sd = x1 - b;
    } else {
      return Status::NoSpread;
    }
  }

  // pieces: [lo, hi], kind 0 = uniform (density per unit length dens), 1 = point (at lo),
  // 2 = lower normal tail N(mu, sd) on (-inf, hi], 3 = upper normal tail on [lo, inf)
  struct Piece {int kind; double lo, hi, prior, mu, mass;};
  std::vector<Piece> pc;
  const double share = (1.0 - p0) / (nc + 1);
  const double zt = normInv(1.0 / (nc + 1));   // < 0
  const double S2 = sd * sd + r;
  const double ms = 1.0 / (1.0 / (sd * sd) + 1.0 / r);   // product variance
  if (n0 > 0) pc.push_back({1, b, b, p0, 0.0, 0.0});
  if (dist.hasBound) {
    pc.push_back({0, b, x1, share, 0.0, 0.0});
  } else {
    pc.push_back({2, -std::numeric_limits<double>::infinity(), x1, share, x1 - zt * sd, 0.0});
  }
  for (size_t k = 0; k + 1 < nc; ++k) {
    pc.push_back({0, yb[cont[k]], yb[cont[k + 1]], share, 0.0, 0.0});
  }
  pc.push_back({3, xn, std::numeric_limits<double>::infinity(), share, xn + zt * sd, 0.0});

  // posterior masses (normal likelihood density at the points, integrated over intervals)
  double total = 0.0;
  for (Piece & p : pc) {
    if (p.kind == 1 || (p.kind == 0 && !(p.hi > p.lo))) {           // point (or tie)
      p.mass = p.prior * normPdf((p.lo - yo) / so) / so;
    } else if (p.kind == 0) {
      p.mass = p.prior / (p.hi - p.lo) * normMass((p.lo - yo) / so, (p.hi - yo) / so);
    } else {
      // tail density (prior share is that of N(mu, sd) beyond the edge) times likelihood:
      // N(mu, sd) N(yo, so) = N(mu - yo; 0, S) N(m*, s*)
      const double mstar = ms * (p.mu / (sd * sd) + yo / r);
      const double sstar = std::sqrt(ms);
      // N(mu, sd) holds 1 / (nc + 1) beyond the edge: scale to the piece's share
      const double cst = p.prior * (nc + 1) * normPdf((p.mu - yo) / std::sqrt(S2)) /
                         std::sqrt(S2);
      p.mass = p.kind == 2 ? cst * normCdf((p.hi - mstar) / sstar)
                           : cst * normCdf(-(p.lo - mstar) / sstar);
    }
    total += p.mass;
  }
  if (!(total > 0.0) || !std::isfinite(total)) {
    return detail::normalUpdate(yb, yo, r, ya) == Status::Updated ? Status::Fallback :
                                                                    Status::NoSpread;
  }

  // inverse posterior CDF at probability q
  auto inverse = [&](const double q) {
    double target = std::min(std::max(q, 0.0), 1.0) * total;
    size_t k = 0;
    for (; k + 1 < pc.size() && target > pc[k].mass; ++k) target -= pc[k].mass;
    const Piece & p = pc[k];
    const double t = p.mass > 0.0 ? std::min(std::max(target / p.mass, 0.0), 1.0) : 0.0;
    if (p.kind == 1 || (p.kind == 0 && !(p.hi > p.lo))) return p.lo;
    if (p.kind == 0) {
      return yo + so * normInvWithin((p.lo - yo) / so, (p.hi - yo) / so, t);
    }
    const double mstar = ms * (p.mu / (sd * sd) + yo / r);
    const double sstar = std::sqrt(ms);
    if (p.kind == 2) {
      return mstar + sstar * normInvWithin(-std::numeric_limits<double>::infinity(),
                                           (p.hi - mstar) / sstar, t);
    }
    return mstar + sstar * normInvWithin((p.lo - mstar) / sstar,
                                         std::numeric_limits<double>::infinity(), t);
  };

  // prior quantiles: point-mass members p0 (rank + 0.5) / n0, continuous member of rank k
  // (1-based) p0 + (1 - p0) k / (nc + 1)
  for (size_t k = 0; k < n0; ++k) ya[atBound[k]] = inverse(p0 * (k + 0.5) / n0);
  for (size_t k = 0; k < nc; ++k) ya[cont[k]] = inverse(p0 + share * (k + 1));
  return Status::Updated;
}

/// Probit transform z = Phi^-1(F(x)) with F the rank-histogram CDF of a prior ensemble, the
/// same pieces as rankHistogramUpdate (QCEFF Part II, Anderson 2023). The transform is fitted
/// to the prior and kept for the posterior. Members at the lower bound (if any) form a point
/// mass; values at the bound map to the top of its quantile range.
class RankHistogramTransform {
 public:
  /// Fits to the n members x; false (identity, inactive) if there is no continuous spread.
  bool fit(const double * x, const size_t n, const bool hasBound, const double bound,
           const double tol) {
    active_ = false;
    hasBound_ = hasBound;
    bound_ = bound;
    tol_ = tol;
    xs_.clear();
    n0_ = 0;
    for (size_t i = 0; i < n; ++i) {
      if (atBound(x[i])) {
        ++n0_;
      } else {
        xs_.push_back(x[i]);
      }
    }
    const size_t nc = xs_.size();
    if (nc == 0) return false;
    std::sort(xs_.begin(), xs_.end());
    p0_ = static_cast<double>(n0_) / n;
    share_ = (1.0 - p0_) / (nc + 1);
    sd_ = 0.0;
    if (nc > 1) {
      const double mean = std::accumulate(xs_.begin(), xs_.end(), 0.0) / nc;
      for (const double v : xs_) sd_ += (v - mean) * (v - mean);
      sd_ = std::sqrt(sd_ / (nc - 1));
    }
    if (!(sd_ > 0.0)) {
      if (hasBound_ && xs_.front() > bound_) {
        sd_ = xs_.front() - bound_;
      } else {
        return false;
      }
    }
    const double zt = detail::normInv(1.0 / (nc + 1));
    mul_ = xs_.front() - zt * sd_;
    muu_ = xs_.back() + zt * sd_;
    active_ = true;
    return true;
  }

  bool active() const {return active_;}
  bool atBound(const double x) const {return hasBound_ && x <= bound_ + tol_;}

  /// Probit of the prior members by rank: point-mass members p0 (r + 0.5) / n0, continuous
  /// member of rank k (1-based) p0 + (1 - p0) k / (nc + 1); ties get distinct values.
  void priorProbit(const double * x, const size_t n, double * z) const {
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](size_t i, size_t j) {return x[i] < x[j];});
    size_t r0 = 0, rc = 0;
    for (const size_t i : order) {
      if (atBound(x[i])) {
        z[i] = detail::normInv(p0_ * (r0 + 0.5) / n0_);
        ++r0;
      } else {
        ++rc;
        z[i] = probitOfQuantile(p0_ + share_ * rc, share_ * (xs_.size() + 1 - rc));
      }
    }
  }

  /// Probit of any value (posterior members), limited to |z| <= zmax_ (37: beyond, the normal
  /// tail probabilities underflow)
  double probit(const double x) const {
    return std::min(std::max(probitRaw(x), -zmax_), zmax_);
  }

  /// Inverse transform
  double value(const double z) const {
    return valueRaw(std::min(std::max(z, -zmax_), zmax_));
  }

 private:
  double probitRaw(const double x) const {
    const size_t nc = xs_.size();
    if (atBound(x)) return detail::normInv(p0_ * (n0_ + 0.5) / (n0_ + 1));
    if (x < xs_.front()) {
      if (hasBound_) {
        const double w = xs_.front() - bound_;
        return detail::normInv(p0_ + share_ * std::max(x - bound_, 0.0) / w);
      }
      return detail::normInv((1.0 - p0_) * detail::normCdf((x - mul_) / sd_));
    }
    if (x >= xs_.back()) {   // upper tail, from the complement
      return -detail::normInv((1.0 - p0_) * detail::normCdf(-(x - muu_) / sd_));
    }
    const size_t k = std::upper_bound(xs_.begin(), xs_.end(), x) - xs_.begin() - 1;
    const double w = xs_[k + 1] - xs_[k];
    const double t = w > 0.0 ? (x - xs_[k]) / w : 0.0;
    return probitOfQuantile(p0_ + share_ * (k + 1 + t), share_ * (nc - k - t));
  }

  double valueRaw(const double z) const {
    const size_t nc = xs_.size();
    const double q = detail::normCdf(z);
    const double qc = detail::normCdf(-z);   // 1 - q, accurate in the upper tail
    if (hasBound_ && q < p0_) return bound_;
    if (q < p0_ + share_) {
      if (hasBound_) return bound_ + (q - p0_) / share_ * (xs_.front() - bound_);
      return mul_ + sd_ * detail::normInv(q / (1.0 - p0_));
    }
    if (qc < share_) return muu_ - sd_ * detail::normInv(qc / (1.0 - p0_));
    double pos = (q - p0_) / share_ - 1.0;   // in [0, nc - 1]
    pos = std::min(std::max(pos, 0.0), static_cast<double>(nc - 1));
    const size_t k = std::min(static_cast<size_t>(pos), nc - 2);
    return xs_[k] + (pos - k) * (xs_[k + 1] - xs_[k]);
  }

  /// Phi^-1 of a quantile q given also its complement qc = 1 - q (accurate near 1)
  static double probitOfQuantile(const double q, const double qc) {
    return q < 0.5 ? detail::normInv(q) : -detail::normInv(qc);
  }

  static constexpr double zmax_ = 37.0;
  bool active_ = false;
  bool hasBound_ = false;
  double bound_ = 0.0, tol_ = 0.0, p0_ = 0.0, share_ = 0.0, sd_ = 0.0, mul_ = 0.0, muu_ = 0.0;
  size_t n0_ = 0;
  std::vector<double> xs_;   ///< sorted continuous members
};

/// Updates the full prior members \p yb (one observed quantity) to \p ya.
/// \p r is the observation error variance; \p nquad the number of quadrature nodes.
inline Status update(const std::vector<double> & yb, const double yo, const double r,
                     const Distribution & dist, std::vector<double> & ya,
                     const size_t nquad = 2000) {
  const size_t n = yb.size();
  ya = yb;
  if (n < 2) return Status::NoSpread;
  if (dist.prior == Prior::Normal) return detail::normalUpdate(yb, yo, r, ya);
  if (dist.prior == Prior::RankHistogram) return rankHistogramUpdate(yb, yo, r, dist, ya);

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
