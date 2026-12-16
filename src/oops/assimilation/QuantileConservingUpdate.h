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
#include <cstdint>
#include <limits>
#include <memory>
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

enum class Prior {Normal, Gamma, Lognormal, RankHistogram, Kde};

struct Distribution {
  Prior prior = Prior::RankHistogram;
  bool hasBound = false;         ///< lower bound given (always for gamma, lognormal)
  double bound = 0.0;            ///< lower bound
  bool pointMass = false;        ///< point mass at the bound (gamma, lognormal; for the
                                 ///< rank histogram, members at the bound always form one)
  bool exactLikelihood = false;  ///< rank histogram: exact normal likelihood instead of the
                                 ///< DART approximation (likelihood at the members)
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
  if (name == "kde") return Prior::Kde;
  throw std::runtime_error("qceff: unknown prior '" + name +
                           "' (rank histogram, kde, normal, gamma or lognormal)");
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

/// Bounded normal rank histogram (BNRH) distribution of an ensemble, following DART
/// (bnrh_distribution_mod.f90, Anderson 2010, 2022). The n sorted members split the line into
/// n + 1 regions of probability 1/(n + 1): uniform density between members, normal tails with
/// the ensemble standard deviation placed to hold 1/(n + 1). With a lower bound the left tail
/// is that normal truncated at the bound (with an amplitude), or uniform when the bound is
/// within 1% of a region's probability from the smallest member. Members equal to each other
/// share one quantile (the middle of their regions); members at the bound (<= bound +
/// tolerance) form zero-width regions, a point mass of (number at the bound)/(n + 1).
class Bnrh {
 public:
  /// Fits to the n members x; false (inactive) if their standard deviation is 0.
  bool fit(const double * x, const size_t n, const bool hasBound, const double bound,
           const double tol) {
    n_ = n;
    hasBound_ = hasBound;
    bound_ = bound;
    tol_ = tol;
    active_ = false;
    del_ = 1.0 / (n + 1.0);
    xs_.assign(x, x + n);
    for (double & v : xs_) if (atBound(v)) v = bound_;
    double mean = std::accumulate(xs_.begin(), xs_.end(), 0.0) / n;
    sd_ = 0.0;
    for (const double v : xs_) sd_ += (v - mean) * (v - mean);
    sd_ = n > 1 ? std::sqrt(sd_ / (n - 1)) : 0.0;
    if (!(sd_ > 0.0)) return false;

    // quantiles of the sorted members (DART ens_quantiles)
    std::vector<size_t> order(n);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(),
                     [&](size_t i, size_t j) {return xs_[i] < xs_[j];});
    std::vector<double> sorted(n);
    for (size_t i = 0; i < n; ++i) sorted[i] = xs_[order[i]];
    qs_.assign(n, 0.0);
    size_t lowerDups = 0;
    if (hasBound_) {
      while (lowerDups < n && sorted[lowerDups] == bound_) ++lowerDups;
    }
    for (size_t i = 0; i < lowerDups; ++i) qs_[i] = lowerDups * 0.5 * del_;
    size_t i = lowerDups;
    while (i < n) {
      size_t j = i;
      while (j + 1 < n && sorted[j + 1] == sorted[i]) ++j;
      const double q = (i + 1) * del_ + (j - i) * 0.5 * del_;   // start (1-based), length
      for (size_t k = i; k <= j; ++k) qs_[k] = q;
      i = j + 1;
    }
    qm_.assign(n, 0.0);
    for (size_t k = 0; k < n; ++k) qm_[order[k]] = qs_[k];
    xs_ = sorted;

    // tails
    const double d = -detail::normInv(del_);
    meanL_ = xs_.front() + d * sd_;
    meanR_ = xs_.back() - d * sd_;
    ampL_ = 1.0;
    uniformL_ = false;
    if (hasBound_) {
      const double bq = detail::normCdf((bound_ - meanL_) / sd_);
      if ((del_ - bq) / del_ < 0.01) {
        uniformL_ = true;
      } else {
        ampL_ = del_ / (del_ - bq);
      }
    }
    active_ = true;
    return true;
  }

  bool active() const {return active_;}
  bool atBound(const double x) const {return hasBound_ && x <= bound_ + tol_;}
  bool hasBound() const {return hasBound_;}
  double bound() const {return bound_;}
  size_t size() const {return n_;}
  double del() const {return del_;}
  double sd() const {return sd_;}
  const std::vector<double> & sorted() const {return xs_;}
  /// quantile of prior member i (in the input order)
  double memberQuantile(const size_t i) const {return qm_[i];}
  /// quantile of the k-th sorted member
  double sortedQuantile(const size_t k) const {return qs_[k];}
  /// frees the quantiles in member order (memberQuantile unusable afterwards; the CDF and its
  /// inverse need only the sorted members and their quantiles)
  void releaseMemberQuantiles() {std::vector<double>().swap(qm_);}

  /// Lower tail as a normal on [zlo, zhi] in units of (x - meanL) / sd, with its amplitude;
  /// uniform: true when the tail is uniform between the bound and the smallest member
  bool lowerTail(double & mean, double & zlo, double & zhi, double & amp) const {
    mean = meanL_;
    zlo = hasBound_ ? (bound_ - meanL_) / sd_ : -std::numeric_limits<double>::infinity();
    zhi = (xs_.front() - meanL_) / sd_;
    amp = ampL_;
    return uniformL_;
  }
  double upperMean() const {return meanR_;}

  /// CDF at any value: q and its complement qc (DART bnrh_cdf_initialized)
  void cdf(double x, double & q, double & qc) const {
    if (atBound(x)) x = bound_;
    const double x1 = xs_.front(), xn = xs_.back();
    if (x < x1) {
      if (uniformL_) {
        q = std::max(x - bound_, 0.0) / (x1 - bound_) * del_;
      } else {
        const double zx = (x - meanL_) / sd_, z1 = (x1 - meanL_) / sd_;
        if (hasBound_) {
          q = ampL_ * detail::normMass((bound_ - meanL_) / sd_, zx);
        } else {
          q = detail::normCdf(zx) / detail::normCdf(z1) * del_;
        }
        q = std::min(q, qs_.front());
      }
      qc = 1.0 - q;
    } else if (x == x1) {
      q = qs_.front();
      qc = 1.0 - q;
    } else if (x > xn) {
      // fraction of the upper tail beyond x, from complements for accuracy
      const double rest = detail::normCdf(-(x - meanR_) / sd_) /
                          detail::normCdf(-(xn - meanR_) / sd_);
      q = n_ * del_ + (1.0 - rest) * del_;
      qc = rest * del_;
    } else {
      const size_t k = std::upper_bound(xs_.begin(), xs_.end(), x) - xs_.begin();  // xs[k-1]<=x
      if (x == xs_[k - 1]) {
        // equal to a member: its quantile (the first of a series of equal members)
        const size_t kf = std::lower_bound(xs_.begin(), xs_.end(), x) - xs_.begin();
        q = qs_[kf];
      } else {
        q = k * del_ + (x - xs_[k - 1]) / (xs_[k] - xs_[k - 1]) * del_;
      }
      qc = 1.0 - q;
    }
  }

  /// Inverse CDF from a probability given as q and its complement qc (DART inv_bnrh_cdf)
  double inverse(const double q, const double qc) const {
    const double inf = std::numeric_limits<double>::infinity();
    int64_t region = static_cast<int64_t>(std::floor(q * (n_ + 1.0)));
    if (qc < del_) region = n_;
    region = std::min(std::max(region, static_cast<int64_t>(0)), static_cast<int64_t>(n_));
    double x;
    if (region == 0) {
      const double t = std::min(std::max(q / del_, 0.0), 1.0);
      if (uniformL_) {
        x = bound_ + t * (xs_.front() - bound_);
      } else {
        const double zlo = hasBound_ ? (bound_ - meanL_) / sd_ : -inf;
        x = meanL_ + sd_ * detail::normInvWithin(zlo, (xs_.front() - meanL_) / sd_, t);
      }
    } else if (region == static_cast<int64_t>(n_)) {
      const double t = std::min(std::max(1.0 - qc / del_, 0.0), 1.0);
      x = meanR_ + sd_ * detail::normInvWithin((xs_.back() - meanR_) / sd_, inf, t);
    } else {
      const double t = (q - region * del_) / del_;
      x = xs_[region - 1] + t * (xs_[region] - xs_[region - 1]);
    }
    if (hasBound_) x = std::max(x, bound_);
    return x;
  }

 private:
  size_t n_ = 0;
  bool active_ = false, hasBound_ = false, uniformL_ = false;
  double bound_ = 0.0, tol_ = 0.0, del_ = 0.0, sd_ = 0.0;
  double meanL_ = 0.0, meanR_ = 0.0, ampL_ = 1.0;
  std::vector<double> xs_;   ///< sorted members (at the bound: the bound)
  std::vector<double> qs_;   ///< quantiles of the sorted members
  std::vector<double> qm_;   ///< quantiles of the members in input order
};

/// Rank histogram (BNRH) update of one observed quantity's prior ensemble, quantile
/// conserving: each member goes to the posterior quantile equal to its prior quantile.
/// likelihood "ensemble" (default) follows DART obs_increment_bounded_norm_rhf: the likelihood
/// is evaluated at the members only (a truncated normal when the observed quantity has a
/// lower bound), each interior region is weighted by the mean likelihood at its two members and
/// each tail by the likelihood at its outermost member. likelihood "exact": the normal
/// likelihood multiplies the prior density everywhere (analytic, normal and uniform pieces).
inline Status rankHistogramUpdate(const std::vector<double> & yb, const double yo,
                                  const double r, const Distribution & dist,
                                  std::vector<double> & ya) {
  using detail::normCdf; using detail::normPdf; using detail::normMass;
  using detail::normInvWithin;
  const size_t n = yb.size();
  ya = yb;
  Bnrh B;
  if (!B.fit(yb.data(), n, dist.hasBound, dist.bound, dist.boundTolerance)) {
    bool allAtBound = dist.hasBound;
    for (const double v : yb) allAtBound = allAtBound && B.atBound(v);
    return allAtBound ? Status::AllAtBound : Status::NoSpread;
  }
  const double inf = std::numeric_limits<double>::infinity();
  const double so = std::sqrt(r);
  const double del = B.del();
  const double sd = B.sd();
  const std::vector<double> & xs = B.sorted();
  double meanL, zlo, zhi, ampL;
  const bool uniformL = B.lowerTail(meanL, zlo, zhi, ampL);
  const double meanR = B.upperMean();

  if (!dist.exactLikelihood) {
    // likelihood at the sorted members, truncated normal if bounded (DART)
    std::vector<double> like(n);
    double sum = 0.0;
    for (size_t k = 0; k < n; ++k) {
      const double w = dist.hasBound ? 1.0 / (1.0 - normCdf((dist.bound - xs[k]) / so)) : 1.0;
      like[k] = w * std::exp(-0.5 * (xs[k] - yo) * (xs[k] - yo) / r);
      sum += like[k];
    }
    if (!(sum > 0.0) || !std::isfinite(sum)) return Status::NoSpread;   // DART: no change
    for (double & l : like) l /= sum;
    const double norm = 1.0 + 0.5 * like.front() + 0.5 * like.back();
    for (double & l : like) l /= norm;
    std::vector<double> Q(n);
    Q[0] = like[0];
    for (size_t k = 1; k < n; ++k) Q[k] = Q[k - 1] + 0.5 * (like[k - 1] + like[k]);
    for (size_t i = 0; i < n; ++i) {
      const double cq = B.memberQuantile(i);
      size_t region = n;
      for (size_t j = 0; j < n; ++j) {
        if (cq < Q[j]) {region = j; break;}
      }
      double x;
      if (region == 0) {
        const double t = std::min(std::max(cq / Q[0], 0.0), 1.0);
        x = uniformL ? B.bound() + t * (xs.front() - B.bound())
                     : meanL + sd * normInvWithin(zlo, zhi, t);
      } else if (region == n) {
        const double t = std::min(std::max((cq - Q[n - 1]) / (1.0 - Q[n - 1]), 0.0), 1.0);
        x = meanR + sd * normInvWithin((xs.back() - meanR) / sd, inf, t);
      } else {
        const double dq = Q[region] - Q[region - 1];
        const double t = dq > 0.0 ? (cq - Q[region - 1]) / dq : 0.0;
        x = xs[region - 1] + t * (xs[region] - xs[region - 1]);
      }
      if (dist.hasBound) x = std::max(x, dist.bound);
      ya[i] = x;
    }
    return Status::Updated;
  }

  // exact normal likelihood: pieces of prior probability del, kind 0 uniform [lo, hi]
  // (point if zero width), 1 normal (mean, sd) on [lo, hi] with amplitude
  struct Piece {int kind; double lo, hi, mean, amp, mass;};
  std::vector<Piece> pc;
  if (uniformL) {
    pc.push_back({0, B.bound(), xs.front(), 0.0, 0.0, 0.0});
  } else {
    pc.push_back({1, meanL + sd * zlo, xs.front(), meanL, ampL, 0.0});
  }
  for (size_t k = 0; k + 1 < n; ++k) pc.push_back({0, xs[k], xs[k + 1], 0.0, 0.0, 0.0});
  pc.push_back({1, xs.back(), inf, meanR, 1.0, 0.0});
  const double S = std::sqrt(sd * sd + r);
  const double ms = 1.0 / (1.0 / (sd * sd) + 1.0 / r);
  const double sstar = std::sqrt(ms);
  double total = 0.0;
  for (Piece & p : pc) {
    if (p.kind == 0) {
      p.mass = p.hi > p.lo ? del / (p.hi - p.lo) * normMass((p.lo - yo) / so, (p.hi - yo) / so)
                           : del * normPdf((p.lo - yo) / so) / so;
    } else {
      // amp N(x; mean, sd) N(x; yo, so) = amp N(mean - yo; 0, S) N(x; m*, s*)
      const double mstar = ms * (p.mean / (sd * sd) + yo / r);
      p.mass = p.amp * normPdf((p.mean - yo) / S) / S *
               normMass((p.lo - mstar) / sstar, (p.hi - mstar) / sstar);
    }
    total += p.mass;
  }
  if (!(total > 0.0) || !std::isfinite(total)) return Status::NoSpread;
  for (size_t i = 0; i < n; ++i) {
    double target = B.memberQuantile(i) * total;
    size_t k = 0;
    for (; k + 1 < pc.size() && target > pc[k].mass; ++k) target -= pc[k].mass;
    const Piece & p = pc[k];
    const double t = p.mass > 0.0 ? std::min(std::max(target / p.mass, 0.0), 1.0) : 0.0;
    double x;
    if (p.kind == 0) {
      x = p.hi > p.lo ? yo + so * normInvWithin((p.lo - yo) / so, (p.hi - yo) / so, t) : p.lo;
    } else {
      const double mstar = ms * (p.mean / (sd * sd) + yo / r);
      x = mstar + sstar * normInvWithin((p.lo - mstar) / sstar, (p.hi - mstar) / sstar, t);
    }
    if (dist.hasBound) x = std::max(x, dist.bound);
    ya[i] = x;
  }
  return Status::Updated;
}

/// Probit transform z = Phi^-1(F(x)), F the BNRH CDF of a prior ensemble (DART
/// probit_transform_mod, bounded normal rank histogram), fitted to the prior and kept for the
/// posterior (QCEFF Part II, Anderson 2023). Inactive (identity) without prior spread.
class RankHistogramTransform {
 public:
  bool fit(const double * x, const size_t n, const bool hasBound, const double bound,
           const double tol) {
    return B_.fit(x, n, hasBound, bound, tol);
  }
  bool active() const {return B_.active();}
  bool atBound(const double x) const {return B_.atBound(x);}

  /// Probit of the prior members (their BNRH quantiles; equal members share one). Call once,
  /// after fit: the member-order quantiles are then freed.
  void priorProbit(const double * /*x*/, const size_t n, double * z) {
    for (size_t i = 0; i < n; ++i) z[i] = clip(detail::normInv(B_.memberQuantile(i)));
    B_.releaseMemberQuantiles();
  }

  /// Probit of any value, limited to |z| <= 37 (normal tail probabilities underflow beyond)
  double probit(const double x) const {
    double q, qc;
    B_.cdf(x, q, qc);
    return clip(q < 0.5 ? detail::normInv(q) : -detail::normInv(qc));
  }

  /// Inverse transform
  double value(const double z) const {
    const double zc = clip(z);
    return B_.inverse(detail::normCdf(zc), detail::normCdf(-zc));
  }

 private:
  static double clip(const double z) {return std::min(std::max(z, -37.0), 37.0);}
  Bnrh B_;
};

/// Kernel density estimate (KDE) of an ensemble, following DART kde_distribution_mod.f90
/// (Grooms and Riedel 2024): Epanechnikov kernels with adaptive bandwidths (pilot density from
/// the distance to the floor(sqrt(n))-th nearest neighbour, h0 = 2 sd / n^(1/5)), boundary
/// correction near a lower bound, and the density times a likelihood integrated by 5-point
/// Gauss-Legendre quadrature between the kernel edges. Members at the bound are separated
/// out by the callers (point mass).
class KdeDensity {
 public:
  enum class Likelihood {Uninformative, Normal, TruncatedNormal};

  /// DART pack_kde_params with a lower bound only (bounded above: not supported)
  void pack(const std::vector<double> & ens, const bool boundedBelow, const double lowerBound,
            const double y, const double r, const Likelihood like) {
    const size_t n = ens.size();
    ens_ = ens;
    std::sort(ens_.begin(), ens_.end());
    y_ = y;
    r_ = r;
    like_ = like;
    bandwidths();
    // kernel edges and the support
    edges_.resize(2 * n + 2);
    for (size_t i = 0; i < n; ++i) {
      edges_[i] = ens_[i] - h_[i];
      edges_[n + i] = ens_[i] + h_[i];
    }
    edges_[2 * n] = boundedBelow ? lowerBound :
                    *std::min_element(edges_.begin(), edges_.begin() + n);
    edges_[2 * n + 1] = *std::max_element(edges_.begin() + n, edges_.begin() + 2 * n);
    std::sort(edges_.begin(), edges_.end());
    double edge = ens_[0] - 2.0 * h_[0];
    for (size_t i = 1; i < n; ++i) edge = std::min(edge, ens_[i] - 2.0 * h_[i]);
    if (boundedBelow && edge > lowerBound) {   // bound out of reach of the kernels
      bb_ = false;
      lb_ = ens_[0] - h_[0];
      for (size_t i = 1; i < n; ++i) lb_ = std::min(lb_, ens_[i] - h_[i]);
    } else {
      bb_ = boundedBelow;
      lb_ = lowerBound;
    }
    // cumulative integrals between the edges, normalized
    norm_ = 1.0;
    cdfs_.assign(2 * n + 2, 0.0);
    for (size_t i = 1; i < 2 * n + 2; ++i) {
      const bool skip = (bb_ && edges_[i] <= lb_) || edges_[i] <= edges_[i - 1];
      cdfs_[i] = cdfs_[i - 1] + (skip ? 0.0 : gq(edges_[i - 1], edges_[i]));
    }
    norm_ = *std::max_element(cdfs_.begin(), cdfs_.end());
    for (double & c : cdfs_) c /= norm_;
  }

  /// Likelihood (unnormalized, as DART likelihood_function); truncation uses this
  /// density's (possibly adjusted) lower bound
  double likelihood(const double x) const {
    switch (like_) {
      case Likelihood::Uninformative: return 1.0;
      case Likelihood::Normal: return std::exp(-0.5 * (x - y_) * (x - y_) / r_);
      default: {
        double c0 = 0.0;
        if (bb_) c0 = detail::normCdf((lb_ - x) / std::sqrt(r_));
        return std::exp(-0.5 * (x - y_) * (x - y_) / r_) / (1.0 - c0);
      }
    }
  }

  /// Density (DART kde_pdf), normalized by the integral of density times likelihood
  double pdf(const double x) const {
    if (bb_ && x <= lb_) return 0.0;
    double sum = 0.0;
    for (size_t i = 0; i < ens_.size(); ++i) {
      double lx = 1.0, mx = 0.0;
      if (bb_) {
        const double ul = (x - lb_) / h_[i];
        if (ul >= 0.0 && ul <= 1.0) boundaryCorrection(ul, lx, mx);
      }
      const double u = (x - ens_[i]) / h_[i];
      sum += (1.0 / h_[i]) * (lx + mx * u) * kernel(u);
    }
    return std::max(0.0, sum) / (ens_.size() * norm_);
  }

  /// Integral of density times likelihood on [left, right] (DART gq, 5 points)
  double gq(const double left, const double right) const {
    static const double chi[5] = {-std::sqrt(5.0 + 2.0 * std::sqrt(10.0 / 7.0)) / 3.0,
                                  -std::sqrt(5.0 - 2.0 * std::sqrt(10.0 / 7.0)) / 3.0, 0.0,
                                  std::sqrt(5.0 - 2.0 * std::sqrt(10.0 / 7.0)) / 3.0,
                                  std::sqrt(5.0 + 2.0 * std::sqrt(10.0 / 7.0)) / 3.0};
    static const double w[5] = {(322.0 - 13.0 * std::sqrt(70.0)) / 900.0,
                                (322.0 + 13.0 * std::sqrt(70.0)) / 900.0, 128.0 / 225.0,
                                (322.0 + 13.0 * std::sqrt(70.0)) / 900.0,
                                (322.0 - 13.0 * std::sqrt(70.0)) / 900.0};
    double q = 0.0;
    for (size_t k = 0; k < 5; ++k) {
      const double xi = 0.5 * ((right - left) * chi[k] + left + right);
      q += 0.5 * (right - left) * w[k] * pdf(xi) * likelihood(xi);
    }
    return q;
  }

  /// CDF (DART kde_cdf_params)
  double cdf(const double x) const {
    if (!bb_ && like_ == Likelihood::Uninformative) {
      double q = 0.0;
      for (size_t i = 0; i < ens_.size(); ++i) q += kernelCdf((x - ens_[i]) / h_[i]);
      return q / ens_.size();
    }
    if (x < edges_.front()) return 0.0;
    for (size_t i = 1; i < edges_.size(); ++i) {
      if (edges_[i - 1] <= x && x <= edges_[i]) {
        return std::min(1.0, std::max(0.0, cdfs_[i - 1] + gq(edges_[i - 1], x)));
      }
    }
    return 1.0;
  }

  /// Inverse CDF: bracketed from the edges' CDFs, then bisection with secant steps
  /// (Illinois) to machine precision (DART: Newton-type to 1e-8)
  double inverse(const double q) const {
    if (q <= 0.0) return bb_ ? std::max(edges_.front(), lb_) : edges_.front();
    if (q >= 1.0) return edges_.back();
    double a = edges_.front(), b = edges_.back();
    if (bb_) a = std::max(a, lb_);
    double fa = cdf(a) - q, fb = cdf(b) - q;
    if (fa >= 0.0) return a;
    if (fb <= 0.0) return b;
    int side = 0;
    for (int it = 0; it < 200; ++it) {
      double x = (a * fb - b * fa) / (fb - fa);
      if (!(x > a && x < b)) x = 0.5 * (a + b);
      const double fx = cdf(x) - q;
      if (fx == 0.0 || (b - a) <= 1.0e-15 * std::max(1.0, std::abs(x))) return x;
      if (fx > 0.0) {
        b = x;
        fb = fx;
        if (side == -1) fa *= 0.5;
        side = -1;
      } else {
        a = x;
        fa = fx;
        if (side == 1) fb *= 0.5;
        side = 1;
      }
    }
    return 0.5 * (a + b);
  }

  /// DART get_kde_bandwidths
  void bandwidths() {
    const size_t n = ens_.size();
    h_.assign(n, 0.0);
    const double mean = std::accumulate(ens_.begin(), ens_.end(), 0.0) / n;
    double sd = 0.0;
    for (const double v : ens_) sd += (v - mean) * (v - mean);
    sd = std::sqrt(sd / (n - 1.0));
    const double h0 = 2.0 * sd / std::pow(static_cast<double>(n), 0.2);
    const size_t k = static_cast<size_t>(std::floor(std::sqrt(static_cast<double>(n))));
    std::vector<double> f(n), d(n);
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = 0; j < n; ++j) d[j] = std::abs(ens_[j] - ens_[i]);
      std::sort(d.begin(), d.end());
      const double dmax = d.back();
      for (double & v : d) if (v < 1.0e-3 * dmax) v = 0.0;
      size_t j = 1;   // DART: d(k + j), 1-based
      while (d[k + j - 1] <= 0.0 && k + j < n) ++j;
      double dk = d[k + j - 1];
      if (!(dk > 0.0)) dk = 1.0e-3 * dmax;   // guard (DART divides by zero here)
      f[i] = 0.5 * (k + j - 1.0) / (n * dk);
    }
    const double fmax = *std::max_element(f.begin(), f.end());
    double logg = 0.0;
    for (double & v : f) {
      v /= fmax;
      logg += std::log(v);
    }
    const double g = std::exp(logg / n);
    for (size_t i = 0; i < n; ++i) h_[i] = h0 * std::sqrt(g / f[i]);
  }

  static double kernel(const double x) {return 0.75 * std::max(0.0, 1.0 - x * x);}
  static double kernelCdf(const double x) {
    if (x <= -1.0) return 0.0;
    if (x <= 1.0) return std::min(1.0, std::max(0.0, 0.25 * (2.0 + 3.0 * x - x * x * x)));
    return 1.0;
  }
  static void boundaryCorrection(const double x, double & lx, double & mx) {
    const double denom = std::pow(1.0 + x, 4) * (19.0 + 3.0 * x * (x - 6.0));
    lx = -64.0 * (-2.0 + x * (4.0 + 3.0 * x * (x - 2.0))) / denom;
    mx = 240.0 * (x - 1.0) * (x - 1.0) / denom;
  }

 private:
  std::vector<double> ens_, h_, edges_, cdfs_;
  bool bb_ = false;
  double lb_ = 0.0, y_ = 0.0, r_ = 1.0, norm_ = 1.0;
  Likelihood like_ = Likelihood::Uninformative;
};

/// KDE update of one observed quantity's prior ensemble (DART obs_increment_kde), quantile
/// conserving. Members at the lower bound form a point mass (their share of the members); its
/// posterior weight uses the normal likelihood at the bound, the interior's the mean likelihood
/// over the interior members; the interior posterior density is the KDE times the likelihood
/// (truncated normal if bounded). DART spreads the quantiles of the members at the bound with a
/// random offset in [0, 1/n); here it is fixed at \p offset / n (default 0.5).
inline Status kdeUpdate(const std::vector<double> & yb, const double yo, const double r,
                        const Distribution & dist, std::vector<double> & ya,
                        const double offset = 0.5) {
  const size_t n = yb.size();
  ya = yb;
  const double dmax0 = std::abs(*std::max_element(yb.begin(), yb.end()) -
                                *std::min_element(yb.begin(), yb.end()));
  if (!(dmax0 > 0.0)) return Status::NoSpread;
  const bool bb = dist.hasBound;
  const double lb = dist.bound;
  std::vector<double> interior;
  for (const double v : yb) if (!(bb && v <= lb + dist.boundTolerance)) interior.push_back(v);
  const size_t nint = interior.size();
  const double qLower = static_cast<double>(n - nint) / n, qInt = 1.0 - qLower;
  bool useKde = false;
  KdeDensity prior, post;
  if (nint > 1) {
    const double dmax = *std::max_element(interior.begin(), interior.end()) -
                        *std::min_element(interior.begin(), interior.end());
    if (dmax > 0.0) {
      useKde = true;
      prior.pack(interior, bb, lb, yo, r, KdeDensity::Likelihood::Uninformative);
      post.pack(interior, bb, lb, yo, r, bb ? KdeDensity::Likelihood::TruncatedNormal
                                            : KdeDensity::Likelihood::Normal);
    }
  }
  auto likeNormal = [&](const double x) {return std::exp(-0.5 * (x - yo) * (x - yo) / r);};
  double pLowerPost = bb ? qLower * likeNormal(lb) : 0.0;
  double pIntPost = 0.0;
  for (const double v : interior) pIntPost += likeNormal(v);
  pIntPost = nint > 0 ? qInt * pIntPost / nint : 0.0;
  const double total = pLowerPost + pIntPost;
  if (!(total > 0.0)) return Status::NoSpread;
  pLowerPost /= total;
  pIntPost = 1.0 - pLowerPost;
  if (nint == 0) return Status::AllAtBound;
  const double unif = offset / n;
  size_t countLower = 0, countInt = 0;
  for (size_t i = 0; i < n; ++i) {
    double u;
    const bool atBound = bb && yb[i] <= lb + dist.boundTolerance;
    if (atBound) {
      u = unif + static_cast<double>(countLower++) / n;
    } else if (!useKde) {
      u = unif + qLower + static_cast<double>(countInt++) / n;
    } else {
      u = qInt * prior.cdf(yb[i]) + qLower;
    }
    if (u <= pLowerPost) {
      ya[i] = lb;
    } else if (!useKde) {
      ya[i] = interior.front();
    } else {
      ya[i] = post.inverse((u - pLowerPost) / pIntPost);
    }
  }
  return Status::Updated;
}

/// Probit transform with the KDE CDF of a prior ensemble (DART to_probit_kde /
/// from_probit_kde): members at the bound map to the probit of their share p0, values at
/// or below it to the bound. Inactive (identity) without prior spread.
class KdeTransform {
 public:
  bool fit(const double * x, const size_t n, const bool hasBound, const double bound,
           const double tol) {
    hb_ = hasBound;
    lb_ = bound;
    tol_ = tol;
    active_ = false;
    single_ = false;
    std::vector<double> interior;
    double xmin = x[0], xmax = x[0];
    for (size_t i = 0; i < n; ++i) {
      xmin = std::min(xmin, x[i]);
      xmax = std::max(xmax, x[i]);
      if (!atBound(x[i])) interior.push_back(x[i]);
    }
    if (!(xmax > xmin)) return false;
    pLower_ = static_cast<double>(n - interior.size()) / n;
    pInt_ = 1.0 - pLower_;
    if (interior.size() > 1 && *std::max_element(interior.begin(), interior.end()) >
                               *std::min_element(interior.begin(), interior.end())) {
      kde_.pack(interior, hb_, lb_, 0.0, 1.0, KdeDensity::Likelihood::Uninformative);
    } else {
      single_ = true;
      first_ = interior.empty() ? lb_ : interior.front();
    }
    active_ = true;
    return true;
  }
  bool active() const {return active_;}
  bool atBound(const double x) const {return hb_ && x <= lb_ + tol_;}
  void priorProbit(const double * x, const size_t n, double * z) const {
    for (size_t i = 0; i < n; ++i) z[i] = probit(x[i]);
  }
  double probit(const double x) const {
    double u;
    if (atBound(x)) {
      u = pLower_;
    } else if (single_) {
      u = 0.5 * pInt_ + pLower_;
    } else {
      u = pInt_ * kde_.cdf(x) + pLower_;
    }
    return clip(detail::normInv(std::min(std::max(u, 1.0e-300), 1.0 - 1.0e-16)));
  }
  double value(const double z) const {
    const double u = detail::normCdf(clip(z));
    if (hb_ && u <= pLower_) return lb_;
    if (single_) return first_;
    return kde_.inverse((u - pLower_) / pInt_);
  }

 private:
  static double clip(const double z) {return std::min(std::max(z, -37.0), 37.0);}
  KdeDensity kde_;
  bool active_ = false, hb_ = false, single_ = false;
  double lb_ = 0.0, tol_ = 0.0, pLower_ = 0.0, pInt_ = 1.0, first_ = 0.0;
};

/// Probit transform of either kind (rank histogram or KDE)
class ProbitTransform {
 public:
  /// Fits; inactive (identity, and nothing kept) without prior spread
  bool fit(const bool kde, const double * x, const size_t n, const bool hasBound,
           const double bound, const double tol) {
    R_.reset();
    K_.reset();
    if (kde) {
      K_ = std::make_unique<KdeTransform>();
      if (!K_->fit(x, n, hasBound, bound, tol)) K_.reset();
    } else {
      R_ = std::make_unique<RankHistogramTransform>();
      if (!R_->fit(x, n, hasBound, bound, tol)) R_.reset();
    }
    return active();
  }
  bool active() const {return static_cast<bool>(R_) || static_cast<bool>(K_);}
  bool atBound(const double x) const {
    return R_ ? R_->atBound(x) : (K_ ? K_->atBound(x) : false);
  }
  /// Call once, after fit
  void priorProbit(const double * x, const size_t n, double * z) {
    if (K_) {
      K_->priorProbit(x, n, z);
    } else if (R_) {
      R_->priorProbit(x, n, z);
    }
  }
  double probit(const double x) const {return R_ ? R_->probit(x) : (K_ ? K_->probit(x) : x);}
  double value(const double z) const {return R_ ? R_->value(z) : (K_ ? K_->value(z) : z);}

 private:
  std::unique_ptr<RankHistogramTransform> R_;
  std::unique_ptr<KdeTransform> K_;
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
  if (dist.prior == Prior::Kde) return kdeUpdate(yb, yo, r, dist, ya);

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
