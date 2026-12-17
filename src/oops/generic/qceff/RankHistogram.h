/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_GENERIC_QCEFF_RANKHISTOGRAM_H_
#define OOPS_GENERIC_QCEFF_RANKHISTOGRAM_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "oops/generic/qceff/Common.h"

namespace oops {
namespace qceff {

// Bounded normal rank histogram (BNRH): distribution, observation update, probit transform.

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


}  // namespace qceff
}  // namespace oops

#endif  // OOPS_GENERIC_QCEFF_RANKHISTOGRAM_H_
