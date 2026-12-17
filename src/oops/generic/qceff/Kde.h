/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_GENERIC_QCEFF_KDE_H_
#define OOPS_GENERIC_QCEFF_KDE_H_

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

// Kernel density estimate (KDE): distribution, observation update, probit transform.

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


}  // namespace qceff
}  // namespace oops

#endif  // OOPS_GENERIC_QCEFF_KDE_H_
