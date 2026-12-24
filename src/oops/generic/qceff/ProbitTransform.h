/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_GENERIC_QCEFF_PROBITTRANSFORM_H_
#define OOPS_GENERIC_QCEFF_PROBITTRANSFORM_H_

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "oops/generic/qceff/Beta.h"
#include "oops/generic/qceff/Kde.h"
#include "oops/generic/qceff/RankHistogram.h"

namespace oops {
namespace qceff {

// Probit transform (QCEFF Part II) of either kind.

/// Kind and bounds of a probit transform
struct TransformSpec {
  enum class Kind {RankHistogram, Kde, Beta, Uniform};
  Kind kind = Kind::RankHistogram;
  bool hasBound = false;   ///< lower bound given (always for beta, uniform)
  double bound = 0.0;      ///< lower bound
  double tol = 0.0;        ///< members <= bound + tol are at the bound (rank histogram, KDE)
  double upper = 1.0;      ///< upper bound (beta, uniform)
};

/// Probit transform of any kind (rank histogram, KDE; beta or uniform on [bound, upper])
class ProbitTransform {
 public:
  /// Fits; inactive (identity, and nothing kept) without prior spread
  bool fit(const TransformSpec & spec, const double * x, const size_t n) {
    if (spec.kind == TransformSpec::Kind::Beta || spec.kind == TransformSpec::Kind::Uniform) {
      R_.reset();
      K_.reset();
      B_ = std::make_unique<BoundedTransform>();
      if (!B_->fit(spec.kind == TransformSpec::Kind::Beta ? BoundedTransform::Kind::Beta :
                   BoundedTransform::Kind::Uniform, x, n, spec.bound, spec.upper)) B_.reset();
      return active();
    }
    return fit(spec.kind == TransformSpec::Kind::Kde, x, n, spec.hasBound, spec.bound, spec.tol);
  }
  /// Fits a rank histogram or KDE transform; inactive without prior spread
  bool fit(const bool kde, const double * x, const size_t n, const bool hasBound,
           const double bound, const double tol) {
    R_.reset();
    K_.reset();
    B_.reset();
    if (kde) {
      K_ = std::make_unique<KdeTransform>();
      if (!K_->fit(x, n, hasBound, bound, tol)) K_.reset();
    } else {
      R_ = std::make_unique<RankHistogramTransform>();
      if (!R_->fit(x, n, hasBound, bound, tol)) R_.reset();
    }
    return active();
  }
  bool active() const {
    return static_cast<bool>(R_) || static_cast<bool>(K_) || static_cast<bool>(B_);
  }
  /// beta transform replaced by the uniform one (the moments admit no beta)
  bool fellBack() const {return B_ && B_->fellBack();}
  bool atBound(const double x) const {
    return R_ ? R_->atBound(x) : (K_ ? K_->atBound(x) : false);
  }
  /// Call once, after fit
  void priorProbit(const double * x, const size_t n, double * z) {
    if (K_) {
      K_->priorProbit(x, n, z);
    } else if (R_) {
      R_->priorProbit(x, n, z);
    } else if (B_) {
      for (size_t i = 0; i < n; ++i) z[i] = B_->probit(x[i]);
    }
  }
  double probit(const double x) const {
    return R_ ? R_->probit(x) : (K_ ? K_->probit(x) : (B_ ? B_->probit(x) : x));
  }
  double value(const double z) const {
    return R_ ? R_->value(z) : (K_ ? K_->value(z) : (B_ ? B_->value(z) : z));
  }

 private:
  std::unique_ptr<RankHistogramTransform> R_;
  std::unique_ptr<KdeTransform> K_;
  std::unique_ptr<BoundedTransform> B_;
};


}  // namespace qceff
}  // namespace oops

#endif  // OOPS_GENERIC_QCEFF_PROBITTRANSFORM_H_
