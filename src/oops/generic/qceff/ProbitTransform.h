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

#include "oops/generic/qceff/Kde.h"
#include "oops/generic/qceff/RankHistogram.h"

namespace oops {
namespace qceff {

// Probit transform (QCEFF Part II) of either kind.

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


}  // namespace qceff
}  // namespace oops

#endif  // OOPS_GENERIC_QCEFF_PROBITTRANSFORM_H_
