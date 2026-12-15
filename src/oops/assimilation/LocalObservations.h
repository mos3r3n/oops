/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_LOCALOBSERVATIONS_H_
#define OOPS_ASSIMILATION_LOCALOBSERVATIONS_H_

#include <Eigen/Dense>
#include <cstddef>
#include <vector>

namespace oops {

// -----------------------------------------------------------------------------
/// The observations of one grid point's local volume, as the local ensemble solvers use them:
/// serial indices per obs space (the order of DeparturesEnsemble::packEigen), the innovations
/// and the R-localized inverse error variances on them.
struct LocalObservations {
  std::vector<std::vector<size_t>> idx;   ///< [obs space] serial indices, increasing
  Eigen::VectorXd dy;                     ///< y - H(x) on the local observations
  Eigen::VectorXd invVar;                 ///< localization weight / sigma_o^2 (R-localized)
  Eigen::VectorXd rho;                    ///< localization weight (ranking for the selection)
  Eigen::VectorXd ivar0;                  ///< 1 / sigma_o^2 (unlocalized)
  size_t size() const {return static_cast<size_t>(dy.size());}

  /// Keep the observations at \p keep (increasing positions in the packEigen order)
  void subset(const std::vector<size_t> & keep) {
    std::vector<std::vector<size_t>> newIdx(idx.size());
    Eigen::VectorXd ndy(keep.size()), niv(keep.size()), nrho(keep.size()), niv0(keep.size());
    size_t pos = 0, space = 0, start = 0;
    for (size_t k = 0; k < keep.size(); ++k) {
      const size_t p = keep[k];
      while (p >= start + idx[space].size()) {start += idx[space].size(); ++space;}
      newIdx[space].push_back(idx[space][p - start]);
      ndy[pos] = dy[p];
      niv[pos] = invVar[p];
      nrho[pos] = rho[p];
      niv0[pos] = ivar0[p];
      ++pos;
    }
    idx.swap(newIdx);
    dy = ndy;
    invVar = niv;
    rho = nrho;
    ivar0 = niv0;
  }
};

// -----------------------------------------------------------------------------
/// Diagonal R of the local observations, with the two methods of ObsErrors that the ETKF
/// linear algebra (ETKFLinearAlgebra.h) uses on a localized R. Built directly from the local
/// inverse variances, without localizing the full ObsErrors.
class LocalDiagonalR {
 public:
  explicit LocalDiagonalR(const Eigen::VectorXd & invVar) : invVar_(invVar) {}
  /// zz R^-1 (columns: observations), in single precision as ObsErrorDiagonal does
  Eigen::MatrixXd localInverseMultiply(const Eigen::MatrixXf & zz) const {
    const Eigen::RowVectorXf iv = invVar_.cast<float>().transpose();
    Eigen::MatrixXf out(zz.rows(), zz.cols());
    for (Eigen::Index ii = 0; ii < zz.rows(); ++ii) out.row(ii) = zz.row(ii).cwiseProduct(iv);
    return out.cast<double>();
  }
  Eigen::VectorXd local_invVarR() const {return invVar_;}

 private:
  Eigen::VectorXd invVar_;
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_LOCALOBSERVATIONS_H_
