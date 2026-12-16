/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_LPFWEIGHTS_H_
#define OOPS_ASSIMILATION_LPFWEIGHTS_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <random>
#include <string>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"

namespace oops {

namespace lpf {

/// Particle filter weights and the deterministic transform of the local nonlinear ensemble
/// transform filter (LNETF; Toedter and Ahrens 2015, MWR 143, 1347-1367; Feng, Wang and
/// Poterjoy 2020, MWR 148, 4377-4395), with adaptive tempering.
///
/// The members' squared misfits S_i = 1/2 sum_j (rho_j / sigma_j^2) (dy_j - Yb_ij)^2 (R-localized)
/// give the weights w_i ~ exp(-beta S_i). For a step with weights w the members become
/// x_k <- xmean + X (w + T e_k) with T = sqrt((N-1) / (1 - sum w^2)) (diag(w) - w w^T)^(1/2)
/// (symmetric square root): the weighted mean, and the weighted covariance with the unbiased
/// normalization, so equal weights leave the ensemble unchanged. Adaptive tempering: each step
/// takes the largest beta (of what is left of 1) whose effective sample size
/// 1 / sum w^2 is at least \p target N, the observation-space ensemble is updated by the step,
/// and the steps are composed. Between steps the transform is followed by a mean-preserving
/// random rotation (\p rotations, Toedter and Ahrens 2015): the deterministic symmetric
/// square root alone keeps the members' identities, which biases the next step's weights
/// (two half steps gave half the analysis increment of a single step in a Gaussian test).
/// With \p limitLast every step keeps Neff/N >= target and what is left of the likelihood
/// after \p maxSteps is not assimilated (Result::unassimilated); otherwise the last step takes
/// it all, however degenerate.
/// Returns the mean weights \p wa (mean increment X wa) and the perturbation transform \p Wa
/// (perturbations X Wa), in the LETKF's convention.
/// Mean-preserving random orthogonal matrices (N x N, Omega 1 = 1), Haar distributed on the
/// complement of the ones vector, from a fixed seed: the same at every grid point and task
inline std::vector<Eigen::MatrixXd> meanPreservingRotations(const Eigen::Index N,
                                                            const int count,
                                                            const unsigned int seed) {
  std::vector<Eigen::MatrixXd> rot;
  std::mt19937 gen(seed);
  std::normal_distribution<double> nd(0.0, 1.0);
  auto randn = [&](const Eigen::Index r, const Eigen::Index c) {
    Eigen::MatrixXd M(r, c);
    for (Eigen::Index j = 0; j < c; ++j) for (Eigen::Index i = 0; i < r; ++i) M(i, j) = nd(gen);
    return M;
  };
  const Eigen::VectorXd one = Eigen::VectorXd::Constant(N, 1.0 / std::sqrt(N));
  for (int k = 0; k < count; ++k) {
    Eigen::MatrixXd M(N, N);
    M.col(0) = one;
    M.rightCols(N - 1) = randn(N, N - 1);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qrB(M);
    const Eigen::MatrixXd Q = qrB.householderQ() * Eigen::MatrixXd::Identity(N, N);
    const Eigen::MatrixXd B = Q.rightCols(N - 1);          // orthonormal complement of 1
    const Eigen::HouseholderQR<Eigen::MatrixXd> qrR(randn(N - 1, N - 1));
    Eigen::MatrixXd R = qrR.householderQ() * Eigen::MatrixXd::Identity(N - 1, N - 1);
    const Eigen::MatrixXd U = qrR.matrixQR().triangularView<Eigen::Upper>();
    for (Eigen::Index j = 0; j < N - 1; ++j) {
      if (U(j, j) < 0.0) R.col(j) *= -1.0;   // Haar
    }
    rot.push_back(one * one.transpose() + B * R * B.transpose());
  }
  return rot;
}

struct Result {
  int steps = 0;
  double minNeff = 0.0;        ///< smallest effective sample size of the steps (fraction of N)
  double unassimilated = 0.0;  ///< fraction of the likelihood exponent left (limitLast)
};

inline Result weights(const Eigen::VectorXd & dy, const Eigen::MatrixXd & Yb,
                      const Eigen::VectorXd & invVar, const double target, const int maxSteps,
                      const std::vector<Eigen::MatrixXd> & rotations,
                      Eigen::VectorXd & wa, Eigen::MatrixXd & Wa,
                      const bool limitLast = true) {
  const Eigen::Index N = Yb.rows();
  const Eigen::Index p = Yb.cols();
  wa = Eigen::VectorXd::Zero(N);
  Wa = Eigen::MatrixXd::Identity(N, N);
  Result res;
  res.minNeff = 1.0;
  if (p == 0) return res;
  Eigen::MatrixXd Y = Yb;            // current observation-space perturbations (N x p)
  Eigen::VectorXd d = dy;            // current innovations about the current mean
  double left = 1.0;
  Eigen::VectorXd S(N), w(N);
  auto weightsFor = [&](const double beta, Eigen::VectorXd & ww) {
    const double smin = S.minCoeff();
    for (Eigen::Index i = 0; i < N; ++i) ww(i) = std::exp(-beta * (S(i) - smin));
    ww /= ww.sum();
    return 1.0 / (ww.squaredNorm() * N);   // Neff / N
  };
  while (left > 0.0 && res.steps < maxSteps) {
    for (Eigen::Index i = 0; i < N; ++i) {
      double s = 0.0;
      for (Eigen::Index j = 0; j < p; ++j) {
        const double m = d(j) - Y(i, j);
        s += invVar(j) * m * m;
      }
      S(i) = 0.5 * s;
    }
    // largest beta <= left with Neff/N >= target; the last allowed step takes all that is left
    // unless limitLast (then the rest of the likelihood is dropped, as an inflated R: a
    // degenerate last step would collapse the members, and RTPS would blow up round-off)
    double beta = left;
    double neff = weightsFor(beta, w);
    if (neff < target && (res.steps + 1 < maxSteps || limitLast)) {
      double lo = 0.0, hi = left;
      for (int it = 0; it < 50; ++it) {
        const double mid = 0.5 * (lo + hi);
        if (weightsFor(mid, w) >= target) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      beta = lo > 0.0 ? lo : hi;   // a tiny step if even the smallest one is degenerate
      neff = weightsFor(beta, w);
    }
    res.minNeff = std::min(res.minNeff, neff);
    // LNETF transform of this step
    Eigen::MatrixXd A = -w * w.transpose();
    A.diagonal() += w;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
    const Eigen::VectorXd ev = es.eigenvalues().cwiseMax(0.0).cwiseSqrt();
    const double norm = std::sqrt((N - 1.0) / std::max(1.0 - w.squaredNorm(), 1.0e-12));
    Eigen::MatrixXd T = norm * es.eigenvectors() * ev.asDiagonal() *
                        es.eigenvectors().transpose();
    if (left - beta > 1.0e-12 && static_cast<size_t>(res.steps) < rotations.size()) {
      T = T * rotations[res.steps];   // another step follows
    }
    // compose with the previous steps: mean weights, perturbation transform
    wa += Wa * w;
    Wa = Wa * T;
    // observation space: new mean (Y^T w) and perturbations (T^T Y)
    d -= Y.transpose() * w;
    Y = T.transpose() * Y;
    left -= beta;
    ++res.steps;
    if (left < 1.0e-12) left = 0.0;
  }
  res.unassimilated = left;
  return res;
}


/// Options of the local particle filter ("local ensemble DA.lpf"), shared by the LPF solver and
/// the blend with the LETKF / GETKF (hybrid, SDL)
struct Options {
  double alpha = 1.0;        ///< "hybrid alpha": weight of the PF (1: pure PF)
  double target = 0.5;       ///< "target effective size": Neff/N of each tempering step
  int maxSteps = 5;          ///< "max tempering steps"
  bool limitLast = true;     ///< "limit last step": the last step keeps Neff/N >= target too
  bool perLevel = false;     ///< "vertical localization" present: PF weights per model level
  std::string modelCoordinate = "height";   ///< "vertical localization.model coordinate"
  std::vector<Eigen::MatrixXd> rotations;   ///< between tempering steps (same everywhere)

  // "two-stage": the PF on some observations first, then the solver on the others
  bool twoStage = false;
  std::vector<std::string> pfSpaces;     ///< "two-stage.obs spaces" (empty: all)
  bool adaptive = false;                 ///< "two-stage.selection": all | adaptive
  double minFractionAtMinimum = 0.2;     ///< adaptive: members tied at the ensemble minimum
  double skewness = 1.0;                 ///< adaptive: |skewness| of the observation prior
  double cutoff = 0.0;                   ///< "two-stage.horizontal cutoff" [m]

  Options(const eckit::Configuration & conf, const Eigen::Index nens) {
    alpha = conf.getDouble("hybrid alpha", 1.0);
    target = conf.getDouble("target effective size", 0.5);
    maxSteps = conf.getInt("max tempering steps", 5);
    limitLast = conf.getBool("limit last step", true);
    if (!(alpha >= 0.0 && alpha <= 1.0)) {
      throw eckit::BadValue("lpf: 'hybrid alpha' must be in [0, 1]");
    }
    if (!(target > 0.0 && target <= 1.0)) {
      throw eckit::BadValue("lpf: 'target effective size' must be in (0, 1]");
    }
    if (maxSteps < 1) throw eckit::BadValue("lpf: 'max tempering steps' must be >= 1");
    if (nens < 2) throw eckit::BadValue("lpf: at least 2 members are needed");
    perLevel = conf.has("vertical localization");
    if (perLevel) {
      modelCoordinate = conf.getString("vertical localization.model coordinate", "height");
      if (modelCoordinate != "height" && modelCoordinate != "pressure") {
        throw eckit::BadValue("lpf: 'vertical localization.model coordinate' must be height "
                              "or pressure");
      }
    }
    twoStage = conf.has("two-stage");
    if (twoStage) {
      if (conf.has("hybrid alpha")) {
        throw eckit::BadValue("lpf: 'hybrid alpha' (blend of the analyses) and 'two-stage' "
                              "exclude each other");
      }
      const eckit::LocalConfiguration ts(conf, "two-stage");
      if (ts.has("obs spaces")) pfSpaces = ts.getStringVector("obs spaces");
      const std::string sel = ts.getString("selection", "all");
      if (sel != "all" && sel != "adaptive") {
        throw eckit::BadValue("lpf: 'two-stage.selection' must be all or adaptive");
      }
      adaptive = (sel == "adaptive");
      minFractionAtMinimum = ts.getDouble("min fraction at minimum", 0.2);
      skewness = ts.getDouble("skewness", 1.0);
      if (!(minFractionAtMinimum > 0.0 && minFractionAtMinimum < 1.0) || !(skewness > 0.0)) {
        throw eckit::BadValue("lpf: 'two-stage.min fraction at minimum' must be in (0, 1) and "
                              "'skewness' > 0");
      }
      cutoff = ts.getDouble("horizontal cutoff", 0.0);
      if (!(cutoff > 0.0)) {
        throw eckit::BadValue("lpf: 'two-stage.horizontal cutoff' [m] is required (at least "
                              "the support of the PF observations' horizontal localization)");
      }
    }
    rotations = meanPreservingRotations(nens, std::max(maxSteps - 1, 0),
                                        conf.getUnsigned("random seed", 20261216));
  }
};

}  // namespace lpf

}  // namespace oops

#endif  // OOPS_ASSIMILATION_LPFWEIGHTS_H_
