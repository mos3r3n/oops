/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_PREEMPTIVEFLOW_H_
#define OOPS_ASSIMILATION_PREEMPTIVEFLOW_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "eckit/container/KDTree.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/geometry/Point3.h"
#include "eckit/mpi/Comm.h"

/// \file PreemptiveFlow.h
/// Flow-dependent covariance localization of the preemptive forecast, after Brook, Bishop and
/// Protat (2026, arXiv:2611.34977), a variant of SENCORP (Bishop and Hodyss 2007, 2009).
///
/// The localized covariance between any two values, at the same or at different times, is
///
///     P_loc = sqrt(s s^T) o (W W^T)^o3,
///
/// s the raw ensemble variance and W the members smoothed in space and normalized to unit
/// variance. Cubing the smoothed correlation keeps its sign and removes most of the sampling
/// noise. W is taken from the ensemble at each time (the H(x) at the observation time, the
/// forecast at the forecast time), so the localization moves and deforms with the flow: no
/// cutoff, wind or advection factor. P_loc is the covariance of a modulated ensemble, the
/// products of three smoothed members: N(N+1)(N+2)/6 once repeats are merged, each scaled by
/// the root of its multiplicity. One gain-form ETKF (Bishop, Whitaker and Lei 2017) with these
/// columns, for all observations together, gives coefficients that update the N members at
/// every point of the forecast.
///
/// The smoothers follow the MPAS-STAT implementation (mpas_stat.preempt.flow), which the paper's
/// gridded (discrete cosine transform) smoothing does not apply to: mesh values are averaged on
/// quasi-uniform points "smoothing scale" apart and interpolated back; H(x) values are averaged
/// over neighbouring observations of the same obs space and variable with a Gaussian kernel of
/// the same width.

namespace oops {
namespace preemptive {
namespace flow {

constexpr double kEarthRadiusKm = 6371.229;
constexpr double kPi = 3.14159265358979323846;
/// standard deviation of the smoothing kernels, as a fraction of the smoothing scale
constexpr double kKernelStd = 0.72;
/// radius of the mesh interpolation, as a multiple of the smoothing scale
constexpr double kMeshRadius = 1.6;
/// rows of the modulated ensemble held at once
constexpr std::size_t kBlock = 512;

/// Unit vector of a point given in degrees
inline eckit::geometry::Point3 unitVector(const double lonDeg, const double latDeg) {
  const double lon = lonDeg * kPi / 180.0;
  const double lat = latDeg * kPi / 180.0;
  return eckit::geometry::Point3(std::cos(lat) * std::cos(lon), std::cos(lat) * std::sin(lon),
                                 std::sin(lat));
}
/// Chord on the unit sphere of an arc of \p km
inline double chord(const double km) {
  return 2.0 * std::sin(0.5 * std::min(km / kEarthRadiusKm, kPi));
}
/// Arc (km) of a chord on the unit sphere
inline double arcKm(const double c) {
  return 2.0 * kEarthRadiusKm * std::asin(std::min(std::max(0.5 * c, 0.0), 1.0));
}

struct KDTrait {
  typedef eckit::geometry::Point3 Point;
  typedef std::size_t Payload;
};
typedef eckit::KDTreeMemory<KDTrait> KDTree;

// -----------------------------------------------------------------------------
/// Member indices a <= b <= c of the modulated members and the root of the number of ordered
/// triples each stands for (1, 3 or 6), in the order a, then b, then c.
struct Triples {
  std::vector<std::size_t> a, b, c;
  std::vector<double> root;
  std::size_t size() const {return a.size();}
};

inline Triples uniqueTriples(const std::size_t n) {
  Triples t;
  for (std::size_t a = 0; a < n; ++a) {
    for (std::size_t b = a; b < n; ++b) {
      for (std::size_t c = b; c < n; ++c) {
        t.a.push_back(a);
        t.b.push_back(b);
        t.c.push_back(c);
        const int count = (a == b && b == c) ? 1 : ((a == b || b == c) ? 3 : 6);
        t.root.push_back(std::sqrt(static_cast<double>(count)));
      }
    }
  }
  return t;
}

/// Modulated ensemble of \p w (rows x N): (rows x M), with out out^T = (w w^T)^o3
inline void modulate(const Eigen::MatrixXd & w, const Triples & t, Eigen::MatrixXd & out) {
  out.resize(w.rows(), t.size());
  for (std::size_t k = 0; k < t.size(); ++k) {
    out.col(k) = (w.col(t.a[k]).array() * w.col(t.b[k]).array() * w.col(t.c[k]).array() *
                  t.root[k]).matrix();
  }
}

/// Rows of \p s divided by sqrt(|row|^2 + floor): unit variance where the smoothed spread is
/// well above the floor, fading to zero where there is none
inline void normalizeRows(Eigen::MatrixXd & s, const Eigen::VectorXd & floor) {
  ASSERT(floor.size() == s.rows());
  const double tiny = std::numeric_limits<float>::min();
  for (Eigen::Index r = 0; r < s.rows(); ++r) {
    s.row(r) /= std::sqrt(s.row(r).squaredNorm() + floor(r) + tiny);
  }
}

/// Ensemble standard deviation (N - 1) of each row
inline Eigen::VectorXd rowStd(const Eigen::MatrixXd & x) {
  ASSERT(x.cols() > 1);
  Eigen::VectorXd sd(x.rows());
  for (Eigen::Index r = 0; r < x.rows(); ++r) {
    const double mean = x.row(r).mean();
    sd(r) = std::sqrt((x.row(r).array() - mean).square().sum() / (x.cols() - 1.0));
  }
  return sd;
}

// -----------------------------------------------------------------------------
/// The observations of the update held by this task (each observation on exactly one task):
/// one row per assimilated value
struct Observations {
  Eigen::MatrixXd w;       ///< normalized smoothed H(x) perturbations (nobs x N)
  Eigen::VectorXd scale;   ///< H(x) standard deviation / observation error (nobs)
  Eigen::MatrixXd rhs;     ///< departure / error [, raw H(x) perturbations / error] (nobs x 1[+N])
};

/// Coefficients of the modulated members: column 0 gives the mean increment, columns 1..N
/// (absent for a mean-only update) the increments of the members' perturbations
struct Solution {
  Triples triples;
  Eigen::MatrixXd coefficients;   ///< (M x 1[+N])
  std::size_t nobs = 0;           ///< observations over all tasks
  bool observationSpace = false;  ///< eigenproblem in observation space (nobs <= M)
};

namespace detail {
/// Rows of \p local (nrow x k) of all tasks, in task order, on every task
inline Eigen::MatrixXd gatherRows(const Eigen::MatrixXd & local, const eckit::mpi::Comm & comm) {
  const int k = local.cols();
  std::vector<int> counts(comm.size());
  const int mine = local.rows() * k;
  comm.allGather(mine, counts.begin(), counts.end());
  std::vector<int> displs(comm.size(), 0);
  for (std::size_t p = 1; p < counts.size(); ++p) displs[p] = displs[p - 1] + counts[p - 1];
  const std::size_t total = displs.back() + counts.back();
  std::vector<double> send(mine);
  for (Eigen::Index r = 0; r < local.rows(); ++r) {
    for (int c = 0; c < k; ++c) send[r * k + c] = local(r, c);
  }
  std::vector<double> recv(total);
  comm.allGatherv(send.begin(), send.end(), recv.begin(), counts.data(), displs.data());
  const std::size_t nrow = k > 0 ? total / k : 0;
  Eigen::MatrixXd all(nrow, k);
  for (std::size_t r = 0; r < nrow; ++r) {
    for (int c = 0; c < k; ++c) all(r, c) = recv[r * k + c];
  }
  return all;
}

/// f(Gamma) applied to V^T right: 1/(g+1) on column 0 (mean), -1/(r(r+1)), r = sqrt(g+1), on
/// the others (perturbations, gain form: -(1 - (g+1)^-1/2)/g without the division by zero)
inline Eigen::MatrixXd applySpectrum(const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> & es,
                                     const Eigen::MatrixXd & right) {
  const Eigen::VectorXd gamma = es.eigenvalues().cwiseMax(0.0);
  Eigen::MatrixXd projected = es.eigenvectors().transpose() * right;
  for (Eigen::Index e = 0; e < gamma.size(); ++e) {
    projected(e, 0) /= gamma(e) + 1.0;
    if (projected.cols() > 1) {
      const double r = std::sqrt(gamma(e) + 1.0);
      projected.row(e).tail(projected.cols() - 1) *= -1.0 / (r * (r + 1.0));
    }
  }
  return es.eigenvectors() * projected;
}
}  // namespace detail

/// Gain-form ETKF with the modulated ensemble, for the observations of all tasks together.
/// S = diag(scale) modulate(w): rows of R^-1/2 H Z. The mean coefficients are
/// (S^T S + I)^-1 S^T rhs_0, the perturbation coefficients -V (1 - (G+1)^-1/2) G^-1 V^T S^T
/// rhs_j (S^T S = V G V^T), so that the increment at a point of normalized smoothed
/// perturbations w_x and spread sigma_x is sigma_x modulate(w_x) coefficients.
/// The eigenproblem is solved in the smaller of the observation space (all observations
/// gathered on every task) and the modulated-ensemble space (S^T S summed over the tasks,
/// solved on task 0).
inline Solution solve(const Observations & obs, const std::size_t nens,
                      const eckit::mpi::Comm & comm) {
  Solution sol;
  sol.triples = uniqueTriples(nens);
  const std::size_t nmod = sol.triples.size();
  const Eigen::Index ncol = obs.rhs.cols();
  ASSERT(obs.w.cols() == static_cast<Eigen::Index>(nens));
  ASSERT(obs.scale.size() == obs.w.rows() && obs.rhs.rows() == obs.w.rows());
  ASSERT(ncol == 1 || ncol == static_cast<Eigen::Index>(nens) + 1);
  std::size_t nobs = obs.w.rows();
  comm.allReduceInPlace(nobs, eckit::mpi::sum());
  sol.nobs = nobs;
  sol.coefficients = Eigen::MatrixXd::Zero(nmod, ncol);
  if (nobs == 0) return sol;

  Eigen::MatrixXd mod;
  if (nobs <= nmod) {
    // observation space: S S^T = (w w^T)^o3 o (scale scale^T)
    sol.observationSpace = true;
    Eigen::MatrixXd local(obs.w.rows(), nens + 1 + ncol);
    local << obs.w, obs.scale, obs.rhs;
    const Eigen::MatrixXd all = detail::gatherRows(local, comm);
    const Eigen::MatrixXd w = all.leftCols(nens);
    const Eigen::VectorXd scale = all.col(nens);
    const Eigen::MatrixXd rhs = all.rightCols(ncol);
    Eigen::MatrixXd gram = w * w.transpose();
    gram = gram.array().cube().matrix();
    gram = scale.asDiagonal() * gram * scale.asDiagonal();
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(gram);
    if (es.info() != Eigen::Success) {
      throw eckit::Exception("preemptive flow localization: eigendecomposition failed", Here());
    }
    const Eigen::MatrixXd result = detail::applySpectrum(es, rhs);
    // S^T result = f(S^T S) S^T rhs
    for (Eigen::Index r0 = 0; r0 < w.rows(); r0 += kBlock) {
      const Eigen::Index nr = std::min<Eigen::Index>(kBlock, w.rows() - r0);
      modulate(w.middleRows(r0, nr), sol.triples, mod);
      mod = scale.segment(r0, nr).asDiagonal() * mod;
      sol.coefficients.noalias() += mod.transpose() * result.middleRows(r0, nr);
    }
  } else {
    // modulated-ensemble space: S^T S and S^T rhs summed over the tasks
    Eigen::MatrixXd gram = Eigen::MatrixXd::Zero(nmod, nmod);
    Eigen::MatrixXd right = Eigen::MatrixXd::Zero(nmod, ncol);
    for (Eigen::Index r0 = 0; r0 < obs.w.rows(); r0 += kBlock) {
      const Eigen::Index nr = std::min<Eigen::Index>(kBlock, obs.w.rows() - r0);
      modulate(obs.w.middleRows(r0, nr), sol.triples, mod);
      mod = obs.scale.segment(r0, nr).asDiagonal() * mod;
      gram.selfadjointView<Eigen::Lower>().rankUpdate(mod.transpose());
      right.noalias() += mod.transpose() * obs.rhs.middleRows(r0, nr);
    }
    comm.reduceInPlace(gram.data(), gram.size(), eckit::mpi::sum(), 0);
    comm.reduceInPlace(right.data(), right.size(), eckit::mpi::sum(), 0);
    if (comm.rank() == 0) {
      const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(gram);   // lower triangle
      if (es.info() != Eigen::Success) {
        throw eckit::Exception("preemptive flow localization: eigendecomposition failed",
                               Here());
      }
      sol.coefficients = detail::applySpectrum(es, right);
    }
    comm.broadcast(sol.coefficients.data(), sol.coefficients.data() + sol.coefficients.size(),
                   0);
  }
  return sol;
}

/// Increments (rows x 1[+N]) at values of normalized smoothed perturbations \p w (rows x N) and
/// raw spread \p sigma: column 0 the mean increment, the others the perturbation increments
inline Eigen::MatrixXd increments(const Eigen::MatrixXd & w, const Eigen::VectorXd & sigma,
                                  const Solution & sol) {
  ASSERT(sigma.size() == w.rows());
  Eigen::MatrixXd out(w.rows(), sol.coefficients.cols());
  Eigen::MatrixXd mod;
  for (Eigen::Index r0 = 0; r0 < w.rows(); r0 += kBlock) {
    const Eigen::Index nr = std::min<Eigen::Index>(kBlock, w.rows() - r0);
    modulate(w.middleRows(r0, nr), sol.triples, mod);
    out.middleRows(r0, nr).noalias() = mod * sol.coefficients;
  }
  return sigma.asDiagonal() * out;
}

// -----------------------------------------------------------------------------
/// Two-step smoother of values at points of a mesh (the grid points of every task): averages on
/// quasi-uniform (Fibonacci) points "scale" apart, interpolated back with weights
/// (1 - d/r)^2, r = 1.6 scale. The same weights average the mesh onto the points (each grid
/// point's weights sum to one; all grid points weigh the same).
class MeshSmoother {
 public:
  MeshSmoother(const std::vector<double> & lon, const std::vector<double> & lat,
               const double scaleKm, const eckit::mpi::Comm & comm)
    : comm_(comm), ncell_(lon.size()) {
    ASSERT(lat.size() == lon.size());
    ASSERT(scaleKm > 0.0);
    const double radius = kMeshRadius * scaleKm;
    const double rchord = chord(radius);
    // latitude band of the mesh
    double latmin = 90.0, latmax = -90.0;
    for (const double y : lat) {
      latmin = std::min(latmin, y);
      latmax = std::max(latmax, y);
    }
    comm_.allReduceInPlace(latmin, eckit::mpi::min());
    comm_.allReduceInPlace(latmax, eckit::mpi::max());
    if (latmin > latmax) throw eckit::BadValue("MeshSmoother: no grid points", Here());
    const double nd = std::ceil(4.0 * kPi * std::pow(kEarthRadiusKm / scaleKm, 2));
    if (nd > 2.0e8) {
      throw eckit::BadValue("preemptive flow localization: smoothing scale " +
                            std::to_string(scaleKm) + " km is too small for this mesh", Here());
    }
    const std::size_t n = std::max<std::size_t>(64, static_cast<std::size_t>(nd));
    const double margin = radius / kEarthRadiusKm * 180.0 / kPi;
    const double zlow = std::sin(std::max(latmin - margin, -90.0) * kPi / 180.0);
    const double zhigh = std::sin(std::min(latmax + margin, 90.0) * kPi / 180.0);
    const std::int64_t first = std::max<std::int64_t>(
        0, static_cast<std::int64_t>(std::floor((1.0 - zhigh) * n / 2.0 - 0.5)));
    const std::int64_t last = std::min<std::int64_t>(
        n, static_cast<std::int64_t>(std::ceil((1.0 - zlow) * n / 2.0 + 0.5)));
    // points with a grid point within the radius (of any task)
    std::vector<eckit::geometry::Point3> cells(ncell_);
    for (std::size_t j = 0; j < ncell_; ++j) cells[j] = unitVector(lon[j], lat[j]);
    KDTree cellTree;
    if (ncell_ > 0) {
      std::vector<KDTree::Value> values;
      for (std::size_t j = 0; j < ncell_; ++j) values.emplace_back(cells[j], j);
      cellTree.build(values.begin(), values.end());
    }
    const double golden = kPi * (3.0 - std::sqrt(5.0));
    std::vector<int> keep(std::max<std::int64_t>(0, last - first), 0);
    std::vector<double> plon(keep.size()), plat(keep.size());
    for (std::int64_t i = first; i < last; ++i) {
      const double di = static_cast<double>(i);
      const double z = std::min(std::max(1.0 - (2.0 * di + 1.0) / n, -1.0), 1.0);
      plat[i - first] = std::asin(z) * 180.0 / kPi;
      plon[i - first] = std::fmod(di * golden * 180.0 / kPi + 180.0, 360.0) - 180.0;
      if (ncell_ > 0) {
        const auto nn = cellTree.nearestNeighbour(unitVector(plon[i - first], plat[i - first]));
        if (nn.distance() <= rchord) keep[i - first] = 1;
      }
    }
    comm_.allReduceInPlace(keep.begin(), keep.end(), eckit::mpi::max());
    std::vector<KDTree::Value> pvalues;
    for (std::size_t k = 0; k < keep.size(); ++k) {
      if (keep[k]) pvalues.emplace_back(unitVector(plon[k], plat[k]), npoint_++);
    }
    KDTree pointTree;
    pointTree.build(pvalues.begin(), pvalues.end());
    // interpolation weights of each grid point
    weights_.resize(ncell_);
    for (std::size_t j = 0; j < ncell_; ++j) {
      const auto close = pointTree.findInSphere(cells[j], rchord);
      double total = 0.0;
      for (const auto & c : close) {
        const double w = std::pow(std::max(1.0 - arcKm(c.distance()) / radius, 0.0), 2);
        if (w > 0.0) {
          weights_[j].emplace_back(c.payload(), w);
          total += w;
        }
      }
      if (total > 0.0) {
        for (auto & pw : weights_[j]) pw.second /= total;
      } else {
        weights_[j].assign(1, std::make_pair(pointTree.nearestNeighbour(cells[j]).payload(),
                                             1.0));
      }
    }
    total_ = Eigen::VectorXd::Zero(npoint_);
    for (std::size_t j = 0; j < ncell_; ++j) {
      for (const auto & pw : weights_[j]) total_(pw.first) += pw.second;
    }
    comm_.allReduceInPlace(total_.data(), total_.size(), eckit::mpi::sum());
  }

  std::size_t npoints() const {return npoint_;}

  /// \p x (ncell x k) smoothed into \p smoothed; \p coarseMeanSquare (k), if given, the mean
  /// over the points of the squared point averages (the same on every task)
  void smooth(const Eigen::MatrixXd & x, Eigen::MatrixXd & smoothed,
              Eigen::VectorXd * coarseMeanSquare = nullptr) const {
    ASSERT(static_cast<std::size_t>(x.rows()) == ncell_);
    const Eigen::Index k = x.cols();
    smoothed.resize(ncell_, k);
    if (coarseMeanSquare) coarseMeanSquare->resize(k);
    // columns in blocks: at most ~4e6 point values at once
    const Eigen::Index kb = std::max<Eigen::Index>(1, 4000000 / std::max<std::size_t>(npoint_,
                                                                                         1));
    for (Eigen::Index c0 = 0; c0 < k; c0 += kb) {
      const Eigen::Index nc = std::min(kb, k - c0);
      Eigen::MatrixXd sums = Eigen::MatrixXd::Zero(npoint_, nc);
      for (std::size_t j = 0; j < ncell_; ++j) {
        for (const auto & pw : weights_[j]) {
          sums.row(pw.first) += pw.second * x.block(j, c0, 1, nc);
        }
      }
      comm_.allReduceInPlace(sums.data(), sums.size(), eckit::mpi::sum());
      const double tiny = std::numeric_limits<double>::min();
      for (std::size_t p = 0; p < npoint_; ++p) sums.row(p) /= std::max(total_(p), tiny);
      if (coarseMeanSquare && npoint_ > 0) {
        coarseMeanSquare->segment(c0, nc) = sums.colwise().squaredNorm().transpose() /
                                            static_cast<double>(npoint_);
      }
      for (std::size_t j = 0; j < ncell_; ++j) {
        smoothed.block(j, c0, 1, nc).setZero();
        for (const auto & pw : weights_[j]) {
          smoothed.block(j, c0, 1, nc) += pw.second * sums.row(pw.first);
        }
      }
    }
  }

 private:
  const eckit::mpi::Comm & comm_;
  std::size_t ncell_;
  std::size_t npoint_ = 0;
  std::vector<std::vector<std::pair<std::size_t, double>>> weights_;
  Eigen::VectorXd total_;
};

// -----------------------------------------------------------------------------
/// Values (nobs x N) averaged over the observations of the same \p group within three kernel
/// standard deviations, weights exp(-d^2/2), d the distance in standard deviations: horizontal
/// std 0.72 scale; with \p verticalStd > 0, d^2 also has ((z1 - z2) / verticalStd)^2 (a missing
/// z counts as 0).
inline Eigen::MatrixXd smoothObservations(const std::vector<double> & lon,
                                          const std::vector<double> & lat,
                                          const std::vector<double> & z,
                                          const std::vector<std::size_t> & group,
                                          const Eigen::MatrixXd & values, const double scaleKm,
                                          const double verticalStd) {
  const std::size_t nobs = values.rows();
  ASSERT(lon.size() == nobs && lat.size() == nobs && z.size() == nobs && group.size() == nobs);
  if (scaleKm <= 0.0) return values;
  Eigen::MatrixXd out(values.rows(), values.cols());
  const double std = kKernelStd * scaleKm / kEarthRadiusKm;   // chord on the unit sphere
  const double vstd = verticalStd;
  std::vector<std::size_t> order(nobs);
  for (std::size_t r = 0; r < nobs; ++r) order[r] = r;
  std::stable_sort(order.begin(), order.end(),
                   [&](std::size_t i, std::size_t j) {return group[i] < group[j];});
  for (std::size_t g0 = 0; g0 < nobs; ) {
    std::size_t g1 = g0;
    while (g1 < nobs && group[order[g1]] == group[order[g0]]) ++g1;
    std::vector<KDTree::Value> pts;
    for (std::size_t q = g0; q < g1; ++q) pts.emplace_back(unitVector(lon[order[q]],
                                                                      lat[order[q]]), order[q]);
    KDTree tree;
    tree.build(pts.begin(), pts.end());
    for (std::size_t q = g0; q < g1; ++q) {
      const std::size_t r = order[q];
      const double zr = std::isfinite(z[r]) ? z[r] : 0.0;
      double total = 0.0;
      Eigen::RowVectorXd sum = Eigen::RowVectorXd::Zero(values.cols());
      for (const auto & c : tree.findInSphere(unitVector(lon[r], lat[r]), 3.0 * std)) {
        const std::size_t s = c.payload();
        double d2 = std::pow(c.distance() / std, 2);
        if (vstd > 0.0) {
          const double zs = std::isfinite(z[s]) ? z[s] : 0.0;
          d2 += std::pow((zr - zs) / vstd, 2);
        }
        if (d2 > 9.0) continue;
        const double w = std::exp(-0.5 * d2);
        total += w;
        sum += w * values.row(s);
      }
      out.row(r) = total > 0.0 ? Eigen::RowVectorXd(sum / total) : values.row(r);
    }
    g0 = g1;
  }
  return out;
}

}  // namespace flow
}  // namespace preemptive
}  // namespace oops

#endif  // OOPS_ASSIMILATION_PREEMPTIVEFLOW_H_
