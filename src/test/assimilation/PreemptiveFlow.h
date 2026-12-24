/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef TEST_ASSIMILATION_PREEMPTIVEFLOW_H_
#define TEST_ASSIMILATION_PREEMPTIVEFLOW_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

#include "eckit/mpi/Comm.h"
#include "eckit/testing/Test.h"

#include "oops/../test/TestEnvironment.h"
#include "oops/assimilation/PreemptiveFlow.h"
#include "oops/mpi/mpi.h"
#include "oops/runs/Test.h"
#include "oops/util/Expect.h"

namespace test {

namespace preemptiveflow {

namespace pf = oops::preemptive::flow;

/// A reproducible pseudo-random number in (-1, 1) (the same on every task)
inline double noise(std::uint64_t a, std::uint64_t b, std::uint64_t c) {
  std::uint64_t x = a * 0x9e3779b97f4a7c15ULL + b * 0xbf58476d1ce4e5b9ULL + c + 1;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  x ^= x >> 31;
  return 2.0 * (static_cast<double>(x >> 11) / 9007199254740992.0) - 1.0;
}

inline Eigen::MatrixXd randomMatrix(int rows, int cols, std::uint64_t seed) {
  Eigen::MatrixXd m(rows, cols);
  for (int r = 0; r < rows; ++r) {
    for (int c = 0; c < cols; ++c) m(r, c) = noise(seed, r, c);
  }
  return m;
}

/// Unit rows
inline Eigen::MatrixXd unitRows(Eigen::MatrixXd m) {
  for (int r = 0; r < m.rows(); ++r) m.row(r).normalize();
  return m;
}

/// Symmetric matrix function by eigendecomposition
template <typename F>
Eigen::MatrixXd matrixFunction(const Eigen::MatrixXd & a, F f) {
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(a);
  Eigen::VectorXd d = es.eigenvalues();
  for (int k = 0; k < d.size(); ++k) d(k) = f(d(k));
  return es.eigenvectors() * d.asDiagonal() * es.eigenvectors().transpose();
}

/// The update by the explicit Kalman formulas with the localized covariances
/// P = sqrt(s s^T) o (w w^T)^o3, the observations split over the tasks: the solver's result is
/// checked against them, for both eigenproblems.
void checkSolve(const int nens, const int nobs, const int nx, const bool meanOnly) {
  const eckit::mpi::Comm & comm = oops::mpi::world();
  const Eigen::MatrixXd wo = unitRows(randomMatrix(nobs, nens, 1));
  const Eigen::VectorXd so = randomMatrix(nobs, 1, 2).array().abs() + 0.5;
  const Eigen::VectorXd err = randomMatrix(nobs, 1, 3).array().abs() + 0.3;
  const Eigen::VectorXd dep = randomMatrix(nobs, 1, 4);
  const Eigen::MatrixXd yp = randomMatrix(nobs, nens, 5);
  const Eigen::MatrixXd wx = unitRows(randomMatrix(nx, nens, 6));
  const Eigen::VectorXd sx = randomMatrix(nx, 1, 7).array().abs() + 0.5;
  const Eigen::MatrixXd xp = randomMatrix(nx, nens, 8);

  // this task's observations: every comm.size()-th
  std::vector<int> mine;
  for (int r = comm.rank(); r < nobs; r += comm.size()) mine.push_back(r);
  pf::Observations obs;
  obs.w.resize(mine.size(), nens);
  obs.scale.resize(mine.size());
  obs.rhs.resize(mine.size(), meanOnly ? 1 : nens + 1);
  for (size_t k = 0; k < mine.size(); ++k) {
    const int r = mine[k];
    obs.w.row(k) = wo.row(r);
    obs.scale(k) = so(r) / err(r);
    obs.rhs(k, 0) = dep(r) / err(r);
    if (!meanOnly) obs.rhs.row(k).tail(nens) = yp.row(r) / err(r);
  }
  const pf::Solution sol = pf::solve(obs, nens, comm);
  EXPECT(sol.nobs == static_cast<size_t>(nobs));
  EXPECT(sol.observationSpace == (static_cast<size_t>(nobs) <= sol.triples.size()));
  const Eigen::MatrixXd inc = pf::increments(wx, sx, sol);

  // explicit: P_xo (P_oo + R)^-1 d, and the square-root (Potter) form of the perturbations
  // X'a - X'b = -P_xo R^-1/2 (I + A)^-1/2 ((I + A)^1/2 + I)^-1 R^-1/2 Y'
  const Eigen::MatrixXd cxo = (wx * wo.transpose()).array().cube().matrix();
  const Eigen::MatrixXd coo = (wo * wo.transpose()).array().cube().matrix();
  const Eigen::MatrixXd pxo = sx.asDiagonal() * cxo * so.asDiagonal();
  const Eigen::MatrixXd poo = so.asDiagonal() * coo * so.asDiagonal();
  const Eigen::MatrixXd rr = err.array().square().matrix().asDiagonal();
  const Eigen::VectorXd mean = pxo * (poo + rr).ldlt().solve(dep);
  const Eigen::VectorXd rinvh = err.cwiseInverse();
  const Eigen::MatrixXd a = rinvh.asDiagonal() * poo * rinvh.asDiagonal();
  const Eigen::MatrixXd id = Eigen::MatrixXd::Identity(nobs, nobs);
  const Eigen::MatrixXd g = matrixFunction(a, [](double x) {
    const double r = std::sqrt(1.0 + std::max(x, 0.0));
    return 1.0 / (r * (r + 1.0));
  });
  const Eigen::MatrixXd pert = -pxo * rinvh.asDiagonal() * g * rinvh.asDiagonal() * yp;

  const double scale = 1.0 + mean.cwiseAbs().maxCoeff();
  EXPECT((inc.col(0) - mean).cwiseAbs().maxCoeff() < 1.0e-10 * scale);
  if (!meanOnly) {
    const double pscale = 1.0 + pert.cwiseAbs().maxCoeff();
    EXPECT((inc.rightCols(nens) - pert).cwiseAbs().maxCoeff() < 1.0e-10 * pscale);
  } else {
    EXPECT(inc.cols() == 1);
  }
  oops::Log::info() << "PreemptiveFlow solve: N " << nens << ", " << nobs << " observations, "
                    << sol.triples.size() << " modulated members, "
                    << (sol.observationSpace ? "observation" : "modulated-ensemble")
                    << " space, max |mean increment| " << mean.cwiseAbs().maxCoeff()
                    << std::endl;
}

/// A regional mesh: points every \p dkm km around (lon0, lat0), split over the tasks
struct Mesh {
  std::vector<double> lon, lat;
};

inline Mesh regionalMesh(int n, double dkm, int rank, int size) {
  Mesh all, mine;
  const double dlat = dkm / pf::kEarthRadiusKm * 180.0 / pf::kPi;
  for (int i = 0; i < n; ++i) {
    for (int j = 0; j < n; ++j) {
      const double la = 1.3 + (i - n / 2) * dlat + 0.1 * dlat * noise(11, i, j);
      const double lo = 103.8 + (j - n / 2) * dlat / std::cos(la * pf::kPi / 180.0) +
                        0.1 * dlat * noise(12, i, j);
      all.lon.push_back(lo);
      all.lat.push_back(la);
    }
  }
  for (size_t k = 0; k < all.lon.size(); ++k) {
    if (static_cast<int>(k % size) == rank) {
      mine.lon.push_back(all.lon[k]);
      mine.lat.push_back(all.lat[k]);
    }
  }
  return mine;
}

}  // namespace preemptiveflow

CASE("assimilation/PreemptiveFlow/triples") {
  namespace pf = oops::preemptive::flow;
  const pf::Triples t = pf::uniqueTriples(5);
  EXPECT(t.size() == 35);
  const Eigen::MatrixXd w = preemptiveflow::randomMatrix(7, 5, 21);
  Eigen::MatrixXd mod;
  pf::modulate(w, t, mod);
  const Eigen::MatrixXd cube = (w * w.transpose()).array().cube().matrix();
  EXPECT((mod * mod.transpose() - cube).cwiseAbs().maxCoeff() < 1.0e-12);
  EXPECT(pf::uniqueTriples(30).size() == 4960);
  // normalization and spread
  Eigen::MatrixXd s = w;
  pf::normalizeRows(s, Eigen::VectorXd::Zero(7));
  EXPECT((s.rowwise().squaredNorm().array() - 1.0).abs().maxCoeff() < 1.0e-12);
  Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(2, 5);
  pf::normalizeRows(zero, Eigen::VectorXd::Zero(2));
  EXPECT(zero.cwiseAbs().maxCoeff() == 0.0);
  const Eigen::VectorXd sd = pf::rowStd(w);
  const double m = w.row(0).mean();
  EXPECT(std::abs(sd(0) - std::sqrt((w.row(0).array() - m).square().sum() / 4.0)) < 1.0e-14);
}

CASE("assimilation/PreemptiveFlow/solveObservationSpace") {
  preemptiveflow::checkSolve(4, 13, 6, false);   // 13 <= 20 modulated members
  preemptiveflow::checkSolve(4, 13, 6, true);
}

CASE("assimilation/PreemptiveFlow/solveEnsembleSpace") {
  preemptiveflow::checkSolve(4, 47, 6, false);   // 47 > 20
  preemptiveflow::checkSolve(3, 31, 5, true);    // 31 > 10
}

CASE("assimilation/PreemptiveFlow/solveNoObservations") {
  namespace pf = oops::preemptive::flow;
  pf::Observations obs;
  obs.w.resize(0, 4);
  obs.scale.resize(0);
  obs.rhs.resize(0, 5);
  const pf::Solution sol = pf::solve(obs, 4, oops::mpi::world());
  EXPECT(sol.nobs == 0);
  EXPECT(sol.coefficients.cwiseAbs().maxCoeff() == 0.0);
}

CASE("assimilation/PreemptiveFlow/meshSmoother") {
  namespace pf = oops::preemptive::flow;
  const eckit::mpi::Comm & comm = oops::mpi::world();
  const int n = 24;
  const double dkm = 3.0;
  const preemptiveflow::Mesh mine = preemptiveflow::regionalMesh(n, dkm, comm.rank(),
                                                                 comm.size());
  const preemptiveflow::Mesh all = preemptiveflow::regionalMesh(n, dkm, 0, 1);
  const pf::MeshSmoother sm(mine.lon, mine.lat, 12.0, comm);
  const pf::MeshSmoother sm1(all.lon, all.lat, 12.0, oops::mpi::myself());
  EXPECT(sm.npoints() == sm1.npoints());
  EXPECT(sm.npoints() > 10);
  // a constant stays constant; a field: the same smoothing on any number of tasks
  auto field = [](double lo, double la, int c) {
    return std::sin(0.7 * lo * (c + 1)) + std::cos(1.3 * la) + 0.3 * c;
  };
  Eigen::MatrixXd x(mine.lon.size(), 3), x1(all.lon.size(), 3);
  for (size_t j = 0; j < mine.lon.size(); ++j) {
    x(j, 0) = 2.5;
    for (int c = 1; c < 3; ++c) x(j, c) = field(mine.lon[j], mine.lat[j], c);
  }
  for (size_t j = 0; j < all.lon.size(); ++j) {
    x1(j, 0) = 2.5;
    for (int c = 1; c < 3; ++c) x1(j, c) = field(all.lon[j], all.lat[j], c);
  }
  Eigen::MatrixXd s, s1;
  Eigen::VectorXd ms, ms1;
  sm.smooth(x, s, &ms);
  sm1.smooth(x1, s1, &ms1);
  EXPECT((s.col(0).array() - 2.5).abs().maxCoeff() < 1.0e-12);
  EXPECT(std::abs(ms(0) - 6.25) < 1.0e-12);
  EXPECT((ms - ms1).cwiseAbs().maxCoeff() < 1.0e-12);
  for (size_t j = 0; j < mine.lon.size(); ++j) {
    const size_t k = j * comm.size() + comm.rank();
    EXPECT((s.row(j) - s1.row(k)).cwiseAbs().maxCoeff() < 1.0e-12);
  }
  // smoothing reduces the variance of noise
  Eigen::MatrixXd r1(all.lon.size(), 1), rs;
  for (size_t j = 0; j < all.lon.size(); ++j) r1(j, 0) = preemptiveflow::noise(31, j, 0);
  sm1.smooth(r1, rs);
  EXPECT(rs.squaredNorm() < 0.2 * r1.squaredNorm());
}

CASE("assimilation/PreemptiveFlow/observationSmoother") {
  namespace pf = oops::preemptive::flow;
  // three close observations of group 0, one far, one close of group 1
  const std::vector<double> lon{103.80, 103.81, 103.82, 110.0, 103.81};
  const std::vector<double> lat{1.30, 1.30, 1.31, 1.30, 1.30};
  const std::vector<double> z(5, std::nan(""));
  const std::vector<size_t> group{0, 0, 0, 0, 1};
  Eigen::MatrixXd v(5, 2);
  v << 1.0, 2.0,  3.0, 4.0,  5.0, 6.0,  7.0, 8.0,  9.0, 10.0;
  const Eigen::MatrixXd s = pf::smoothObservations(lon, lat, z, group, v, 10.0, 0.0);
  EXPECT((s.row(3) - v.row(3)).cwiseAbs().maxCoeff() == 0.0);   // alone
  EXPECT((s.row(4) - v.row(4)).cwiseAbs().maxCoeff() == 0.0);   // alone in its group
  EXPECT(s(0, 0) > 1.0 && s(0, 0) < 5.0 && s(1, 0) > 1.0 && s(1, 0) < 5.0);
  EXPECT(std::abs(s(1, 1) - s(1, 0) - 1.0) < 1.0e-12);   // the same weights for every column
  // a constant stays constant; far apart in the vertical, nothing is averaged
  Eigen::MatrixXd c = Eigen::MatrixXd::Constant(5, 2, 3.0);
  EXPECT((pf::smoothObservations(lon, lat, z, group, c, 10.0, 0.0).array() - 3.0).abs()
         .maxCoeff() < 1.0e-12);
  const std::vector<double> zf{0.0, 100.0, 200.0, 0.0, 0.0};
  const Eigen::MatrixXd sv = pf::smoothObservations(lon, lat, zf, group, v, 10.0, 1.0);
  EXPECT((sv - v).cwiseAbs().maxCoeff() == 0.0);
  // no smoothing
  EXPECT((pf::smoothObservations(lon, lat, z, group, v, 0.0, 0.0) - v).cwiseAbs().maxCoeff()
         == 0.0);
}

class PreemptiveFlow : public oops::Test {
 public:
  using oops::Test::Test;
 private:
  std::string testid() const override {return "test::PreemptiveFlow";}
  void register_tests() const override {}
  void clear() const override {}
};

}  // namespace test

#endif  // TEST_ASSIMILATION_PREEMPTIVEFLOW_H_
