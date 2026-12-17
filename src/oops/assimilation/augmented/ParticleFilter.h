/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_AUGMENTED_PARTICLEFILTER_H_
#define OOPS_ASSIMILATION_AUGMENTED_PARTICLEFILTER_H_

// Member definitions of AugmentedLocalEnsembleSolver: local particle filter
// (blend of the analyses, two-stage update).
// Included at the end of oops/assimilation/AugmentedLocalEnsembleSolver.h.

#include <algorithm>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "oops/assimilation/AugmentedLocalEnsembleSolver.h"

namespace oops {

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::setupLpf(const eckit::Configuration & lpfConf,
                                                        const bool crossValidation) {
  if (crossValidation) throw eckit::BadValue("lpf: cross validation is not supported", Here());
  lpf_ = std::make_unique<lpf::Options>(lpfConf, static_cast<Eigen::Index>(nens_));
  Log::info() << "Local particle filter (LNETF transform, adaptive tempering): hybrid alpha "
              << lpf_->alpha << ", target Neff/N " << lpf_->target << ", at most "
              << lpf_->maxSteps << " steps, weights "
              << (lpf_->perLevel ? "per model level (" + lpf_->modelCoordinate + ")"
                                 : std::string("per grid point"))
              << (lpf_->twoStage ? std::string(", two-stage (PF observations first") +
                                   (lpf_->adaptive ? ", adaptive selection)" : ")")
                                 : std::string(", blend of the analyses")) << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfTransform(const LocalObservations & lo,
                                                            Eigen::VectorXd & wa,
                                                            Eigen::MatrixXd & Wa) {
  const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
  const lpf::Result res = lpf::weights(lo.dy, Yb.cast<double>(), lo.invVar, lpf_->target,
                                       lpf_->maxSteps, lpf_->rotations, wa, Wa,
                                       lpf_->limitLast);
  ++lpfPoints_;
  lpfSteps_ += res.steps;
  lpfLeft_ += res.unassimilated;
  if (res.unassimilated > 0.0) ++lpfLimited_;
  lpfMinNeff_ = std::min(lpfMinNeff_, res.minNeff);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfApply(const Eigen::MatrixXd & Xb,
                                                                   const Eigen::VectorXd & wa,
                                                                   const Eigen::MatrixXd & Wa)
                                                                   const {
  const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xb, wa);
  Eigen::MatrixXd Xa = oops::LETKF_updateEnsemblePerturbation(Xb, Wa);
  oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
  oops::ETKF_updateAnalysis(Xa, xa);
  return Xa;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfResetStats() {
  lpfPoints_ = lpfSteps_ = lpfLimited_ = 0;
  lpfMinNeff_ = 1.0;
  lpfLeft_ = 0.0;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfLogStats(const std::string & what) const {
  std::vector<size_t> v{lpfPoints_, lpfSteps_, lpfLimited_};
  for (size_t & x : v) this->geometry_.getComm().allReduceInPlace(x, eckit::mpi::sum());
  double mn = lpfMinNeff_, left = lpfLeft_;
  this->geometry_.getComm().allReduceInPlace(mn, eckit::mpi::min());
  this->geometry_.getComm().allReduceInPlace(left, eckit::mpi::sum());
  Log::info() << "lpf " << what << ": " << v[0] << " local PF transforms, "
              << (v[0] > 0 ? static_cast<double>(v[1]) / v[0] : 0.0)
              << " tempering steps on average, smallest Neff/N " << mn << "; " << v[2]
              << " limited by 'max tempering steps' (mean unassimilated likelihood fraction "
              << (v[0] > 0 ? left / v[0] : 0.0) << ")" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfPrepareLevels() {
  // per model level: model levels and the observations' "lpf vertical localizations"
  // coordinates (after prepareLocalObservations)
  if (!lpf_->perLevel) return;
  const size_t nspaces = this->obspaces_.size();
  if (!lpfVertLoc_) {
    // "lpf vertical localizations" of each observer (none: the obs space acts on all levels)
    std::vector<eckit::LocalConfiguration> obsconfs = this->observersconf_.getSubConfigurations();
    ASSERT(obsconfs.size() == nspaces);
    lpfVertUsed_.assign(nspaces, false);
    for (size_t jj = 0; jj < nspaces; ++jj) {
      std::vector<eckit::LocalConfiguration> vl;
      if (obsconfs[jj].has("lpf vertical localizations")) {
        vl = obsconfs[jj].getSubConfigurations("lpf vertical localizations");
      }
      lpfVertUsed_[jj] = !vl.empty();
      obsconfs[jj].set("obs localizations", vl);
      Log::info() << "lpf: obs space " << this->obspaces_[jj].obsname()
                  << (lpfVertUsed_[jj] ? " localized vertically" :
                      " not localized vertically (acts on all levels)") << std::endl;
    }
    if (std::find(lpfVertUsed_.begin(), lpfVertUsed_.end(), true) == lpfVertUsed_.end()) {
      throw eckit::BadValue("lpf: 'vertical localization' needs 'lpf vertical localizations' "
                            "in at least one observer", Here());
    }
    eckit::LocalConfiguration wrap;
    wrap.set("observers", obsconfs);
    lpfVertLoc_ = std::make_unique<ObsLocalizations_>(
                    eckit::LocalConfiguration(wrap, "observers"), this->obspaces_);
  }
  std::string units = (lpf_->modelCoordinate == "height") ? "height" : "logp";
  lpfZlev_ = this->geometry_.verticalCoord(units);
  if (lpfZlev_.empty()) throw eckit::BadValue("lpf: the geometry has no vertical levels", Here());
  if (lpf_->modelCoordinate == "pressure") {
    for (double & z : lpfZlev_) z = std::exp(z);
  }
  lpfLowest_ = 0;
  for (size_t k = 1; k < lpfZlev_.size(); ++k) {
    const bool lower = (lpf_->modelCoordinate == "height") ? lpfZlev_[k] < lpfZlev_[lpfLowest_]
                                                           : lpfZlev_[k] > lpfZlev_[lpfLowest_];
    if (lower) lpfLowest_ = k;
  }
  const double nan = std::numeric_limits<double>::quiet_NaN();
  lpfVobs_.assign(nspaces, std::vector<double>());
  for (size_t jj = 0; jj < nspaces; ++jj) {
    lpfVobs_[jj].assign(this->ombSerial_[jj].size(), nan);
    if (!lpfVertUsed_[jj]) continue;
    for (size_t n = 0; n < lpfVobs_[jj].size(); ++n) {
      double v;
      if (lpfVertLoc_->verticalCoordinate(jj, n, v)) lpfVobs_[jj][n] = v;
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
LocalObservations AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfLocal(
    const GeometryIterator_ & i, const std::vector<std::vector<char>> * pf) {
  // local observations of "obs localizations" (factor 0 of the dense form: not local),
  // restricted to the PF observations \p pf (if given), local observation selection
  std::vector<std::vector<size_t>> idx;
  std::vector<std::vector<double>> rho;
  this->localObservations(i, this->obsloc(), nullptr, idx, rho);
  for (size_t jj = 0; jj < idx.size(); ++jj) {
    size_t k = 0;
    for (size_t n = 0; n < idx[jj].size(); ++n) {
      if (rho[jj][n] > 0.0 && (pf == nullptr || (*pf)[jj][idx[jj][n]])) {
        idx[jj][k] = idx[jj][n];
        rho[jj][k++] = rho[jj][n];
      }
    }
    idx[jj].resize(k);
    rho[jj].resize(k);
  }
  LocalObservations lo = this->gatherLocal(idx, rho);
  std::vector<size_t> keep;
  this->selectLocal(lo, keep, false);
  return lo;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfLevelRows(
    const IncrementSet_ & bkg, const GeometryIterator_ & i,
    std::vector<std::vector<Eigen::Index>> & levelRows) const {
  // rows of the column: variable by variable, levels within; a variable with one level goes
  // with the lowest model level, one with nlev+1 (interfaces) with the level below
  const size_t nlev = lpfZlev_.size();
  const LocalIncrement gp = bkg(0, 0).getLocal(i);
  const std::vector<int> & lens = gp.getVarLens();
  std::vector<size_t> rowLevel;
  bool allSingle = true;
  for (const int L : lens) {
    const size_t len = static_cast<size_t>(L);
    if (len != 1) allSingle = false;
    for (size_t k = 0; k < len; ++k) {
      if (len == nlev) {
        rowLevel.push_back(k);
      } else if (len == 1) {
        rowLevel.push_back(lpfLowest_);
      } else if (len == nlev + 1) {
        rowLevel.push_back(std::min(k, nlev - 1));
      } else {
        throw eckit::BadValue("lpf: per level weights: a variable has " +
                              std::to_string(len) + " levels, the geometry " +
                              std::to_string(nlev), Here());
      }
    }
  }
  if (allSingle && nlev > 1) {
    throw eckit::BadValue("lpf: 'vertical localization' (weights per model level) needs "
                          "whole columns (geometry iterator dimension 2); with a 3D "
                          "iterator use 'obs localizations' with a vertical localization "
                          "instead", Here());
  }
  ASSERT(rowLevel.size() == gp.getVals().size());
  levelRows.assign(nlev, std::vector<Eigen::Index>());
  for (size_t r = 0; r < rowLevel.size(); ++r) {
    levelRows[rowLevel[r]].push_back(static_cast<Eigen::Index>(r));
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfPointTransforms(
    const LocalObservations & lo, const std::vector<std::vector<Eigen::Index>> & levelRows,
    std::vector<int> & tr, std::vector<Eigen::VectorXd> & was,
    std::vector<Eigen::MatrixXd> & Was) {
  // one transform for the grid point (tr[0]), or one per model level (tr[lev]; levels whose
  // vertical factors equal the previous level's share its transform); -1: none
  const size_t nspaces = this->obspaces_.size();
  const size_t nlev = lpfZlev_.size();
  tr.assign(lpf_->perLevel ? nlev : 1, -1);
  was.clear();
  Was.clear();
  if (lo.size() == 0) return;
  if (!lpf_->perLevel) {
    was.emplace_back();
    Was.emplace_back();
    lpfTransform(lo, was[0], Was[0]);
    tr[0] = 0;
    return;
  }
  Eigen::VectorXd f(lo.size()), fprev;
  std::vector<size_t> keep;
  int prev = -1;
  for (size_t lev = 0; lev < nlev; ++lev) {
    if (levelRows[lev].empty()) continue;
    size_t c = 0;
    for (size_t jj = 0; jj < nspaces; ++jj) {
      for (const size_t n : lo.idx[jj]) {
        f[c++] = lpfVertUsed_[jj] ? lpfVertLoc_->computeLocalization(
                   eckit::geometry::Point3(0.0, 0.0, lpfZlev_[lev]),
                   eckit::geometry::Point3(0.0, 0.0, lpfVobs_[jj][n]), jj) : 1.0;
      }
    }
    if (fprev.size() == f.size() && f == fprev) {
      tr[lev] = prev;
      continue;
    }
    fprev = f;
    keep.clear();
    for (size_t k = 0; k < lo.size(); ++k) {
      if (f[k] > 0.0) keep.push_back(k);
    }
    prev = -1;
    if (!keep.empty()) {
      LocalObservations lol = lo;
      lol.invVar = lo.invVar.cwiseProduct(f);
      lol.subset(keep);
      was.emplace_back();
      Was.emplace_back();
      lpfTransform(lol, was.back(), Was.back());
      prev = static_cast<int>(was.size()) - 1;
    }
    tr[lev] = prev;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfBlendUpdate(const IncrementSet_ & bkg_pert,
                                                              IncrementSet_ & ana_pert) {
  util::Timer timer(classname(), "lpfBlendUpdate");
  ASSERT(lpf_);
  const double alpha = lpf_->alpha;
  this->prepareLocalObservations();
  lpfResetStats();
  lpfPrepareLevels();
  const size_t nlev = lpfZlev_.size();

  std::vector<std::vector<Eigen::Index>> levelRows;
  std::vector<int> tr;
  std::vector<Eigen::VectorXd> was;
  std::vector<Eigen::MatrixXd> Was;
  for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
    const LocalObservations lo = lpfLocal(i, nullptr);
    if (lpf_->perLevel) lpfLevelRows(bkg_pert, i, levelRows);
    lpfPointTransforms(lo, levelRows, tr, was, Was);
    for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
      Eigen::MatrixXd Xb;
      bkg_pert.packEigen(Xb, i, itime);
      Eigen::MatrixXd Xa = Xb;   // no local observations: the background
      if (!lpf_->perLevel) {
        if (tr[0] >= 0) Xa = lpfApply(Xb, was[tr[0]], Was[tr[0]]);
      } else {
        for (size_t lev = 0; lev < nlev; ++lev) {
          if (tr[lev] < 0) continue;
          const std::vector<Eigen::Index> & rows = levelRows[lev];
          Eigen::MatrixXd Xbl(rows.size(), Xb.cols());
          for (size_t r = 0; r < rows.size(); ++r) Xbl.row(r) = Xb.row(rows[r]);
          const Eigen::MatrixXd Xal = lpfApply(Xbl, was[tr[lev]], Was[tr[lev]]);
          for (size_t r = 0; r < rows.size(); ++r) Xa.row(rows[r]) = Xal.row(r);
        }
      }
      if (alpha < 1.0) {
        Eigen::MatrixXd Xh;
        ana_pert.packEigen(Xh, i, itime);
        ASSERT(Xh.rows() == Xa.rows() && Xh.cols() == Xa.cols());
        Xa = alpha * Xa + (1.0 - alpha) * Xh;
      }
      ana_pert.setEigen(Xa, i, itime);
    }
  }
  lpfLogStats("blend (alpha " + std::to_string(alpha) + ")");
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
size_t AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfSelectObservations(
    std::vector<std::vector<char>> & pf) const {
  // PF observations: the assimilated observations of the "two-stage.obs spaces" (all obs
  // spaces if not given); with "selection: adaptive" only those whose prior ensemble is
  // non-Gaussian: at least "min fraction at minimum" of the members tied at the ensemble
  // minimum (a point mass, e.g. reflectivity of members without precipitation), or
  // |skewness| >= "skewness". Shift invariant: from the H(x) perturbations alone.
  const size_t ns = this->obspaces_.size();
  const double miss = util::missingValue<double>();
  for (const std::string & name : lpf_->pfSpaces) {
    size_t jj = 0;
    while (jj < ns && this->obspaces_[jj].obsname() != name) ++jj;
    if (jj == ns) throw eckit::BadValue("lpf two-stage: no obs space named " + name, Here());
  }
  const Eigen::MatrixXf & Y = this->Yb_->data();
  const double nm = static_cast<double>(Y.rows());
  pf.assign(ns, std::vector<char>());
  std::vector<size_t> cand(ns, 0), sel(ns, 0);
  for (size_t jj = 0; jj < ns; ++jj) {
    pf[jj].assign(this->ombSerial_[jj].size(), 0);
    const std::string & name = this->obspaces_[jj].obsname();
    if (!lpf_->pfSpaces.empty() &&
        std::find(lpf_->pfSpaces.begin(), lpf_->pfSpaces.end(), name) == lpf_->pfSpaces.end()) {
      continue;
    }
    const size_t off = this->Yb_->serialOffset(jj);
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (this->ivarSerial_[jj][n] == miss || this->ombSerial_[jj][n] == miss) continue;
      ++cand[jj];
      bool use = true;
      if (lpf_->adaptive) {
        const Eigen::VectorXd y = Y.col(off + n).template cast<double>();
        const double mn = y.minCoeff(), mx = y.maxCoeff();
        if (!(mx > mn)) {
          use = false;   // no spread: nothing for either filter
        } else {
          const double tol = 1.0e-6 * (mx - mn);
          const double atMin = (y.array() <= mn + tol).count() / nm;
          const Eigen::ArrayXd c = y.array() - y.mean();
          const double m2 = c.square().mean(), m3 = c.cube().mean();
          const double skew = m3 / std::pow(m2, 1.5);
          use = atMin >= lpf_->minFractionAtMinimum || std::abs(skew) >= lpf_->skewness;
        }
      }
      if (use) {
        pf[jj][n] = 1;
        ++sel[jj];
      }
    }
  }
  size_t total = 0;
  for (size_t jj = 0; jj < ns; ++jj) {
    this->geometry_.getComm().allReduceInPlace(cand[jj], eckit::mpi::sum());
    this->geometry_.getComm().allReduceInPlace(sel[jj], eckit::mpi::sum());
    total += sel[jj];
    if (cand[jj] > 0) {
      Log::info() << "lpf two-stage: obs space " << this->obspaces_[jj].obsname() << ": "
                  << sel[jj] << " of " << cand[jj] << " observations to the particle filter"
                  << (lpf_->adaptive ? " (non-Gaussian prior)" : "")
                  << " (summed over tasks, halo copies included)" << std::endl;
    }
  }
  return total;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfObsSpaceStage(
    const std::vector<std::vector<char>> & pf, DeparturesEnsemble_ & Yb2,
    DeparturesEnsemble_ * HZ2, std::vector<std::unique_ptr<DeparturesEnsemble_>> & HZband2,
    std::vector<std::vector<double>> & omb2) {
  // The priors of the other observations after the PF stage: at the location of each such
  // observation o, the PF transform (w_o, T_o) of the PF observations around it (pairs
  // localized as in the sequential solvers: "obs localizations" of the PF observation's obs
  // space, times its "lpf vertical localizations" with weights per level), applied as to the
  // members: Y' = T^T Y (members, modulated and band columns of each modulation index),
  // d' = d - Y^T w. Exact for an H linear over the ensemble; one transform per distinct
  // (location, vertical coordinates).
  util::Timer timer(classname(), "lpfObsSpaceStage");
  typedef GeometryIterator<OBS> ObservationIterator_;
  const size_t ns = this->obspaces_.size();
  const double miss = util::missingValue<double>();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const Eigen::Index nm = static_cast<Eigen::Index>(nens_);

  // (lon, lat, vertical coordinate of "obs localizations") of every serial observation, and
  // its "lpf vertical localizations" coordinate (per level only)
  std::vector<std::vector<eckit::geometry::Point3>> where(ns);
  for (size_t jj = 0; jj < ns; ++jj) {
    const size_t size = this->ombSerial_[jj].size();
    size_t nlocs = 0;
    for (ObservationIterator_ it = this->obspaces_[jj].begin();
         it != this->obspaces_[jj].end(); ++it) ++nlocs;
    if (nlocs == 0) continue;
    if (size % nlocs != 0) {
      throw eckit::BadValue("lpf two-stage: departures of " + this->obspaces_[jj].obsname() +
                            " are not a multiple of its locations", Here());
    }
    const size_t nv = size / nlocs;
    where[jj].reserve(size);
    size_t jloc = 0;
    for (ObservationIterator_ it = this->obspaces_[jj].begin();
         it != this->obspaces_[jj].end(); ++it, ++jloc) {
      const eckit::geometry::Point3 loc = *it;
      for (size_t v = 0; v < nv; ++v) {
        double vc;
        if (!this->obsloc().verticalCoordinate(jj, jloc * nv + v, vc)) vc = nan;
        where[jj].emplace_back(loc[0], loc[1], vc);
      }
    }
  }
  auto vlpf = [&](size_t jj, size_t n) {
    return lpf_->perLevel ? lpfVobs_[jj][n] : nan;
  };

  // PF observations on this task: KD-tree of their positions on the sphere
  struct PfTrait {
    typedef eckit::geometry::Point3 Point;
    typedef size_t Payload;
  };
  typedef eckit::KDTreeMemory<PfTrait> PfTree;
  std::vector<std::pair<size_t, size_t>> pfo;   // (obs space, serial index)
  std::vector<typename PfTree::Value> points;
  for (size_t jj = 0; jj < ns; ++jj) {
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (!pf[jj][n]) continue;
      eckit::geometry::Point3 xyz;
      atlas::util::Earth::convertSphericalToCartesian(
        eckit::geometry::Point2(where[jj][n][0], where[jj][n][1]), xyz);
      points.emplace_back(xyz, pfo.size());
      pfo.emplace_back(jj, n);
    }
  }
  PfTree tree;
  if (!points.empty()) tree.build(points.begin(), points.end());
  const double radius = atlas::util::Earth::radius();
  const double halfAngle = std::min(0.5 * lpf_->cutoff / radius, 1.5707963267948966);
  const double chord = 2.0 * radius * std::sin(halfAngle);   // search radius in 3D
  const Eigen::MatrixXf & Yorig = this->Yb_->data();

  // the other assimilated observations, grouped by (lon, lat, vertical coordinates)
  struct Other {
    double lon, lat, vloc, vlpf;
    size_t jj, n;
  };
  std::vector<Other> others;
  for (size_t jj = 0; jj < ns; ++jj) {
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (pf[jj][n] || this->ivarSerial_[jj][n] == miss || this->ombSerial_[jj][n] == miss) {
        continue;
      }
      others.push_back({where[jj][n][0], where[jj][n][1], where[jj][n][2], vlpf(jj, n), jj, n});
    }
  }
  // NaN-safe ordering and equality of the grouping key
  auto keyLess = [](double a, double b) {
    if (std::isnan(a)) return false;
    if (std::isnan(b)) return true;
    return a < b;
  };
  auto keyEq = [](double a, double b) {return (std::isnan(a) && std::isnan(b)) || a == b;};
  std::sort(others.begin(), others.end(), [&](const Other & a, const Other & b) {
    if (!keyEq(a.lon, b.lon)) return keyLess(a.lon, b.lon);
    if (!keyEq(a.lat, b.lat)) return keyLess(a.lat, b.lat);
    if (!keyEq(a.vloc, b.vloc)) return keyLess(a.vloc, b.vloc);
    return keyLess(a.vlpf, b.vlpf);
  });

  size_t ngroups = 0, nchanged = 0;
  Eigen::VectorXd w;
  Eigen::MatrixXd T;
  for (size_t g0 = 0; g0 < others.size(); ) {
    size_t g1 = g0 + 1;
    const Other & o = others[g0];
    while (g1 < others.size() && keyEq(others[g1].lon, o.lon) && keyEq(others[g1].lat, o.lat) &&
           keyEq(others[g1].vloc, o.vloc) && keyEq(others[g1].vlpf, o.vlpf)) ++g1;
    ++ngroups;
    // PF observations around o and their factors
    std::vector<size_t> q;
    std::vector<double> fq;
    if (!points.empty()) {
      eckit::geometry::Point3 xyz;
      atlas::util::Earth::convertSphericalToCartesian(eckit::geometry::Point2(o.lon, o.lat),
                                                      xyz);
      const auto close = tree.findInSphere(xyz, chord);
      const eckit::geometry::Point3 po(o.lon, o.lat, o.vloc);
      for (const auto & c : close) {
        const size_t k = c.payload();
        const size_t jq = pfo[k].first, nq = pfo[k].second;
        double f = this->obsloc().computeLocalization(
                     po, eckit::geometry::Point3(where[jq][nq][0], where[jq][nq][1],
                                                 where[jq][nq][2]), jq);
        if (f > 0.0 && lpf_->perLevel && lpfVertUsed_[jq]) {
          f *= lpfVertLoc_->computeLocalization(eckit::geometry::Point3(0.0, 0.0, o.vlpf),
                                                eckit::geometry::Point3(0.0, 0.0,
                                                                        lpfVobs_[jq][nq]), jq);
        }
        if (f > 0.0) {
          q.push_back(k);
          fq.push_back(f);
        }
      }
    }
    if (!q.empty()) {
      const Eigen::Index nq = static_cast<Eigen::Index>(q.size());
      Eigen::VectorXd dy(nq), iv(nq);
      Eigen::MatrixXd Ypf(nm, nq);
      for (Eigen::Index k = 0; k < nq; ++k) {
        const size_t jq = pfo[q[k]].first, n = pfo[q[k]].second;
        dy(k) = this->ombSerial_[jq][n];
        iv(k) = this->ivarSerial_[jq][n] * fq[k];
        Ypf.col(k) = Yorig.col(this->Yb_->serialOffset(jq) + n).template cast<double>();
      }
      const lpf::Result res = lpf::weights(dy, Ypf, iv, lpf_->target, lpf_->maxSteps,
                                           lpf_->rotations, w, T, lpf_->limitLast);
      ++lpfPoints_;
      lpfSteps_ += res.steps;
      lpfLeft_ += res.unassimilated;
      if (res.unassimilated > 0.0) ++lpfLimited_;
      lpfMinNeff_ = std::min(lpfMinNeff_, res.minNeff);
      // apply to every observation of the group
      for (size_t g = g0; g < g1; ++g) {
        const size_t jj = others[g].jj, n = others[g].n;
        const size_t col = this->Yb_->serialOffset(jj) + n;
        const Eigen::VectorXd y0 = Yorig.col(col).template cast<double>();
        omb2[jj][n] -= w.dot(y0);
        Yb2.data().col(col) = (T.transpose() * y0).template cast<float>();
        auto modulated = [&](DeparturesEnsemble_ & dst, const DeparturesEnsemble_ & src) {
          const Eigen::Index rows = src.data().rows();
          ASSERT(rows % nm == 0);
          const Eigen::Index nq2 = rows / nm;
          const size_t c2 = src.serialOffset(jj) + n;
          Eigen::VectorXd h(nm);
          for (Eigen::Index ieig = 0; ieig < nq2; ++ieig) {
            for (Eigen::Index iens = 0; iens < nm; ++iens) {
              h(iens) = src.data()(iens * nq2 + ieig, c2);
            }
            const Eigen::VectorXd ht = T.transpose() * h;
            for (Eigen::Index iens = 0; iens < nm; ++iens) {
              dst.data()(iens * nq2 + ieig, c2) = static_cast<float>(ht(iens));
            }
          }
        };
        if (HZ2) modulated(*HZ2, *HZb_);
        for (size_t b = 0; b < HZband2.size(); ++b) modulated(*HZband2[b], *HZband_[b]);
        ++nchanged;
      }
    }
    g0 = g1;
  }
  std::vector<size_t> v{others.size(), ngroups, nchanged};
  for (size_t & x : v) this->geometry_.getComm().allReduceInPlace(x, eckit::mpi::sum());
  Log::info() << "lpf two-stage: priors of " << v[2] << " of " << v[0]
              << " other observations changed by the PF stage (" << v[1]
              << " distinct locations; summed over tasks, halo copies included)" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::lpfTwoStageUpdate(const IncrementSet_ & bkg_pert,
                                                                 IncrementSet_ & ana_pert) {
  // Stage 1: the local particle filter with the PF observations, from the members: at every
  // grid point (or model level) x' = x + X_b w, X' = X_b T (bands: X_b' = X_b T), and the
  // priors of the other observations transformed alike (lpfObsSpaceStage).
  // Stage 2: this solver (LETKF/GETKF, hybrid, SDL) with the other observations on X'.
  // Then the PF mean shift is added and the posterior inflation (rtps, rtpp) is applied
  // relative to the background, as for a single update.
  util::Timer timer(classname(), "lpfTwoStageUpdate");
  ASSERT(lpf_ && lpf_->twoStage);
  if (!this->sparseLoc_) {
    throw eckit::BadValue("lpf two-stage needs 'sparse localization: true'", Here());
  }
  if (this->useNergerRegulation()) {
    throw eckit::NotImplemented("lpf two-stage with Nerger regulation", Here());
  }
  if (pertUpdateBands_) {
    throw eckit::NotImplemented("lpf two-stage with 'scale dependent localization.perturbation "
                                "update: bands'", Here());
  }
  this->checkObsSpaceFinite();
  this->prepareLocalObservations();
  lpfResetStats();
  lpfPrepareLevels();
  std::vector<std::vector<char>> pf;
  if (lpfSelectObservations(pf) == 0) {
    Log::info() << "lpf two-stage: no observation for the particle filter, the solver alone"
                << std::endl;
    ensembleUpdate(bkg_pert, ana_pert);
    return;
  }
  const size_t nlev = lpfZlev_.size();

  // ---- stage 1, model space: X' (mid, bands bandMid) and the mean shifts ----
  IncrementSet_ mid(bkg_pert, true);
  std::vector<std::unique_ptr<IncrementSet_>> bandMid;
  for (const auto & bp : bandPert_) bandMid.push_back(std::make_unique<IncrementSet_>(*bp, true));
  std::vector<std::vector<Eigen::VectorXd>> shift;   // [grid point][time], empty: none
  std::vector<std::vector<Eigen::Index>> levelRows;
  std::vector<int> tr;
  std::vector<Eigen::VectorXd> was;
  std::vector<Eigen::MatrixXd> Was;
  auto transformRows = [&](const Eigen::MatrixXd & X, Eigen::MatrixXd & Xt, Eigen::VectorXd * d) {
    Xt = X;
    if (d) *d = Eigen::VectorXd::Zero(X.rows());
    for (size_t g = 0; g < tr.size(); ++g) {
      if (tr[g] < 0) continue;
      if (!lpf_->perLevel) {
        Xt = X * Was[tr[g]];
        if (d) *d = X * was[tr[g]];
        continue;
      }
      for (const Eigen::Index r : levelRows[g]) {
        Xt.row(r) = X.row(r) * Was[tr[g]];
        if (d) (*d)(r) = X.row(r).dot(was[tr[g]]);
      }
    }
  };
  {
    util::Timer timer2(classname(), "lpfTwoStage model space");
    for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i) {
      shift.emplace_back();
      const LocalObservations lo = lpfLocal(i, &pf);
      if (lo.size() == 0) continue;
      if (lpf_->perLevel) lpfLevelRows(bkg_pert, i, levelRows);
      lpfPointTransforms(lo, levelRows, tr, was, Was);
      if (std::count(tr.begin(), tr.end(), -1) == static_cast<std::ptrdiff_t>(tr.size())) {
        continue;
      }
      for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
        Eigen::MatrixXd Xb, Xt;
        Eigen::VectorXd d;
        bkg_pert.packEigen(Xb, i, itime);
        transformRows(Xb, Xt, &d);
        mid.setEigen(Xt, i, itime);
        shift.back().push_back(d);
        for (size_t b = 0; b < bandPert_.size(); ++b) {
          Eigen::MatrixXd Xg, Xgt;
          bandPert_[b]->packEigen(Xg, i, itime);
          transformRows(Xg, Xgt, nullptr);
          bandMid[b]->setEigen(Xgt, i, itime);
        }
      }
    }
  }
  lpfLogStats("two-stage, model space");

  // ---- stage 1, observation space: priors of the other observations ----
  lpfResetStats();
  auto Yb2 = std::make_unique<DeparturesEnsemble_>(*this->Yb_);
  std::unique_ptr<DeparturesEnsemble_> HZ2;
  if (HZb_) HZ2 = std::make_unique<DeparturesEnsemble_>(*HZb_);
  std::vector<std::unique_ptr<DeparturesEnsemble_>> HZband2;
  for (const auto & h : HZband_) HZband2.push_back(std::make_unique<DeparturesEnsemble_>(*h));
  std::vector<std::vector<double>> omb2 = this->ombSerial_;
  lpfObsSpaceStage(pf, *Yb2, HZ2.get(), HZband2, omb2);
  lpfLogStats("two-stage, observation priors");

  // ---- stage 2: the solver with the other observations on X' ----
  const double miss = util::missingValue<double>();
  std::vector<std::vector<double>> iv2 = this->ivarSerial_;
  for (size_t jj = 0; jj < pf.size(); ++jj) {
    for (size_t n = 0; n < pf[jj].size(); ++n) {
      if (pf[jj][n]) iv2[jj][n] = miss;   // assimilated in stage 1
    }
  }
  Departures_ ombSave(this->omb_);
  auto ivSave = std::make_unique<Departures_>(*this->invVarR_);
  for (size_t jj = 0; jj < pf.size(); ++jj) {
    size_t k = 0;
    this->omb_[jj].deserialize(omb2[jj], k);
    k = 0;
    (*this->invVarR_)[jj].deserialize(iv2[jj], k);
  }
  std::swap(this->Yb_, Yb2);
  std::swap(HZb_, HZ2);
  std::swap(HZband_, HZband2);
  std::swap(bandPert_, bandMid);
  const eckit::LocalConfiguration inflSave = this->inflopt_;
  this->inflopt_.set("rtps", 0.0);
  this->inflopt_.set("rtpp", 0.0);
  auto restore = [&]() {
    this->inflopt_ = inflSave;
    std::swap(bandPert_, bandMid);
    std::swap(HZband_, HZband2);
    std::swap(HZb_, HZ2);
    std::swap(this->Yb_, Yb2);
    this->invVarR_ = std::move(ivSave);
    this->omb_ = ombSave;
  };
  try {
    ensembleUpdate(mid, ana_pert);
  } catch (...) {
    restore();
    throw;
  }
  restore();

  // ---- PF mean shift; posterior inflation relative to the background ----
  size_t ip = 0;
  for (GeometryIterator_ i = this->geometry_.begin(); i != this->geometry_.end(); ++i, ++ip) {
    for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
      Eigen::MatrixXd Xa, Xb;
      ana_pert.packEigen(Xa, i, itime);
      if (!shift[ip].empty()) Xa.colwise() += shift[ip][itime];
      const Eigen::VectorXd xa = Xa.rowwise().mean();
      Xa.colwise() -= xa;
      bkg_pert.packEigen(Xb, i, itime);
      oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
      oops::ETKF_updateAnalysis(Xa, xa);
      ana_pert.setEigen(Xa, i, itime);
    }
  }
  ASSERT(ip == shift.size());
}

// -----------------------------------------------------------------------------

}  // namespace oops

#endif  // OOPS_ASSIMILATION_AUGMENTED_PARTICLEFILTER_H_
