/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_AUGMENTED_SCALEDEPENDENTLOCALIZATION_H_
#define OOPS_ASSIMILATION_AUGMENTED_SCALEDEPENDENTLOCALIZATION_H_

// Member definitions of AugmentedLocalEnsembleSolver: scale-dependent
// localization (bands).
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::setupScaleBands(
    const eckit::Configuration & localEnsConfig, bool fortranETKF, bool crossValidation) {
  if (localEnsConfig.has("scale dependent localization")) {
    const eckit::LocalConfiguration sc = localEnsConfig.getSubConfiguration(
                                           "scale dependent localization");
    if (hybrid_) {
      throw eckit::NotImplemented("scale dependent localization together with hybrid", Here());
    }
    requireExtensionSupport("local ensemble DA.scale dependent localization", fortranETKF,
                            crossValidation);
    if (this->useNergerRegulation()) {
      throw eckit::NotImplemented("scale dependent localization with Nerger regulation", Here());
    }
    sdlMethod_ = sc.getString("localization method", "Z");
    if (sdlMethod_ != "Z" && sdlMethod_ != "R") {
      throw eckit::BadValue("scale dependent localization.localization method must be Z or R",
                            Here());
    }
    bandConfs_ = sc.getSubConfigurations("bands");
    if (bandConfs_.empty()) {
      throw eckit::BadValue("scale dependent localization needs at least one entry in `bands` "
                            "(the residual, smallest scales, is not listed)", Here());
    }
    for (const eckit::LocalConfiguration & bc : bandConfs_) {
      const std::string name = bc.getString("name");
      if (name == "residual" ||
          std::find(bandNames_.begin(), bandNames_.end(), name) != bandNames_.end()) {
        throw eckit::BadValue("scale dependent localization: band name `" + name +
                              "` is reserved or repeated", Here());
      }
      if (bc.has("members") == bc.has("perturbations")) {
        throw eckit::BadValue("scale dependent localization: band `" + name + "` needs exactly "
                              "one of `members` (filtered states) or `perturbations`", Here());
      }
      bandNames_.push_back(name);
      if (vertloc_.identity() && bc.has("vertical localization")) {
        throw eckit::BadValue("scale dependent localization without vertical modulation (LETKF): "
                              "band `" + name + "` cannot "
                              "have a `vertical localization`; put a vertical localization in its "
                              "`band obs localizations`", Here());
      }
      if (bc.has("vertical localization")) {
        bandVertloc_.push_back(std::make_unique<VerticalLocEV_>(
            bc.getSubConfiguration("vertical localization"), this->xbmean_[0], this->incvars_));
      } else {
        bandVertloc_.push_back(nullptr);
      }
      bandNeig_.push_back(bandVertloc_.back() ? bandVertloc_.back()->neig() : neig_);
      if (bandNeig_.back() > neig_) {
        throw eckit::BadValue("scale dependent localization: band `" + name + "` has " +
                              std::to_string(bandNeig_.back()) + " vertical eigenvectors, more "
                              "than the residual's " + std::to_string(neig_) + " (the columns "
                              "are paired by eigenvector; give the band a broader vertical "
                              "localization or keep more eigenvectors for the residual)", Here());
      }
      Log::info() << "Scale dependent localization: band " << name << ", "
                  << bandNeig_.back() << " vertical eigenvectors ("
                  << (bandVertloc_.back() ? "own" : "ensemble's") << " vertical localization)"
                  << std::endl;
    }
    // Perturbation update: "full" (default) Xa = Xb + Xc Wa, then the posterior inflation of
    // "local ensemble DA.inflation"; "bands": Xa_g = X_g + Z_g Wa for every band g (residual
    // included), each with its own posterior inflation (band "inflation", "residual inflation";
    // default the global rtps/rtpp), then Xa = sum_g Xa_g. Without inflation both are identical
    // (the update is linear in the bands); RTPS per band is not.
    const std::string pupd = sc.getString("perturbation update", "full");
    if (pupd != "full" && pupd != "bands") {
      throw eckit::BadValue("scale dependent localization.perturbation update must be full or "
                            "bands", Here());
    }
    pertUpdateBands_ = (pupd == "bands");
    auto posteriorOnly = [this](const eckit::LocalConfiguration & c) {
      eckit::LocalConfiguration out;
      out.set("rtps", c.getDouble("rtps", this->inflopt_.getDouble("rtps", 0.0)));
      out.set("rtpp", c.getDouble("rtpp", this->inflopt_.getDouble("rtpp", 0.0)));
      if (c.has("mult")) {
        throw eckit::BadValue("scale dependent localization: per-band inflation takes rtps and "
                              "rtpp only (mult is global, local ensemble DA.inflation.mult)",
                              Here());
      }
      return out;
    };
    for (size_t b = 0; b < bandConfs_.size(); ++b) {
      bandInfl_.push_back(posteriorOnly(bandConfs_[b].getSubConfiguration("inflation")));
      if (pertUpdateBands_) {
        Log::info() << "Scale dependent localization: band " << bandNames_[b]
                    << " posterior inflation rtps = " << bandInfl_[b].getDouble("rtps")
                    << ", rtpp = " << bandInfl_[b].getDouble("rtpp") << std::endl;
      }
    }
    residInfl_ = posteriorOnly(sc.getSubConfiguration("residual inflation"));
    if (pertUpdateBands_) {
      Log::info() << "Scale dependent localization: members updated band by "
                  << "band; residual posterior inflation rtps = " << residInfl_.getDouble("rtps")
                  << ", rtpp = " << residInfl_.getDouble("rtpp") << std::endl;
    } else if (sc.has("residual inflation")) {
      throw eckit::BadValue("scale dependent localization: `residual inflation` needs "
                            "`perturbation update: bands`", Here());
    }
    for (const eckit::LocalConfiguration & bc : bandConfs_) {
      if (!pertUpdateBands_ && bc.has("inflation")) {
        throw eckit::BadValue("scale dependent localization: band `inflation` needs "
                              "`perturbation update: bands`", Here());
      }
    }
    Log::info() << "Scale dependent localization: residual band, " << neig_
                << " vertical eigenvectors; method " << sdlMethod_ << "; " << nanal_
                << " summed columns" << std::endl;
    sdl_ = true;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readBands() {
  util::Timer timer(classname(), "readBands");
  bandPert_.clear();
  for (size_t b = 0; b < bandConfs_.size(); ++b) {
    const eckit::LocalConfiguration & bc = bandConfs_[b];
    const std::string what = "scale dependent localization: band " + bandNames_[b];
    // band variables (default: all increment variables); the others are zero in the band, i.e.
    // entirely in the residual (e.g. hydrometeors, reflectivity)
    const Variables bvars = incrementSubset(bc, "variables", what);
    // filtered members (member j matching background member j) or filtered perturbations
    const std::unique_ptr<IncrementSet_> pin = readAnomalies(bc, "members", "perturbations",
                                                             bvars, what);
    if (pin->ens_size() != nens_) {
      throw eckit::BadValue(what + " has " + std::to_string(pin->ens_size()) + " members, the "
                            "ensemble " + std::to_string(nens_), Here());
    }
    // full increment layout (needed for the modulation and the residual)
    bandPert_.push_back(onIncrementVariables(*pin, bvars));
    Log::info() << "Scale dependent localization: band " << bandNames_[b]
                << " read for " << bvars << std::endl;
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERVE>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::observeBands(size_t iteration, size_t iens,
                                                  Increment4D_ & dx, const Observations_ & yref,
                                                  OBSERVE observe) {
  const std::vector<util::DateTime> times = this->xbmean_.times();
  Departures_ tmpDep(this->obspaces_);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    Increment4D_ db(this->geometry_, this->incvars_, times);
    for (size_t it = 0; it < times.size(); ++it) db[it] = (*bandPert_[b])(it, iens);
    std::vector<int> evMembers(bandNeig_[b]);
    std::iota(evMembers.begin(), evMembers.end(), 0);
    IncrementSet_ Zb(this->geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
    bandVertLoc(b).modulateIncrement(db, Zb);
    for (size_t ieig = 0; ieig < bandNeig_[b]; ++ieig) {
      Increment4D_ z(this->geometry_, this->incvars_, times);
      for (size_t it = 0; it < times.size(); ++it) z[it] = Zb(it, ieig);
      observe(z, tmpDep);
      this->updateAssimilatedMask(tmpDep);
      HZband_[b]->setData(iens * bandNeig_[b] + ieig, tmpDep);
      if (saveModulatedHofX_) {
        Observations_ tmpObs(yref);
        tmpObs += tmpDep;
        tmpObs.save("hofxmb" + std::to_string(iteration) + "_" + std::to_string(b+1) + "_" +
                    std::to_string(ieig+1) + "_" + std::to_string(iens+1));
      }
    }
    // the residual (smallest scales) is what the bands leave
    for (size_t it = 0; it < times.size(); ++it) dx[it] -= db[it];
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readBandHofX(
    size_t iteration, const Observations_ & yref) {
  util::Timer timer(classname(), "readBandHofX");
  Observations_ ytmp(yref);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < bandNeig_[b]; ++ieig) {
        ytmp.read("hofxmb" + std::to_string(iteration) + "_" + std::to_string(b+1) + "_" +
                  std::to_string(ieig+1) + "_" + std::to_string(iens+1));
        Departures_ tmpDep = ytmp - yref;
        this->updateAssimilatedMask(tmpDep);
        HZband_[b]->setData(iens * bandNeig_[b] + ieig, tmpDep);
      }
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd AugmentedLocalEnsembleSolver<MODEL, OBS>::sdlLocalColumns(const IncrementSet_ & bkg,
                                                                const GeometryIterator_ & i,
                                                                size_t itime) const {
  // z_jk = E_k o x_res,j + sum_b E_bk o x_bj  with x_res = x - sum_b x_b
  //      = E_k o x_j + sum_b (E_bk - E_k) o x_bj,
  // so only bands with their own vertical localization change the plain modulated columns
  Eigen::MatrixXd Xc = vertloc_.modulateIncrement(bkg, i, itime);
  for (size_t b = 0; b < bandPert_.size(); ++b) {
    if (!bandVertloc_[b]) continue;
    const size_t nb = bandNeig_[b];
    const Eigen::MatrixXd Zm = vertloc_.modulateIncrement(*bandPert_[b], i, itime);
    const Eigen::MatrixXd Zb = bandVertloc_[b]->modulateIncrement(*bandPert_[b], i, itime);
    ASSERT(Zm.rows() == Xc.rows() && Zb.rows() == Xc.rows());
    Xc -= Zm;
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < nb; ++ieig) {
        Xc.col(iens * neig_ + ieig) += Zb.col(iens * nb + ieig);
      }
    }
  }
  return Xc;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::sdlUpdate(const IncrementSet_ & bkg_pert,
                                               IncrementSet_ & ana_pert,
                                               const GeometryIterator_ & i) {
  const size_t nb = bandPert_.size();
  // local observations: the union of the localizations of the residual (g = 0, "obs
  // localizations") and of the bands (g = b + 1); weights a[g]; R localized for the method
  std::vector<const ObsLocalizations_ *> locs{&this->obsloc()};
  std::vector<const std::vector<bool> *> used{nullptr};
  for (size_t b = 0; b < nb; ++b) {
    locs.push_back(bandObsloc_[b].get());
    used.push_back(&bandUsed_[b]);
  }
  std::vector<Eigen::RowVectorXf> a;
  const LocalObservations lo = localGroups(i, locs, used, sdlMethod_, a);
  if (lo.size() == 0) {
    this->copyLocalIncrement(bkg_pert, i, ana_pert);
    return;
  }
  const std::vector<std::vector<size_t>> & idx = lo.idx;

  // summed obs-space columns  y_jk = a_res o H(E_k o x_res,j) + sum_b a_b o H(E_bk o x_bj)
  const Eigen::MatrixXf HZres = this->HZb_->packEigen(idx);
  Eigen::MatrixXf Yc = (HZres.array().rowwise() * a[0].array()).matrix();
  for (size_t b = 0; b < nb; ++b) {
    const Eigen::MatrixXf HZ = HZband_[b]->packEigen(idx);
    const size_t nbe = bandNeig_[b];
    for (size_t iens = 0; iens < nens_; ++iens) {
      for (size_t ieig = 0; ieig < nbe; ++ieig) {
        Yc.row(iens * neig_ + ieig).array() += HZ.row(iens * nbe + ieig).array() *
                                               a[b + 1].array();
      }
    }
  }
  const Eigen::MatrixXf Yb = this->Yb_->packEigen(idx);
  // GETKF/LETKF weights with the summed columns (eigenproblem of size neig*k, as without SDL);
  // with the inflated member update (LETKF) sm = sqrt(mult) also scales the model-space columns
  columnWeights(lo.dy, Yc, Yb, LocalDiagonalR(lo.invVar), wa_);
  const double sm = memberInflation();

  for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
    Eigen::MatrixXd Xb;
    bkg_pert.packEigen(Xb, i, itime);
    if (pertUpdateBands_) {
      // band by band: Xa_g = X_g + Z_g Wa, posterior inflation of band g, Xa = sum_g Xa_g;
      // xa = sum_g Z_g wa (= Xc wa). Residual: X_res = Xb - sum_b X_b,
      // Z_res = E o Xb - sum_b E o X_b.
      const Eigen::MatrixXd Wd = sm * Wa_.cast<double>();
      const Eigen::VectorXd wd = sm * wa_.cast<double>();
      Eigen::MatrixXd Xres = Xb;
      Eigen::MatrixXd Zres = vertloc_.modulateIncrement(bkg_pert, i, itime);
      Eigen::MatrixXd Xa = Eigen::MatrixXd::Zero(Xb.rows(), Xb.cols());
      Eigen::VectorXd xa = Eigen::VectorXd::Zero(Xb.rows());
      for (size_t b = 0; b < bandPert_.size(); ++b) {
        Eigen::MatrixXd Xg;
        bandPert_[b]->packEigen(Xg, i, itime);
        ASSERT(Xg.rows() == Xb.rows() && Xg.cols() == Xb.cols());
        Xres -= Xg;
        Zres -= vertloc_.modulateIncrement(*bandPert_[b], i, itime);
        const size_t nbe = bandNeig_[b];
        const Eigen::MatrixXd Zm = bandVertLoc(b).modulateIncrement(*bandPert_[b], i, itime);
        Eigen::MatrixXd Zg = Eigen::MatrixXd::Zero(Xb.rows(), nanal_);
        for (size_t iens = 0; iens < nens_; ++iens) {
          for (size_t ieig = 0; ieig < nbe; ++ieig) {
            Zg.col(iens * neig_ + ieig) = Zm.col(iens * nbe + ieig);
          }
        }
        xa += Zg * wd;
        Eigen::MatrixXd Xag = oops::GETKF_updateEnsemblePerturbation(sm * Xg, Zg * Wd);
        oops::ETKF_posteriorInflation(Xg, Xag, bandInfl_[b]);
        Xa += Xag;
      }
      xa += Zres * wd;
      Eigen::MatrixXd Xar = oops::GETKF_updateEnsemblePerturbation(sm * Xres, Zres * Wd);
      oops::ETKF_posteriorInflation(Xres, Xar, residInfl_);
      Xa += Xar;
      oops::ETKF_updateAnalysis(Xa, xa);
      ana_pert.setEigen(Xa, i, itime);
      continue;
    }
    const Eigen::MatrixXd Xc = sm * sdlLocalColumns(bkg_pert, i, itime);
    const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xc, wa_.cast<double>());
    Eigen::MatrixXd Xa = oops::GETKF_updateEnsemblePerturbation(sm * Xb,
                                                                Xc * Wa_.cast<double>());
    oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
    oops::ETKF_updateAnalysis(Xa, xa);
    ana_pert.setEigen(Xa, i, itime);
  }
}

// -----------------------------------------------------------------------------

}  // namespace oops

#endif  // OOPS_ASSIMILATION_AUGMENTED_SCALEDEPENDENTLOCALIZATION_H_
