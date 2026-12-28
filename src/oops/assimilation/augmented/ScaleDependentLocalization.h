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

#include "atlas/array.h"
#include "atlas/field.h"
#include "oops/assimilation/AugmentedLocalEnsembleSolver.h"
#include "oops/generic/Diffusion.h"
#include "oops/util/FieldSetOperations.h"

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
      if (static_cast<int>(bc.has("members")) + static_cast<int>(bc.has("perturbations")) +
          static_cast<int>(bc.has("filter")) != 1) {
        throw eckit::BadValue("scale dependent localization: band `" + name + "` needs exactly "
                              "one of `members` (filtered states), `perturbations` or `filter` "
                              "(filtered online from the members)", Here());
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
    // Online filtering ("filter"): every band is low-pass filtered from the member anomalies
    // with the explicit diffusion of oops::Diffusion (Gaussian of std L_b, mass conserving,
    // constants unchanged), the bands from the largest scales down: x_b = S_b x - S_{b-1} x, so
    // x = sum_b x_b + x_res with x_res = x - S_{B-1} x (per variable, over the bands that hold it)
    size_t nfilt = 0;
    for (const eckit::LocalConfiguration & bc : bandConfs_) nfilt += bc.has("filter");
    if (nfilt > 0) {
      if (nfilt != bandConfs_.size()) {
        throw eckit::BadValue("scale dependent localization: either all bands have a `filter` "
                              "or none", Here());
      }
      std::shared_ptr<Diffusion::DerivedGeom> dgeom;
      for (size_t b = 0; b < bandConfs_.size(); ++b) {
        const eckit::LocalConfiguration fc = bandConfs_[b].getSubConfiguration("filter");
        const std::string method = fc.getString("method", "diffusion");
        if (method != "diffusion") {
          throw eckit::BadValue("scale dependent localization: band `" + bandNames_[b] +
                                "` filter method must be diffusion", Here());
        }
        const double scale = fc.getDouble("horizontal length scale");
        if (!(scale > 0.0)) {
          throw eckit::BadValue("scale dependent localization: band `" + bandNames_[b] +
                                "` filter.horizontal length scale must be positive", Here());
        }
        if (b > 0 && !(scale < bandFilterScale_.back())) {
          throw eckit::BadValue("scale dependent localization: the filter scales must decrease "
                                "from band to band (largest scales first)", Here());
        }
        bandFilterScale_.push_back(scale);
        if (!dgeom) dgeom = Diffusion::calculateDerivedGeom(this->geometry_.generic());
        bandFilter_.push_back(std::make_unique<Diffusion>(this->geometry_.generic(), dgeom));
        const atlas::FunctionSpace & fsp = this->geometry_.generic().functionSpace();
        atlas::Field hz = fsp.createField<double>(atlas::option::name("hzScales") |
                                                  atlas::option::levels(1));
        atlas::array::make_view<double, 2>(hz).assign(scale);
        atlas::FieldSet params;
        params.add(hz);
        bandFilter_.back()->setParameters(params);
        Log::info() << "Scale dependent localization: band " << bandNames_[b]
                    << " filtered online, diffusion low-pass of Gaussian std " << scale
                    << " m (minus the next larger band)" << std::endl;
      }
      bandsFiltered_ = true;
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readBands(const StateSet_ & ens_xx) {
  util::Timer timer(classname(), "readBands");
  bandPert_.clear();
  if (bandsFiltered_) {
    filterBands(ens_xx);
    return;
  }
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
void AugmentedLocalEnsembleSolver<MODEL, OBS>::filterBands(const StateSet_ & ens_xx) {
  util::Timer timer(classname(), "filterBands");
  const size_t nb = bandConfs_.size();
  const eckit::mpi::Comm & comm = this->geometry_.getComm();
  // band variables and their union
  std::vector<Variables> bvars;
  Variables uvars;
  for (size_t b = 0; b < nb; ++b) {
    bvars.push_back(incrementSubset(bandConfs_[b], "variables",
                                    "scale dependent localization: band " + bandNames_[b]));
    uvars += bvars.back();
  }
  // member anomalies about the ensemble mean
  if (ens_xx.ens_size() != nens_) {
    throw eckit::BadValue("scale dependent localization filter: the background ensemble has " +
                          std::to_string(ens_xx.ens_size()) + " members on this task, not " +
                          std::to_string(nens_), Here());
  }
  std::vector<int> members(nens_);
  std::iota(members.begin(), members.end(), 0);
  const IncrementSet_ X(ens_xx, ens_xx.ens_mean(), uvars, members);
  const size_t ntimes = X.time_size();

  // low-pass of every band, S_b x
  std::vector<std::unique_ptr<IncrementSet_>> lp;
  for (size_t b = 0; b < nb; ++b) {
    lp.push_back(std::make_unique<IncrementSet_>(X, true));
    for (size_t j = 0; j < nens_; ++j) {
      for (size_t it = 0; it < ntimes; ++it) {
        atlas::FieldSet fs;
        (*lp[b])(it, j).toFieldSet(fs);
        bandFilter_[b]->multiply(fs, Diffusion::Mode::HorizontalOnly);
        (*lp[b])(it, j).fromFieldSet(fs);
      }
    }
  }

  // x_b = S_b x - S_p x, p the previous band holding the variable; spread fractions
  std::vector<std::vector<double>> frac(nb, std::vector<double>(uvars.size(), 0.0));
  std::vector<double> total(uvars.size(), 0.0);
  for (size_t b = 0; b < nb; ++b) {
    auto band = std::make_unique<IncrementSet_>(this->geometry_, bvars[b], X.times(),
                                                X.commTime(), members);
    for (size_t j = 0; j < nens_; ++j) {
      for (size_t it = 0; it < ntimes; ++it) {
        atlas::FieldSet fb, fl;
        (*band)(it, j).toFieldSet(fb);
        (*lp[b])(it, j).toFieldSet(fl);
        std::vector<atlas::FieldSet> fprev(b);
        for (size_t iv = 0; iv < bvars[b].size(); ++iv) {
          const std::string & v = bvars[b][iv].name();
          auto vb = atlas::array::make_view<double, 2>(fb.field(v));
          const auto vl = atlas::array::make_view<const double, 2>(fl.field(v));
          for (atlas::idx_t n = 0; n < vb.shape(0); ++n) {
            for (atlas::idx_t l = 0; l < vb.shape(1); ++l) vb(n, l) = vl(n, l);
          }
          for (size_t p = b; p-- > 0;) {
            if (!bvars[p].has(v)) continue;
            if (fprev[p].empty()) (*lp[p])(it, j).toFieldSet(fprev[p]);
            const auto vp = atlas::array::make_view<const double, 2>(fprev[p].field(v));
            for (atlas::idx_t n = 0; n < vb.shape(0); ++n) {
              for (atlas::idx_t l = 0; l < vb.shape(1); ++l) vb(n, l) -= vp(n, l);
            }
            break;
          }
          const size_t iu = uvars.find(v);
          frac[b][iu] += util::dotProductFields(fb.field(v), fb.field(v), comm);
        }
        (*band)(it, j).fromFieldSet(fb);
      }
    }
    bandPert_.push_back(onIncrementVariables(*band, bvars[b]));
  }
  for (size_t j = 0; j < nens_; ++j) {
    for (size_t it = 0; it < ntimes; ++it) {
      atlas::FieldSet fx;
      X(it, j).toFieldSet(fx);
      for (size_t iu = 0; iu < uvars.size(); ++iu) {
        total[iu] += util::dotProductFields(fx.field(uvars[iu].name()),
                                            fx.field(uvars[iu].name()), comm);
      }
    }
  }
  for (size_t b = 0; b < nb; ++b) {
    Log::info() << "Scale dependent localization: band " << bandNames_[b]
                << " filtered (Gaussian std " << bandFilterScale_[b]
                << " m), fraction of the ensemble variance:";
    for (size_t iu = 0; iu < uvars.size(); ++iu) {
      if (!bvars[b].has(uvars[iu].name())) continue;
      Log::info() << " " << uvars[iu].name() << " "
                  << (total[iu] > 0.0 ? frac[b][iu] / total[iu] : 0.0);
    }
    Log::info() << std::endl;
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
