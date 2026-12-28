/*
 * (C) Copyright 2020-2025 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_AUGMENTED_HYBRID_H_
#define OOPS_ASSIMILATION_AUGMENTED_HYBRID_H_

// Member definitions of AugmentedLocalEnsembleSolver: hybrid covariance
// (static perturbations, hybrid weights, two localizations).
// Included at the end of oops/assimilation/AugmentedLocalEnsembleSolver.h.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include "oops/assimilation/AugmentedLocalEnsembleSolver.h"

namespace oops {

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::setupHybrid(
    const eckit::Configuration & localEnsConfig, bool fortranETKF, bool crossValidation) {
  // weight >= 1: the static part is switched off entirely (no static files read, no static
  // H(x), no augmented solve) and the plain LETKF/GETKF is run; "keep static part at weight 1:
  // true"
  // runs the hybrid code path at weight 1 anyway (tests). weight <= 0 is an error.
  bool hybridOff = false;
  if (localEnsConfig.has("hybrid")) {
    const eckit::LocalConfiguration hc = localEnsConfig.getSubConfiguration("hybrid");
    const double w = hc.getDouble("weight", 0.5);
    if (!(w > 0.0)) {
      throw eckit::BadValue("local ensemble DA.hybrid.weight must be > 0 (weight of the ensemble "
                            "covariance; 0 would discard the ensemble)", Here());
    }
    hybridOff = w >= 1.0 && !hc.getBool("keep static part at weight 1", false);
    if (hybridOff) {
      Log::info() << "Hybrid: weight = " << w << " >= 1, static part "
                  << "switched off; running the plain solver" << std::endl;
    }
  }
  if (localEnsConfig.has("hybrid") && !hybridOff) {
    requireExtensionSupport("local ensemble DA.hybrid", fortranETKF, crossValidation);
    hybrid_ = true;
    hybConf_ = localEnsConfig.getSubConfiguration("hybrid");
    modulateStatic_ = hybConf_.getBool("modulate static members", false);
    // optional vertical localization for the static members (e.g. broader and with fewer
    // eigenvectors than the ensemble's); implies modulation of the static members
    if (hybConf_.has("static vertical localization")) {
      modulateStatic_ = true;
      vertlocStatic_ = std::make_unique<VerticalLocEV_>(
          hybConf_.getSubConfiguration("static vertical localization"), this->xbmean_[0],
          this->incvars_);
    }
    if (vertloc_.identity() && modulateStatic_) {
      throw eckit::BadValue("hybrid without vertical modulation (LETKF): no `modulate static "
                            "members` / `static vertical "
                            "localization` (vertical localization is in the obs localizations; "
                            "use `static obs localizations` for the static part)", Here());
    }
    neigStatic_ = vertlocStatic_ ? vertlocStatic_->neig() : neig_;
    if (modulateStatic_) {
      Log::info() << "Hybrid: static members modulated with " << neigStatic_
                  << " vertical eigenvectors ("
                  << (vertlocStatic_ ? "static vertical localization" : "ensemble's") << ")"
                  << std::endl;
    }
    hybWeight_ = std::min(1.0, hybConf_.getDouble("weight", 0.5));
    if (static_cast<int>(hybConf_.has("static members")) +
        static_cast<int>(hybConf_.has("static perturbations")) +
        static_cast<int>(hybConf_.has("static covariance")) != 1) {
      throw eckit::BadValue("local ensemble DA.hybrid needs exactly one of `static members` "
                            "(full states), `static perturbations` (perturbation files) or "
                            "`static covariance` (samples drawn from a covariance model)", Here());
    }
    if (hybConf_.has("static covariance") && !hybConf_.has("static sample size")) {
      throw eckit::BadValue("local ensemble DA.hybrid.static covariance needs `static sample "
                            "size`", Here());
    }
    const std::string pupd = hybConf_.getString("perturbation update", "ensemble");
    if (pupd != "ensemble" && pupd != "hybrid") {
      throw eckit::BadValue("local ensemble DA.hybrid.perturbation update must be `ensemble` or "
                            "`hybrid`", Here());
    }
    pertUpdateHybrid_ = (pupd == "hybrid");
    // Variances for the estimation of f_s and alpha: "members" (default) from the raw member
    // perturbations of both parts, H(x_j) - mean and H(xbmean + x_s) - H(xbmean), independent
    // of the vertical localization; "update" from the columns the update uses (modulated).
    const std::string vbasis = hybConf_.getString("estimation variances", "members");
    if (vbasis != "update" && vbasis != "members") {
      throw eckit::BadValue("local ensemble DA.hybrid.estimation variances must be members or "
                            "update", Here());
    }
    estimateFromMembers_ = (vbasis == "members");
    const bool estimating = hybConf_.getBool("adaptive weight", false) ||
                            hybConf_.getDouble("scaling", 1.0) < 0.0;
    // modulated static members: their raw H(x) costs one more H(x) per static member, only
    // when f_s or alpha is estimated
    rawStaticHofX_ = estimateFromMembers_ && modulateStatic_ && estimating;
    Log::info() << "Hybrid: f_s/alpha estimation variances from the "
                << (estimateFromMembers_ ? "raw members" : "update columns")
                << (rawStaticHofX_ ? " (raw static H(x) computed)" : "") << std::endl;
    // Separate observation localization for the static part ("static obs localizations" in
    // each observer; default: the same as "obs localizations"):
    //  Z: attenuation of the obs-space perturbations by each part's weights (Kotsuki et al.
    //     2022), R unlocalized;
    //  R: R-localization with the static weights, ensemble obs-space perturbations further
    //     attenuated by sqrt(f_ens / f_static) (static localization must be the broader one).
    staticLocMethod_ = hybConf_.getString("static localization method", "");
    if (!staticLocMethod_.empty() && staticLocMethod_ != "Z" && staticLocMethod_ != "R") {
      throw eckit::BadValue("local ensemble DA.hybrid.static localization method must be Z or R",
                            Here());
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readStaticPerturbations() {
  util::Timer timer(classname(), "readStaticPerturbations");
  // "static members" (full states) or "static perturbations" (files), on the "static
  // perturbation variables" (default: all increment variables); the other increment variables
  // get a zero static perturbation (e.g. hydrometeors)
  staticVars_ = incrementSubset(hybConf_, "static perturbation variables",
                                "local ensemble DA.hybrid.static perturbation variables");
  std::unique_ptr<IncrementSet_> pin = hybConf_.has("static covariance") ?
      drawStaticSamples() :
      readAnomalies(hybConf_, "static members", "static perturbations", staticVars_,
                    "local ensemble DA.hybrid");
  nstatic_ = pin->ens_size();
  staticSubset_ = !(staticVars_ == this->incvars_);
  if (!staticSubset_ || !modulateStatic_) {
    // stored on the static variables only; the other increment variables are zero and are
    // filled in locally (staticLocal, staticIncrement), which saves memory for a subset
    staticPert_ = std::move(pin);
  } else {
    // modulated static members need the full increment layout
    staticPert_ = onIncrementVariables(*pin, staticVars_);
    staticSubset_ = false;
  }
  if (!(staticVars_ == this->incvars_)) {
    Log::info() << "Hybrid: static perturbations for " << staticVars_
                << ", zero for the other increment variables" << std::endl;
  }
  if (nstatic_ < 2) {
    throw eckit::BadValue("local ensemble DA.hybrid needs at least 2 static members", Here());
  }
  nstaticCols_ = modulateStatic_ ? neigStatic_ * nstatic_ : nstatic_;
  Log::info() << "Hybrid: " << nstatic_ << " static members, "
              << nstaticCols_ << " static columns" << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
std::unique_ptr<IncrementSet<MODEL>>
AugmentedLocalEnsembleSolver<MODEL, OBS>::drawStaticSamples() const {
  util::Timer timer(classname(), "drawStaticSamples");
  const int ns = hybConf_.getInt("static sample size");
  if (ns < 2) {
    throw eckit::BadValue("local ensemble DA.hybrid.static sample size must be at least 2",
                          Here());
  }
  const std::vector<util::DateTime> times = this->xbmean_.times();
  // seed: "static sample seed", or the analysis time (fresh samples every cycle, the same in
  // every run of the cycle with the same number of tasks, e.g. observer and solver)
  std::uint64_t seed;
  if (hybConf_.has("static sample seed")) {
    seed = static_cast<std::uint64_t>(hybConf_.getInt("static sample seed"));
  } else {
    const util::Duration since = times[0] - util::DateTime("1970-01-01T00:00:00Z");
    seed = static_cast<std::uint64_t>(since.toSeconds());
  }
  // B_s on the ensemble geometry and the static perturbation variables, about the background
  std::vector<std::shared_ptr<State_>> xs;
  for (size_t jt = 0; jt < this->xbmean_.local_time_size(); ++jt) {
    xs.push_back(std::make_shared<State_>(this->xbmean_[jt]));
  }
  const State4D<MODEL> xb(times, this->xbmean_.commTime(), {0}, oops::mpi::myself(), xs);
  const eckit::LocalConfiguration covConf = hybConf_.getSubConfiguration("static covariance");
  std::unique_ptr<ModelSpaceCovarianceBase<MODEL>> B(CovarianceFactory<MODEL>::create(
      this->geometry_, staticVars_, covConf, xb, xb));
  std::vector<int> members(ns);
  std::iota(members.begin(), members.end(), 0);
  auto samples = std::make_unique<IncrementSet_>(this->geometry_, staticVars_, times,
                                                 this->xbmean_.commTime(), members);
  {
    util::ScopedRandomSeed scoped(seed);
    for (int js = 0; js < ns; ++js) {
      Increment4D_ dx(this->geometry_, staticVars_, times);
      B->randomize(dx);
      for (size_t jt = 0; jt < samples->local_time_size(); ++jt) (*samples)(jt, js) = dx[jt];
    }
  }
  if (hybConf_.getBool("remove perturbation mean", true)) {
    const IncrementSet_ smean = samples->ens_mean();
    for (int js = 0; js < ns; ++js) {
      for (size_t jt = 0; jt < samples->local_time_size(); ++jt) {
        (*samples)(jt, js) -= smean(jt, 0);
      }
    }
  }
  // spread of the samples (sqrt of the mean variance over the grid), for the log and tests
  double var = 0.0;
  for (int js = 0; js < ns; ++js) {
    for (size_t jt = 0; jt < samples->local_time_size(); ++jt) {
      var += (*samples)(jt, js).dot_product_with((*samples)(jt, js));
    }
  }
  Increment_ unit((*samples)(0, 0));
  unit.ones();
  const double npts = unit.dot_product_with(unit);
  const double spread = std::sqrt(var / ((ns - 1.0) * npts * samples->local_time_size()));
  Log::info() << "Hybrid: " << ns << " static samples drawn from `static covariance` ("
              << B->covarianceModel() << "), seed " << seed << ", spread " << spread
              << std::endl;
  Log::test() << "Hybrid: " << ns << " static samples, seed " << seed << ", spread "
              << spread << std::endl;
  // optional: write them, e.g. to check them or to read them back as `static perturbations`
  if (hybConf_.has("static samples output")) {
    for (int js = 0; js < ns; ++js) {
      for (size_t jt = 0; jt < samples->local_time_size(); ++jt) {
        eckit::LocalConfiguration out(hybConf_, "static samples output");
        util::setMember(out, js + 1);
        (*samples)(jt, js).write(out);
      }
    }
  }
  return samples;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::staticIncrement(size_t js, Increment4D_ & dx) const {
  for (size_t it = 0; it < staticPert_->time_size(); ++it) {
    if (staticSubset_) {
      dx[it].zero();
      augmented_detail::copyVariables((*staticPert_)(it, js), dx[it], staticVars_);
    } else {
      dx[it] = (*staticPert_)(it, js);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
Eigen::MatrixXd AugmentedLocalEnsembleSolver<MODEL, OBS>::staticLocal(const IncrementSet_ & bkg,
                                                            const GeometryIterator_ & i,
                                                            size_t itime) const {
  if (modulateStatic_) return staticVertLoc().modulateIncrement(*staticPert_, i, itime);
  Eigen::MatrixXd Xs;
  if (!staticSubset_) {
    staticPert_->packEigen(Xs, i, itime);
    return Xs;
  }
  // place the static variables at their positions in the increment-variable column
  const LocalIncrement full = bkg(itime, 0).getLocal(i);
  const Variables & fvars = full.getVars();
  const std::vector<int> & flens = full.getVarLens();
  std::vector<size_t> foff(fvars.size(), 0);
  for (size_t jv = 1; jv < fvars.size(); ++jv) foff[jv] = foff[jv - 1] + flens[jv - 1];
  Xs = Eigen::MatrixXd::Zero(full.getVals().size(), nstatic_);
  for (size_t js = 0; js < nstatic_; ++js) {
    const LocalIncrement loc = (*staticPert_)(itime, js).getLocal(i);
    const Variables & svars = loc.getVars();
    const std::vector<int> & slens = loc.getVarLens();
    const std::vector<double> & vals = loc.getVals();
    size_t soff = 0;
    for (size_t jv = 0; jv < svars.size(); ++jv) {
      const size_t kv = fvars.find(svars[jv].name());
      ASSERT(slens[jv] == flens[kv]);
      for (int jl = 0; jl < slens[jv]; ++jl) Xs(foff[kv] + jl, js) = vals[soff + jl];
      soff += slens[jv];
    }
  }
  return Xs;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERVE>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::computeStaticHofX(size_t iteration,
                                                       const Observations_ & yref,
                                                       OBSERVE observe) {
  util::Timer timer(classname(), "computeStaticHofX");
  readStaticPerturbations();
  HXs_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstaticCols_);
  if (rawStaticHofX_) HXsRaw_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstatic_);
  const std::vector<util::DateTime> times = this->xbmean_.times();
  std::vector<int> evMembers(neigStatic_);
  std::iota(evMembers.begin(), evMembers.end(), 0);
  IncrementSet_ Ztmp(this->geometry_, this->incvars_, times, this->xbmean_.commTime(), evMembers);
  Departures_ tmpDep(this->obspaces_);
  size_t ii = 0;
  for (size_t js = 0; js < nstatic_; ++js) {
    Log::info() << " computeHofX starting static member " << js+1
                << std::endl;
    Increment4D_ dx(this->geometry_, this->incvars_, times);
    staticIncrement(js, dx);
    if (rawStaticHofX_) {
      // unmodulated anomaly, for the estimation of f_s and alpha
      observe(dx, tmpDep);
      this->updateAssimilatedMask(tmpDep);
      HXsRaw_->setData(js, tmpDep);
      if (saveStaticHofX_) {
        Observations_ tmpObs(yref);
        tmpObs += tmpDep;
        tmpObs.save("hofxsr" + std::to_string(iteration) + "_" + std::to_string(js+1));
      }
    }
    const size_t ncol = modulateStatic_ ? neigStatic_ : 1;
    if (modulateStatic_) staticVertLoc().modulateIncrement(dx, Ztmp);
    for (size_t ieig = 0; ieig < ncol; ++ieig) {
      if (modulateStatic_) {
        for (size_t it = 0; it < times.size(); ++it) dx[it] = Ztmp(it, ieig);
      }
      observe(dx, tmpDep);          // H perturbation of the (unscaled) static anomaly
      this->updateAssimilatedMask(tmpDep);
      HXs_->setData(ii, tmpDep);
      if (saveStaticHofX_) {
        Observations_ tmpObs(yref);
        tmpObs += tmpDep;
        tmpObs.save("hofxs" + std::to_string(iteration) + "_" + std::to_string(ieig+1) + "_" +
                    std::to_string(js+1));
      }
      ++ii;
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::readStaticHofX(size_t iteration,
                                                    const Observations_ & yref) {
  util::Timer timer(classname(), "readStaticHofX");
  readStaticPerturbations();
  if (hybConf_.has("static covariance")) {
    Log::warning() << "Hybrid: static H(x) read from disk with samples drawn from `static "
                   << "covariance`: they must come from the same draws (same analysis time, "
                   << "static sample seed and number of tasks)" << std::endl;
  }
  HXs_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstaticCols_);
  Observations_ ytmp(yref);
  const size_t ncol = modulateStatic_ ? neigStatic_ : 1;
  size_t ii = 0;
  for (size_t js = 0; js < nstatic_; ++js) {
    for (size_t ieig = 0; ieig < ncol; ++ieig) {
      ytmp.read("hofxs" + std::to_string(iteration) + "_" + std::to_string(ieig+1) + "_" +
                std::to_string(js+1));
      Departures_ tmpDep = ytmp - yref;
      this->updateAssimilatedMask(tmpDep);
      HXs_->setData(ii, tmpDep);
      ++ii;
    }
  }
  if (rawStaticHofX_) {
    HXsRaw_ = std::make_unique<DeparturesEnsemble_>(this->obspaces_, nstatic_);
    for (size_t js = 0; js < nstatic_; ++js) {
      ytmp.read("hofxsr" + std::to_string(iteration) + "_" + std::to_string(js+1));
      Departures_ tmpDep = ytmp - yref;
      this->updateAssimilatedMask(tmpDep);
      HXsRaw_->setData(js, tmpDep);
    }
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::computeHybridCoefficients() {
  util::Timer timer(classname(), "computeHybridCoefficients");
  // Per-observation variances over the assimilated observations; all global sums use
  // dot_product_with, which counts each observation once whatever the obs distribution.
  Departures_ d2(this->omb_);                       // innovation^2
  d2 *= this->omb_;
  Departures_ so2(this->R_->inverseVariance());     // obs error variance
  so2.invert();
  // Variances of H(x) for both parts on the same basis. "members" (default): the raw member
  // perturbations of both parts (Yb; the unmodulated static anomalies), so the estimates do not
  // depend on the vertical localizations; "update": the columns the update uses (the modulated
  // HZb and the static columns as used), including the vertical localization's effect.
  Departures_ se2(this->obspaces_);                 // dynamic ensemble variance of H(x)
  se2.zero();
  if (!estimateFromMembers_) {
    for (size_t ii = 0; ii < nanal_; ++ii) {
      Departures_ tmp = HZb_->getData(ii);
      tmp *= HZb_->getData(ii);
      se2 += tmp;
    }
  } else {
    for (size_t iens = 0; iens < nens_; ++iens) {
      Departures_ tmp = this->Yb_->getData(iens);
      tmp *= this->Yb_->getData(iens);
      se2 += tmp;
    }
  }
  // as used in the update: prior multiplicative inflation applies to the dynamic part only
  se2 *= this->inflopt_.getDouble("mult", 1.0) / (nens_ - 1.0);
  Departures_ ss2(this->obspaces_);                 // static variance of H(x) (unscaled)
  ss2.zero();
  // raw static anomalies when the static part is modulated (else HXs_ is already raw)
  const DeparturesEnsemble_ & HXest = HXsRaw_ ? *HXsRaw_ : *HXs_;
  if (estimateFromMembers_ && modulateStatic_ && !HXsRaw_) {
    Log::info() << "Hybrid: f_s and alpha fixed; the logged static variances are those of the "
                << "modulated static columns" << std::endl;
  }
  for (size_t js = 0; js < HXest.size(); ++js) {
    Departures_ tmp = HXest.getData(js);
    tmp *= HXest.getData(js);
    ss2 += tmp;
  }
  // 1/(N_s-1): raw anomalies, or the modulated columns summed over the eigenvectors (normalised
  // like the dynamic modulated ensemble)
  ss2 *= 1.0 / (nstatic_ - 1.0);
  // common mask: an observation enters only if all four quantities are valid
  Departures_ valid(d2);
  valid *= so2;
  valid *= se2;
  valid *= ss2;
  d2.mask(valid);
  so2.mask(valid);
  se2.mask(valid);
  ss2.mask(valid);
  Departures_ ones(this->obspaces_);
  ones.ones();
  // the same quantities normalised by the obs error variance (dimensionless, so that obs of
  // different units, e.g. surface pressure in Pa and winds in m/s, count alike)
  Departures_ rinv(so2);
  rinv.invert();
  Departures_ nobs(so2);   // 1 for every valid observation
  nobs *= rinv;
  Departures_ d2n(d2);
  d2n *= rinv;
  Departures_ sen(se2);
  sen *= rinv;
  Departures_ ssn(ss2);
  ssn *= rinv;
  // Obs spaces used for the estimates.
  //  f_s: "scaling obs spaces", else those with static variance (radar reflectivity has none when
  //       its static perturbations are zero, and would make f_s blow up);
  //  alpha: "weight obs spaces", else all (radar then pulls alpha towards the ensemble, which is
  //       the only covariance that can explain its innovations).
  // "estimation obs spaces" (older option) sets both.
  const std::vector<std::string> none;
  const std::vector<std::string> estNames = hybConf_.getStringVector("estimation obs spaces", none);
  const std::vector<std::string> fsNames = hybConf_.getStringVector("scaling obs spaces", estNames);
  const std::vector<std::string> alNames = hybConf_.getStringVector("weight obs spaces", estNames);
  auto listed = [](const std::vector<std::string> & names, const std::string & name) {
    return std::find(names.begin(), names.end(), name) != names.end();
  };
  std::vector<bool> useFs(this->obspaces_.size(), true);
  std::vector<bool> useAl(this->obspaces_.size(), true);
  for (size_t jj = 0; jj < this->obspaces_.size(); ++jj) {
    const std::string name = this->obspaces_[jj].obsname();
    // global sums, same on all tasks
    const double nj = nobs[jj].dot_product_with(ones[jj]);
    const double ssj = ss2[jj].dot_product_with(ones[jj]);
    useFs[jj] = fsNames.empty() ? (ssj > 0.0) : listed(fsNames, name);
    useAl[jj] = alNames.empty() ? true : listed(alNames, name);
    // per-observation means in units of R: consistency needs d2/R ~ 1 + HPH'/R
    const double nn = std::max(nj, 1.0);
    Log::info() << "Hybrid: obs space " << name << " n = " << nj
                << ", mean d2/R = " << d2n[jj].dot_product_with(ones[jj]) / nn
                << ", mean HPeH'/R = " << sen[jj].dot_product_with(ones[jj]) / nn
                << ", mean HBsH'/R = " << ssn[jj].dot_product_with(ones[jj]) / nn
                << (useFs[jj] ? ", used" : ", not used") << " for f_s"
                << (useAl[jj] ? ", used" : ", not used") << " for alpha" << std::endl;
  }
  auto dsum = [&](const std::vector<bool> & use, const Departures_ & aa,
                  const Departures_ & bb) {
    double sum = 0.0;
    for (size_t jj = 0; jj < this->obspaces_.size(); ++jj) {
      if (use[jj]) sum += aa[jj].dot_product_with(bb[jj]);
    }
    return sum;
  };
  // normalised sums (each observation counts in units of its own error variance)
  const double sumd2 = dsum(useFs, d2n, ones);
  const double sumso2 = dsum(useFs, nobs, ones);
  const double sumss2 = dsum(useFs, ssn, ones);
  const double sumse2 = dsum(useAl, sen, ones);

  // f_s: scaling of the static covariance. "scaling" > 0: that value; < 0: estimated so that
  // the static covariance alone matches the innovation variance (DART hyb_scaling < 0),
  //   f_s = sum(d2/R - 1) / sum(HBsH'/R).
  const double scaling = hybConf_.getDouble("scaling", 1.0);
  if (scaling > 0.0) {
    hybScaling_ = scaling;
  } else if (scaling < 0.0) {
    hybScaling_ = (sumss2 > 0.0) ? (sumd2 - sumso2) / sumss2 : 1.0;
    if (!(hybScaling_ > 0.0)) hybScaling_ = 1.0;
  } else {
    hybScaling_ = 1.0;
  }

  // alpha: prior from "weight file" (if it exists) or "weight"; with "adaptive weight" the
  // posterior mode of alpha given all innovations, assuming d_i ~ N(0, theta_i(alpha)),
  //   theta_i = so2_i + alpha se2_i + (1-alpha) f_s ss2_i,   alpha ~ N(m, sd^2),
  // found by bisection on the derivative of the log posterior over [0, 1].
  double prior = hybConf_.getDouble("weight", 0.5);
  const std::string wfile = hybConf_.getString("weight file", "");
  if (!wfile.empty()) {
    std::vector<double> buf(1, prior);
    const eckit::mpi::Comm & comm = this->geometry_.getComm();
    if (comm.rank() == 0) {
      std::ifstream in(wfile);
      double val;
      if (in >> val) buf[0] = val;
    }
    comm.broadcast(buf, 0);
    prior = buf[0];
  }
  // lower bound of alpha (prior from the weight file and the adaptive estimate), so that the
  // ensemble covariance is never discarded
  const double wmin = hybConf_.getDouble("minimum weight", 0.1);
  if (!(wmin > 0.0 && wmin < 1.0)) {
    throw eckit::BadValue("local ensemble DA.hybrid.minimum weight must be in (0, 1)", Here());
  }
  if (hybConf_.getDouble("weight", 0.5) < wmin) {
    throw eckit::BadValue("local ensemble DA.hybrid.weight is below `minimum weight`", Here());
  }
  if (prior < wmin) {
    Log::info() << "Hybrid: weight " << prior << " from " << wfile
                << " raised to the minimum weight " << wmin << std::endl;
  }
  hybWeight_ = std::min(1.0, std::max(wmin, prior));
  if (hybConf_.getBool("adaptive weight", false)) {
    const double sd = hybConf_.getDouble("weight sd", 0.1);
    const double v = sd * sd;
    const double fs = hybScaling_;
    Departures_ dl(se2);
    dl.axpy(-fs, ss2);
    auto score = [&](const double al) {
      Departures_ ith(so2);
      ith.axpy(al, se2);
      ith.axpy((1.0 - al) * fs, ss2);
      ith.invert();                                  // 1/theta
      Departures_ t(d2);
      t *= ith;
      t *= ith;                                      // d2/theta^2
      Departures_ u(ith);
      u -= t;                                        // 1/theta - d2/theta^2
      return -0.5 * dsum(useAl, dl, u) - (al - prior) / v;
    };
    if (score(wmin) <= 0.0) {
      hybWeight_ = wmin;
    } else if (score(1.0) >= 0.0) {
      hybWeight_ = 1.0;
    } else {
      double lo = wmin, hi = 1.0;
      for (size_t iter = 0; iter < 50; ++iter) {
        const double mid = 0.5 * (lo + hi);
        if (score(mid) > 0.0) {
          lo = mid;
        } else {
          hi = mid;
        }
      }
      hybWeight_ = 0.5 * (lo + hi);
    }
  }
  if (!wfile.empty() && this->geometry_.getComm().rank() == 0) {
    std::ofstream out(wfile);
    out << std::setprecision(10) << hybWeight_ << std::endl;
  }

  // dynamic columns carry the prior multiplicative inflation (applied to P_e only)
  colScaleDyn_ = std::sqrt(hybWeight_ * this->inflopt_.getDouble("mult", 1.0));
  colScaleStatic_ = std::sqrt((1.0 - hybWeight_) * hybScaling_ * (nens_ - 1.0) /
                              (nstatic_ - 1.0));
  Log::info() << "Hybrid (f_s obs spaces, in units of R): sum d2/R = "
              << sumd2 << ", n = " << sumso2 << ", sum HBsH'/R = " << sumss2
              << "; (alpha obs spaces) sum HPeH'/R = " << sumse2 << std::endl;
  Log::info() << "Hybrid: scaling f_s = " << hybScaling_
              << ", weight alpha = " << hybWeight_ << " (prior " << prior << ")" << std::endl;
  Log::test() << "Hybrid scaling f_s = " << hybScaling_ << ", weight alpha = " << hybWeight_
              << std::endl;
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERR>
Eigen::VectorXf AugmentedLocalEnsembleSolver<MODEL, OBS>::hybridMeanWeights(
    const Eigen::VectorXd & dy, const Eigen::MatrixXf & Yc, const OBSERR & R) const {
  // Yc: (ncols, nobs), R^-1 = diag(r). wa = (Yc R^-1 Yc^T + (k-1) I)^-1 Yc R^-1 dy
  //                                       = Yc (Yc^T Yc + (k-1) R)^-1 dy   (push-through)
  const Eigen::MatrixXd Y = Yc.cast<double>();
  const Eigen::VectorXd r = R.local_invVarR();
  const double c = nens_ - 1.0;
  Eigen::VectorXd w;
  if (Y.rows() <= Y.cols() || !(r.array() > 0.0).all()) {
    Eigen::MatrixXd A = Y * r.asDiagonal() * Y.transpose();
    A.diagonal().array() += c;
    const Eigen::VectorXd rhs = Y * r.cwiseProduct(dy);
    const Eigen::LLT<Eigen::MatrixXd> llt(A);
    w = (llt.info() == Eigen::Success) ? Eigen::VectorXd(llt.solve(rhs))
                                       : Eigen::VectorXd(A.ldlt().solve(rhs));
  } else {
    Eigen::MatrixXd B = Y.transpose() * Y;
    B.diagonal() += c * r.cwiseInverse();
    const Eigen::LLT<Eigen::MatrixXd> llt(B);
    const Eigen::VectorXd z = (llt.info() == Eigen::Success) ? Eigen::VectorXd(llt.solve(dy))
                                                            : Eigen::VectorXd(B.ldlt().solve(dy));
    w = Y * z;
  }
  return w.cast<float>();
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
template <typename OBSERR>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::computeHybridWeights(const Eigen::VectorXd & dy,
                                                          const Eigen::MatrixXf & HZ,
                                                          const Eigen::MatrixXf & HXs,
                                                          const Eigen::MatrixXf & YbOrig,
                                                          const OBSERR & R) {
  util::Timer timer(classname(), "computeHybridWeights");
  Eigen::MatrixXf Yc(HZ.rows() + HXs.rows(), HZ.cols());
  Yc << static_cast<float>(colScaleDyn_) * HZ, static_cast<float>(colScaleStatic_) * HXs;
  augmentedWeights(dy, Yc, YbOrig, R);
  if (!pertUpdateHybrid_) {
    // members: the plain GETKF/LETKF perturbation update with the dynamic ensemble only
    Eigen::VectorXf waDyn;
    columnWeights(dy, HZ, YbOrig, R, waDyn);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::applyHybridWeights(const IncrementSet_ & bkg_pert,
                                                                  IncrementSet_ & ana_pert,
                                                                  const GeometryIterator_ & i) {
  util::Timer timer(classname(), "applyHybridWeights");
  // Xc = [sqrt(alpha infl) Z_e, sqrt((1-alpha) f_s (k-1)/(N_s-1)) X_s] at this grid point;
  // mean xa = Xc wa; members sqrt(m) Xb + Xc Wa ("hybrid") or s Xb + s Z_e Wa ("ensemble",
  // s = sqrt(m) with the inflated member update, else 1)
  const double sm = std::sqrt(this->inflopt_.getDouble("mult", 1.0));
  for (size_t itime = 0; itime < bkg_pert.time_size(); ++itime) {
    Eigen::MatrixXd Xb;
    bkg_pert.packEigen(Xb, i, itime);
    const Eigen::MatrixXd Xdyn = vertloc_.modulateIncrement(bkg_pert, i, itime);
    const Eigen::MatrixXd Xs = staticLocal(bkg_pert, i, itime);
    ASSERT(Xs.rows() == Xdyn.rows());
    ASSERT(static_cast<size_t>(Xdyn.cols() + Xs.cols()) == nanal_ + nstaticCols_);
    Eigen::MatrixXd Xc(Xdyn.rows(), Xdyn.cols() + Xs.cols());
    Xc << colScaleDyn_ * Xdyn, colScaleStatic_ * Xs;
    const Eigen::VectorXd xa = oops::ETKF_updateEnsembleMean(Xc, wa_.cast<double>());
    Eigen::MatrixXd Xa = pertUpdateHybrid_
      ? oops::GETKF_updateEnsemblePerturbation(sm * Xb, Xc * Wa_.cast<double>())
      : oops::GETKF_updateEnsemblePerturbation(memberInflation() * Xb,
                                               memberInflation() * Xdyn * Wa_.cast<double>());
    oops::ETKF_posteriorInflation(Xb, Xa, this->inflopt_);
    oops::ETKF_updateAnalysis(Xa, xa);
    ana_pert.setEigen(Xa, i, itime);
  }
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::hybridLocalUpdate(
    const Eigen::VectorXd & local_omb_vec, const ObsErrors_ & R, const Departures_ & locvector,
    const IncrementSet_ & bkg_pert, const GeometryIterator_ & i, IncrementSet_ & ana_pert) {
  ASSERT(hybridActive_);
  // local observations once, shared by the three packs
  const std::vector<std::vector<size_t>> idx = locvector.maskAndSerialIndices(locvector);
  const Eigen::MatrixXf local_Yb_mat_f = (this->Yb_)->packEigen(idx);
  const Eigen::MatrixXf local_HZ_mat_f = (this->HZb_)->packEigen(idx);
  const Eigen::MatrixXf local_HXs_mat_f = HXs_->packEigen(idx);
  this->computeHybridWeights(local_omb_vec, local_HZ_mat_f, local_HXs_mat_f, local_Yb_mat_f, R);
  this->applyHybridWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::hybridLocalUpdate(const LocalObservations & lo,
                                                                 const IncrementSet_ & bkg_pert,
                                                                 const GeometryIterator_ & i,
                                                                 IncrementSet_ & ana_pert) {
  ASSERT(hybridActive_);
  const Eigen::MatrixXf Yb = (this->Yb_)->packEigen(lo.idx);
  const Eigen::MatrixXf HZ = (this->HZb_)->packEigen(lo.idx);
  const Eigen::MatrixXf HXs = HXs_->packEigen(lo.idx);
  this->computeHybridWeights(lo.dy, HZ, HXs, Yb, LocalDiagonalR(lo.invVar));
  this->applyHybridWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

template <typename MODEL, typename OBS>
void AugmentedLocalEnsembleSolver<MODEL, OBS>::twoLocalizationUpdate(const IncrementSet_ & bkg_pert,
                                                           IncrementSet_ & ana_pert,
                                                           const GeometryIterator_ & i) {
  // local observations: the union of both localizations, weights a[0] (ensemble), a[1]
  // (static); R localized for the method (Z: unlocalized, R: with max(rho_e, rho_s))
  std::vector<Eigen::RowVectorXf> a;
  const LocalObservations lo = localGroups(i, {&this->obsloc(), staticObsloc_.get()},
                                           {nullptr, &staticUsed_}, staticLocMethod_, a);
  if (lo.size() == 0) {
    this->copyLocalIncrement(bkg_pert, i, ana_pert);
    return;
  }
  const Eigen::VectorXd & dy = lo.dy;
  const LocalDiagonalR R(lo.invVar);
  const Eigen::MatrixXf Yb = this->Yb_->packEigen(lo.idx);
  const Eigen::MatrixXf HZ = this->HZb_->packEigen(lo.idx);
  const Eigen::MatrixXf HXs = HXs_->packEigen(lo.idx);
  Eigen::MatrixXf Yc(HZ.rows() + HXs.rows(), HZ.cols());
  Yc << ((static_cast<float>(colScaleDyn_) * HZ).array().rowwise() * a[0].array()).matrix(),
        ((static_cast<float>(colScaleStatic_) * HXs).array().rowwise() * a[1].array()).matrix();

  augmentedWeights(dy, Yc, Yb, R);
  if (!pertUpdateHybrid_) {
    // members: plain GETKF/LETKF with the ensemble R-localization
    std::vector<std::vector<size_t>> idxE;
    std::vector<std::vector<double>> rhoE;
    this->localObservations(i, this->obsloc(), nullptr, idxE, rhoE);
    LocalObservations loE = this->gatherLocal(idxE, rhoE);
    std::vector<size_t> keepE;
    this->selectLocal(loE, keepE, false);
    if (loE.size() == 0) {
      Wa_ = Eigen::MatrixXf::Zero(nanal_, nens_);
    } else {
      Eigen::VectorXf waDyn;
      columnWeights(loE.dy, this->HZb_->packEigen(loE.idx), this->Yb_->packEigen(loE.idx),
                    LocalDiagonalR(loE.invVar), waDyn);
    }
  }
  this->applyHybridWeights(bkg_pert, ana_pert, i);
}

// -----------------------------------------------------------------------------

}  // namespace oops

#endif  // OOPS_ASSIMILATION_AUGMENTED_HYBRID_H_
