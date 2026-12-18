/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_ENKFBIASCORRECTION_H_
#define OOPS_ASSIMILATION_ENKFBIASCORRECTION_H_

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"

#include "oops/base/Departures.h"
#include "oops/base/DeparturesEnsemble.h"
#include "oops/base/ObsAuxControls.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/ObsSpaces.h"
#include "oops/interface/ObsAuxCovariance.h"
#include "oops/interface/ObsAuxIncrement.h"
#include "oops/interface/ObsVector.h"
#include "oops/util/Logger.h"
#include "oops/util/missingValues.h"
#include "oops/util/Timer.h"

namespace oops {

namespace enkfbc_detail {
/// OBS::ObsSpace has distribution()->patchObs (e.g. ioda): with overlapping distributions
/// (Halo, InefficientDistribution) an observation is on several tasks and is counted once,
/// on the task that owns it
template <typename T, typename = void>
struct HasPatchObs : std::false_type {};
template <typename T>
struct HasPatchObs<T, std::void_t<decltype(std::declval<const T &>().distribution()->patchObs(
    std::declval<std::vector<bool> &>()))>> : std::true_type {};
template <typename T>
bool patchObs(const T & os, std::vector<bool> & patch, std::true_type) {
  os.distribution()->patchObs(patch);
  return true;
}
template <typename T>
bool patchObs(const T &, std::vector<bool> &, std::false_type) {return false;}
}  // namespace enkfbc_detail

// -----------------------------------------------------------------------------

/// Online bias correction of the observations in the ensemble Kalman filters ("EnKFBC"),
/// equivalent to VarBC: the minimum of
///   J(dx, db) = 1/2 dx^T Bx^-1 dx + 1/2 db^T Bb^-1 db + 1/2 [d - H dx - P db]^T R^-1 [...]
/// in dx and in the bias coefficients db is
///   dx = [Bx^-1 + H^T Rt^-1 H]^-1 H^T Rt^-1 d,  Rt = R + P Bb P^T
///   db = [Bb^-1 + P^T Rs^-1 P]^-1 P^T Rs^-1 d,  Rs = R + H Bx H^T
/// so that the EnKF updates the state as usual with the observation errors inflated (Rt), and
/// the coefficients separately (both from the prior innovations d, with the prior bias).
///
/// Set per observer in its "obs bias" (ufo):
/// \code{.yaml}
///   obs bias:
///     input file: ...                 # prior coefficients
///     output file: ...                # posterior coefficients (written here)
///     enkf bc:
///       predictors: [...]             # predictors with coefficients updated by the EnKF
///       obs error inflation: diagonal # diagonal: R + diag(P Bb P^T); none
///       update covariance: diagonal   # Rs: R + diag(H Bx H^T) (diagonal), or the ensemble
///                                     # H Bx H^T exactly by the Woodbury identity (ensemble)
///     covariance: {...}               # Bb (as VarBC): prior variances, inflation, freezing of
///                                     # the channels with few observations; output file: the
///                                     # analysis variances for the next cycle
/// \endcode
/// P are the predictors of the prior H(x) (saved by ufo as EnKFBCPredictor<k>), H Bx H^T the
/// ensemble covariance of the observation priors (Yb), R the observation error variances of the
/// assimilated observations. The coefficient update is global (all tasks, each observation
/// counted once); Bb is diagonal (ufo ObsBiasCovariance) and coefficients with zero variance
/// (frozen, not bias corrected) are not updated. Records ("bc by record") are not supported.
template <typename MODEL, typename OBS>
class EnKFBiasCorrection {
  typedef Departures<OBS>          Departures_;
  typedef DeparturesEnsemble<OBS>  DeparturesEnsemble_;
  typedef ObsAuxControls<OBS>      ObsAux_;
  typedef ObsAuxCovariance<OBS>    ObsAuxCov_;
  typedef ObsAuxIncrement<OBS>     ObsAuxInc_;
  typedef ObsErrors<OBS>           ObsErrors_;
  typedef ObsSpaces<OBS>           ObsSpaces_;
  typedef ObsVector<OBS>           ObsVector_;

 public:
  static const std::string classname() {return "oops::EnKFBiasCorrection";}

  /// \p observersConf: "observations.observers"
  EnKFBiasCorrection(const ObsSpaces_ & obspaces, const eckit::Configuration & observersConf)
    : obspaces_(obspaces), observersConf_(observersConf) {
    const std::vector<eckit::LocalConfiguration> obsconfs = observersConf_.getSubConfigurations();
    ASSERT(obsconfs.size() == obspaces_.size());
    for (size_t jj = 0; jj < obsconfs.size(); ++jj) {
      if (!obsconfs[jj].has("obs bias.enkf bc")) continue;
      Space sp;
      sp.jj = jj;
      sp.biasConf = eckit::LocalConfiguration(obsconfs[jj], "obs bias");
      const eckit::LocalConfiguration bc(sp.biasConf, "enkf bc");
      sp.inflation = bc.getString("obs error inflation", "diagonal");
      sp.update = bc.getString("update covariance", "diagonal");
      if (sp.inflation == "low rank") {
        throw eckit::NotImplemented("obs bias.enkf bc.obs error inflation: low rank is not "
                                    "implemented yet; use diagonal or none", Here());
      }
      if (sp.inflation != "diagonal" && sp.inflation != "none") {
        throw eckit::BadValue("obs bias.enkf bc.obs error inflation: diagonal or none", Here());
      }
      if (sp.update != "diagonal" && sp.update != "ensemble") {
        throw eckit::BadValue("obs bias.enkf bc.update covariance: diagonal or ensemble",
                              Here());
      }
      if (sp.biasConf.getBool("bc by record", false)) {
        throw eckit::NotImplemented("obs bias.enkf bc with 'bc by record'", Here());
      }
      spaces_.push_back(std::move(sp));
    }
  }

  /// Some observer has "obs bias.enkf bc"
  bool active() const {return !spaces_.empty();}

  /// Keeps the predictors of the H(x) just computed as EnKFBCPredictorPrior<k> (ufo saves them
  /// as EnKFBCPredictor<k> at every H(x), so that the ensemble members would overwrite them):
  /// called after the H(x) of the background mean state, then after the H(x) of the control
  /// member if any, so that the update uses the control member's, else the mean state's.
  /// \p source names them in the log.
  void keepPredictors(const std::string & source) {
    for (const Space & sp : spaces_) {
      const size_t npred = numPredictors(sp);
      for (size_t jp = 0; jp < npred; ++jp) {
        const ObsVector_ pv(obspaces_[sp.jj], "EnKFBCPredictor" + std::to_string(jp));
        pv.save("EnKFBCPredictorPrior" + std::to_string(jp));
      }
    }
    source_ = source;
  }

  /// After the prior H(x) (and the control innovations), before the update: the coefficient
  /// update db (written to each "obs bias.output file", analysis variances to
  /// "covariance.output file") and the inflation of the observation errors of the
  /// bias-corrected obs spaces in \p invVarR and \p R. \p omb: innovations with the prior bias,
  /// \p Yb: ensemble perturbations of the observation priors, \p comm: the tasks sharing the
  /// observations (the geometry's).
  void update(const Departures_ & omb, const DeparturesEnsemble_ & Yb, Departures_ & invVarR,
              ObsErrors_ & R, const eckit::mpi::Comm & comm) {
    util::Timer timer(classname(), "update");
    const double miss = util::missingValue<double>();
    auto prior = std::make_unique<ObsAux_>(obspaces_, observersConf_);
    posterior_ = std::make_shared<ObsAux_>(*prior, true);
    eckit::LocalConfiguration iter;
    iter.set("iteration", 0);   // ufo ObsBiasCovariance::linearize: getInt("iteration")
    const Eigen::MatrixXf & Y = Yb.data();
    const Eigen::Index nm = Y.rows();

    for (const Space & sp : spaces_) {
      const size_t jj = sp.jj;
      const std::string name = obspaces_[jj].obsname();
      const typename OBS::ObsSpace & os = obspaces_[jj].obsspace();

      // Bb: variances of the coefficients (ufo ObsBiasCovariance; linearize freezes the
      // channels with too few observations, as for VarBC)
      ObsAuxCov_ cov(obspaces_[jj], sp.biasConf);
      cov.linearize((*prior)[jj], iter);
      ObsAuxInc_ ones(obspaces_[jj], sp.biasConf), var(obspaces_[jj], sp.biasConf);
      const size_t ncoef = ones.serialSize();
      std::vector<double> buf(ncoef, 1.0);
      size_t ib = 0;
      ones.deserialize(buf, ib);
      cov.multiply(ones, var);
      buf.clear();
      var.serialize(buf);
      ASSERT(buf.size() == ncoef);
      Eigen::VectorXd sig2(ncoef);
      for (size_t k = 0; k < ncoef; ++k) {
        sig2(k) = (std::isfinite(buf[k]) && buf[k] != miss && buf[k] > 0.0) ? buf[k] : 0.0;
      }
      const size_t nvars = obspaces_[jj].assimvariables().size();
      if (nvars == 0 || ncoef % nvars != 0) {
        throw eckit::BadValue("enkf bc: obs space " + name + ": " + std::to_string(ncoef) +
                              " coefficients for " + std::to_string(nvars) + " variables",
                              Here());
      }
      const size_t npred = ncoef / nvars;
      ASSERT(npred == numPredictors(sp));

      // observations on this task: innovations, inverse variances, predictors, ownership
      std::vector<double> d, iv;
      omb[jj].serialize(d);
      invVarR[jj].serialize(iv);
      const size_t nobs = d.size();
      ASSERT(iv.size() == nobs && nobs % nvars == 0);
      std::vector<std::vector<double>> pred(npred);
      // predictors of the control member or of the background mean state (keepPredictors);
      // without (H(x) read from disk) those of the last H(x)
      const std::string pgroup = source_.empty() ? "EnKFBCPredictor" : "EnKFBCPredictorPrior";
      for (size_t jp = 0; jp < npred; ++jp) {
        const ObsVector_ pv(obspaces_[jj], pgroup + std::to_string(jp));
        pv.serialize(pred[jp]);
        ASSERT(pred[jp].size() == nobs);
      }
      std::vector<bool> patch(nobs / nvars, true);
      if (enkfbc_detail::patchObs(os, patch,
                                  enkfbc_detail::HasPatchObs<typename OBS::ObsSpace>{})) {
        ASSERT(patch.size() == nobs / nvars);
      }
      const size_t off = Yb.serialOffset(jj);

      // P^T Rs^-1 P and P^T Rs^-1 d (Rs diagonal), or their parts for the Woodbury identity
      Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(ncoef, ncoef);   // P^T R^-1 P (or Rs)
      Eigen::VectorXd c = Eigen::VectorXd::Zero(ncoef);           // P^T R^-1 d (or Rs)
      const bool woodbury = (sp.update == "ensemble");
      Eigen::MatrixXd G = Eigen::MatrixXd::Zero(woodbury ? nm : 0, woodbury ? nm : 0);
      Eigen::MatrixXd F = Eigen::MatrixXd::Zero(woodbury ? nm : 0, woodbury ? ncoef : 0);
      Eigen::VectorXd e = Eigen::VectorXd::Zero(woodbury ? nm : 0);
      size_t nused = 0;
      Eigen::VectorXd pk(npred), y(nm);
      for (size_t i = 0; i < nobs; ++i) {
        if (!patch[i / nvars] || d[i] == miss || iv[i] == miss || !(iv[i] > 0.0)) continue;
        bool ok = true;
        for (size_t jp = 0; jp < npred; ++jp) {
          if (pred[jp][i] == miss || !std::isfinite(pred[jp][i])) ok = false;
          pk(jp) = pred[jp][i];
        }
        if (!ok) continue;
        const size_t k0 = (i % nvars) * npred;   // coefficients of this variable (channel)
        y = Y.col(off + i).template cast<double>() / std::sqrt(static_cast<double>(nm - 1));
        double w = iv[i];   // R^-1 (Woodbury) or Rs^-1 (diagonal)
        if (!woodbury) w = 1.0 / (1.0 / iv[i] + y.squaredNorm());
        Q.block(k0, k0, npred, npred) += w * pk * pk.transpose();
        c.segment(k0, npred) += (w * d[i]) * pk;
        if (woodbury) {
          G += iv[i] * y * y.transpose();
          F.middleCols(k0, npred) += iv[i] * y * pk.transpose();
          e += (iv[i] * d[i]) * y;
        }
        ++nused;
      }
      auto sum = [&](Eigen::MatrixXd & M) {
        if (M.size() > 0) comm.allReduceInPlace(M.data(), M.data() + M.size(), eckit::mpi::sum());
      };
      auto sumv = [&](Eigen::VectorXd & v) {
        if (v.size() > 0) comm.allReduceInPlace(v.data(), v.data() + v.size(), eckit::mpi::sum());
      };
      sum(Q);
      sumv(c);
      sum(G);
      sum(F);
      sumv(e);
      comm.allReduceInPlace(nused, eckit::mpi::sum());
      if (woodbury) {
        // Rs^-1 = R^-1 - R^-1 Y (I + Y^T R^-1 Y)^-1 Y^T R^-1  (Y: perturbations / sqrt(N-1))
        const Eigen::LDLT<Eigen::MatrixXd> IG((Eigen::MatrixXd::Identity(nm, nm) + G).eval());
        Q -= F.transpose() * IG.solve(F);
        c -= F.transpose() * IG.solve(e);
      }

      // db on the coefficients with a variance (the others are frozen or not bias corrected)
      std::vector<Eigen::Index> act;
      for (size_t k = 0; k < ncoef; ++k) {
        if (sig2(k) > 0.0) act.push_back(static_cast<Eigen::Index>(k));
      }
      Eigen::VectorXd db = Eigen::VectorXd::Zero(ncoef);
      if (!act.empty() && nused > 0) {
        const Eigen::Index na = static_cast<Eigen::Index>(act.size());
        Eigen::MatrixXd A(na, na);
        Eigen::VectorXd b(na);
        for (Eigen::Index a = 0; a < na; ++a) {
          b(a) = c(act[a]);
          for (Eigen::Index a2 = 0; a2 < na; ++a2) A(a, a2) = Q(act[a], act[a2]);
          A(a, a) += 1.0 / sig2(act[a]);
        }
        const Eigen::VectorXd x = A.ldlt().solve(b);
        for (Eigen::Index a = 0; a < na; ++a) db(act[a]) = x(a);
      }
      if (!db.allFinite()) {
        throw eckit::BadValue("enkf bc: non-finite coefficient update for " + name, Here());
      }

      // posterior coefficients, written with the analysis variances
      ObsAuxInc_ inc(obspaces_[jj], sp.biasConf);
      std::vector<double> dbv(db.data(), db.data() + db.size());
      ib = 0;
      inc.deserialize(dbv, ib);
      (*posterior_)[jj] += inc;
      (*posterior_)[jj].write(sp.biasConf);
      cov.write(sp.biasConf);

      // observation errors of the EnKF update: R + diag(P Bb P^T)
      double maxRatio = 1.0;
      if (sp.inflation == "diagonal") {
        ObsVector_ err(R[jj].obserrors());
        std::vector<double> ev;
        err.serialize(ev);
        ASSERT(ev.size() == nobs);
        for (size_t i = 0; i < nobs; ++i) {
          double add = 0.0;
          const size_t k0 = (i % nvars) * npred;
          for (size_t jp = 0; jp < npred; ++jp) {
            if (pred[jp][i] != miss && std::isfinite(pred[jp][i])) {
              add += pred[jp][i] * pred[jp][i] * sig2(k0 + jp);
            }
          }
          if (add <= 0.0) continue;
          if (iv[i] != miss && iv[i] > 0.0) {
            const double r = 1.0 / iv[i];
            iv[i] = 1.0 / (r + add);
            maxRatio = std::max(maxRatio, std::sqrt((r + add) / r));
          }
          if (ev[i] != miss && ev[i] > 0.0) ev[i] = std::sqrt(ev[i] * ev[i] + add);
        }
        size_t k = 0;
        invVarR[jj].deserialize(iv, k);
        k = 0;
        err.deserialize(ev, k);
        R[jj].update(err);
        comm.allReduceInPlace(maxRatio, eckit::mpi::max());
      }

      Log::info() << "EnKF bias correction, " << name << ": predictors of the "
                  << (source_.empty() ? std::string("last H(x) (H(x) read from disk)") : source_)
                  << ", " << nused << " observations, "
                  << act.size() << " of " << ncoef << " coefficients updated (rms increment "
                  << (act.empty() ? 0.0 : db.norm() / std::sqrt(static_cast<double>(act.size())))
                  << ", update covariance " << sp.update << "), obs error inflation "
                  << sp.inflation;
      if (sp.inflation == "diagonal") {
        Log::info() << " (largest error ratio " << maxRatio << ")";
      }
      Log::info() << std::endl;
    }
  }

  /// Bias of all obs spaces with the posterior coefficients (after update), for the posterior
  /// H(x)
  std::shared_ptr<const ObsAux_> posterior() const {return posterior_;}

 private:
  struct Space;
  /// number of predictors with adjustable coefficients of obs space \p sp
  size_t numPredictors(const Space & sp) const {
    const ObsAuxInc_ inc(obspaces_[sp.jj], sp.biasConf);
    const size_t nvars = obspaces_[sp.jj].assimvariables().size();
    ASSERT(nvars > 0 && inc.serialSize() % nvars == 0);
    return inc.serialSize() / nvars;
  }
  struct Space {
    size_t jj = 0;
    eckit::LocalConfiguration biasConf;
    std::string inflation;
    std::string update;
  };
  const ObsSpaces_ & obspaces_;
  const eckit::LocalConfiguration observersConf_;
  std::vector<Space> spaces_;
  std::shared_ptr<ObsAux_> posterior_;
  std::string source_;   ///< whose predictors are kept (empty: none kept)
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_ENKFBIASCORRECTION_H_
