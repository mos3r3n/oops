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
#include <cstdint>
#include <exception>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/geometry/Point3.h"
#include "eckit/mpi/Comm.h"

#include "oops/base/Departures.h"
#include "oops/base/DeparturesEnsemble.h"
#include "oops/base/ObsAuxControls.h"
#include "oops/base/ObsErrors.h"
#include "oops/base/ObsSpaces.h"
#include "oops/interface/ObsAuxCovariance.h"
#include "oops/interface/ObsAuxIncrement.h"
#include "oops/interface/ObsVector.h"
#include "oops/mpi/mpi.h"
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
/// OBS::ObsAuxCovariance has setAnalysisVariances(OBS::ObsAuxIncrement) (ufo): the variances
/// written to "covariance.output file" are then the posterior ones computed here
template <typename C, typename I, typename = void>
struct HasSetAnalysisVariances : std::false_type {};
template <typename C, typename I>
struct HasSetAnalysisVariances<C, I, std::void_t<decltype(std::declval<C &>().setAnalysisVariances(
    std::declval<const I &>()))>> : std::true_type {};
template <typename C, typename I>
bool setAnalysisVariances(C & cov, const I & var, std::true_type) {
  cov.setAnalysisVariances(var);
  return true;
}
template <typename C, typename I>
bool setAnalysisVariances(C &, const I &, std::false_type) {return false;}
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
/// Equivalently (exactly, for linear H): the posterior mean of x is K_R (d - P db), the EnKF
/// with the original R on the innovations corrected with the posterior coefficients, and the
/// posterior covariance of x is that of this update plus K_R P Pb^a P^T K_R^T, with
/// Pb^a = [Bb^-1 + P^T Rs^-1 P]^-1. "state update": "corrected innovations" (default): d - P db
/// with R, the exact posterior mean (the covariance lacks the small K P Pb^a P^T K^T);
/// "corrected innovations, inflated errors": also R + diag(P Pb^a P^T), for the covariance (the
/// mean is then no longer exact); "inflated errors": d with R + diag(P Bb P^T), the diagonal of
/// Rt (least accurate: a linear test gave mean errors of 0, 3 and 21 % in this order).
///
/// Set per observer in its "obs bias" (ufo):
/// \code{.yaml}
///   obs bias:
///     input file: ...                 # prior coefficients
///     output file: ...                # posterior coefficients (written here)
///     enkf bc:
///       predictors: [...]             # predictors with coefficients updated by the EnKF
///       state update: corrected innovations   # or "corrected innovations, inflated
///                                             # errors", or "inflated errors"
///       update covariance: ensemble   # Rs: the ensemble H Bx H^T by the Woodbury identity,
///                                     # with the anchors (ensemble, default), or
///                                     # R + diag(H Bx H^T), this obs space alone (diagonal)
///     covariance: {...}               # Bb (as VarBC): prior variances, inflation, freezing of
///                                     # the channels with few observations; output file: the
///                                     # analysis variances for the next cycle, diag(Pb^a)
///                                     # (ufo ObsBiasCovariance::setAnalysisVariances)
/// \endcode
/// and for all of them in the solver configuration (optional):
/// \code{.yaml}
///   local ensemble DA:
///     enkf bias correction:
///       anchoring: true                # default true: the assimilated observations without
///                                     # bias correction (anchors) are in Rs = R + H Bx H^T
///       anchor obs spaces: [...]       # default: the obs spaces without "obs bias"
///       tile size: 1200e3              # m, default 0: H Bx H^T localized by tiles of this size
///                                     # (block diagonal); 0: one tile, no localization
///       vertical localization: true    # default true: GETKF, the members' modulated columns
///                                     # H(Z) (vertical localization as in the update; the
///                                     # static part of a hybrid stays unmodulated)
/// \endcode
/// With "update covariance: ensemble" the obs spaces are solved together with the anchors:
/// without them the coefficients absorb background biases; without localization (tile size 0)
/// spurious long-range ensemble covariances swamp the anchors over large domains. In a linear
/// test (30 members, background bias 0.3, true bias 0.5) the coefficient error was 0.36 for one
/// obs space alone, 0.25 with the anchors and no localization, 0.07 with the anchors and tiles
/// of 2-8 localization length scales (0.06 with the true B). In a vertical-section test (radiance
/// weighting functions, sondes as anchors) the modulated columns reduced it from 0.075 to 0.060
/// (0.052 with the true B).
/// P are the predictors of the control member's H(x), or of the background mean state's (saved
/// by ufo as EnKFBCPredictor<k>, kept by keepPredictors), H Bx H^T the background covariance of
/// the observation priors as the update uses it (the members' with the prior multiplicative
/// inflation, plus the static part with the hybrid weights), R the observation error variances
/// of the assimilated observations. The coefficient update is global (all tasks, each observation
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
  /// \p conf: "local ensemble DA.enkf bias correction" (anchoring, tile size)
  EnKFBiasCorrection(const ObsSpaces_ & obspaces, const eckit::Configuration & observersConf,
                     const eckit::Configuration & conf = eckit::LocalConfiguration())
    : obspaces_(obspaces), observersConf_(observersConf) {
    anchoring_ = conf.getBool("anchoring", true);
    if (conf.has("anchor obs spaces")) anchorNames_ = conf.getStringVector("anchor obs spaces");
    tileSize_ = conf.getDouble("tile size", 0.0);
    if (tileSize_ < 0.0) {
      throw eckit::BadValue("local ensemble DA.enkf bias correction.tile size must be >= 0",
                            Here());
    }
    const std::vector<eckit::LocalConfiguration> obsconfs = observersConf_.getSubConfigurations();
    ASSERT(obsconfs.size() == obspaces_.size());
    hasObsBias_.assign(obsconfs.size(), false);
    for (size_t jj = 0; jj < obsconfs.size(); ++jj) {
      hasObsBias_[jj] = obsconfs[jj].has("obs bias");
      if (!obsconfs[jj].has("obs bias.enkf bc")) continue;
      Space sp;
      sp.jj = jj;
      sp.biasConf = eckit::LocalConfiguration(obsconfs[jj], "obs bias");
      const eckit::LocalConfiguration bc(sp.biasConf, "enkf bc");
      const std::string su = bc.getString("state update", "corrected innovations");
      if (su == "corrected innovations") {
        sp.inflation = "none";
      } else if (su == "corrected innovations, inflated errors") {
        sp.inflation = "posterior";
      } else if (su == "inflated errors") {
        sp.inflation = "prior";
      } else {
        throw eckit::BadValue("obs bias.enkf bc.state update: 'corrected innovations', "
                              "'corrected innovations, inflated errors' or 'inflated errors'",
                              Here());
      }
      sp.stateUpdate = su;
      sp.update = bc.getString("update covariance", "ensemble");
      if (sp.update != "diagonal" && sp.update != "ensemble") {
        throw eckit::BadValue("obs bias.enkf bc.update covariance: diagonal or ensemble",
                              Here());
      }
      if (sp.biasConf.getBool("bc by record", false)) {
        throw eckit::NotImplemented("obs bias.enkf bc with 'bc by record'", Here());
      }
      spaces_.push_back(std::move(sp));
    }
    // the anchor obs spaces must exist (a misspelt name would silently drop the anchoring)
    for (const std::string & an : anchorNames_) {
      size_t jfound = obspaces_.size();
      for (size_t jj = 0; jj < obspaces_.size(); ++jj) {
        if (obspaces_[jj].obsname() == an) jfound = jj;
      }
      if (jfound == obspaces_.size()) {
        throw eckit::BadValue("local ensemble DA.enkf bias correction.anchor obs spaces: no obs "
                              "space named '" + an + "'", Here());
      }
      for (const Space & sp : spaces_) {
        if (sp.jj == jfound) {
          Log::warning() << "EnKF bias correction: anchor obs space " << an << " is bias "
                         << "corrected itself; it is not used as an anchor" << std::endl;
        }
      }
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

  /// H(x) read from disk: the predictors kept by the run that computed it (keepPredictors wrote
  /// them as EnKFBCPredictorPrior<k>, which the obs files carry). The group EnKFBCPredictor<k>
  /// of the files holds those of the last H(x) of that run (the last member, or the posterior
  /// observer), not of the background mean state or control member.
  void usePredictorsFromFiles() {
    source_ = "background mean state or control member (EnKFBCPredictorPrior of the obs files)";
  }

  /// Whether update writes the posterior coefficients and covariance to "obs bias.output
  /// file" (default true; false for the applications that replay an assimilation, so that
  /// they do not overwrite its output)
  void writeOutput(const bool write) {write_ = write;}

  /// Background covariance of the observation priors: sum over parts of scale * Y^T Y, Y the
  /// perturbations of a part (members x observations)
  typedef std::vector<std::pair<const DeparturesEnsemble_ *, double>> ObsCovarianceParts;

  /// After the prior H(x) (and the control innovations), before the update: the coefficient
  /// update db (written to each "obs bias.output file", analysis variances to
  /// "covariance.output file"), then for the update the innovations \p omb corrected with the
  /// posterior coefficients and/or the observation errors (\p invVarR and \p R) inflated, as
  /// "state update" says. \p omb: innovations with the prior bias, \p HBH: background
  /// covariance of the observation priors, \p comm: the tasks sharing the observations.
  ///
  /// The obs spaces with "update covariance: ensemble" are solved together, with the anchor
  /// observations (P = 0) in Rs = R + H Bx H^T: db = [Bb^-1 + P^T Rs^-1 P]^-1 P^T Rs^-1 d over
  /// all of them, which equals assimilating the anchors first and estimating the coefficients
  /// relative to the state they constrain. H Bx H^T is localized by horizontal tiles ("tile
  /// size"): block diagonal, one Woodbury identity per tile, so the cost stays that of the
  /// unlocalized ensemble covariance. "update covariance: diagonal" obs spaces are solved
  /// alone, with Rs = R + diag(H Bx H^T).
  void update(Departures_ & omb, const ObsCovarianceParts & HBH, Departures_ & invVarR,
              ObsErrors_ & R, const eckit::mpi::Comm & comm) {
    util::Timer timer(classname(), "update");
    const double miss = util::missingValue<double>();
    auto prior = std::make_unique<ObsAux_>(obspaces_, observersConf_);
    posterior_ = std::make_shared<ObsAux_>(*prior, true);
    eckit::LocalConfiguration iter;
    iter.set("iteration", 0);   // ufo ObsBiasCovariance::linearize: getInt("iteration")
    ASSERT(!HBH.empty());
    Eigen::Index nm = 0;   // rank of the background covariance in observation space
    for (const auto & part : HBH) nm += part.first->data().rows();

    // the observation's background perturbations (all parts, scaled): HBH^T = y y^T
    // (false: a perturbation is missing or not finite, the observation is left out)
    const float missf = util::missingValue<float>();
    auto backgroundColumn = [&](const size_t jj, const size_t i, Eigen::VectorXd & y) {
      Eigen::Index r = 0;
      for (const auto & part : HBH) {
        const Eigen::MatrixXf & Yp = part.first->data();
        const auto col = Yp.col(part.first->serialOffset(jj) + i);
        for (Eigen::Index k = 0; k < col.size(); ++k) {
          if (col(k) == missf || !std::isfinite(col(k))) return false;
        }
        y.segment(r, Yp.rows()) = std::sqrt(part.second) * col.template cast<double>();
        r += Yp.rows();
      }
      return true;
    };
    auto sumM = [&](Eigen::MatrixXd & M) {
      if (M.size() > 0) comm.allReduceInPlace(M.data(), M.data() + M.size(), eckit::mpi::sum());
    };
    auto sumV = [&](Eigen::VectorXd & v) {
      if (v.size() > 0) comm.allReduceInPlace(v.data(), v.data() + v.size(), eckit::mpi::sum());
    };

    // ---- 1. per bias-corrected obs space: Bb, innovations, errors, predictors ----
    std::vector<Block> blocks;
    blocks.reserve(spaces_.size());
    size_t ncJoint = 0;   // coefficients solved together (update covariance: ensemble)
    for (const Space & sp : spaces_) {
      Block bk;
      bk.sp = &sp;
      const size_t jj = sp.jj;
      const std::string name = obspaces_[jj].obsname();
      // Bb: variances of the coefficients (ufo ObsBiasCovariance; linearize freezes the
      // channels with too few observations, as for VarBC)
      bk.cov = std::make_unique<ObsAuxCov_>(obspaces_[jj], sp.biasConf);
      bk.cov->linearize((*prior)[jj], iter);
      ObsAuxInc_ ones(obspaces_[jj], sp.biasConf), var(obspaces_[jj], sp.biasConf);
      bk.ncoef = ones.serialSize();
      std::vector<double> buf(bk.ncoef, 1.0);
      size_t ib = 0;
      ones.deserialize(buf, ib);
      bk.cov->multiply(ones, var);
      buf.clear();
      var.serialize(buf);
      ASSERT(buf.size() == bk.ncoef);
      bk.sig2.resize(bk.ncoef);
      for (size_t k = 0; k < bk.ncoef; ++k) {
        bk.sig2(k) = (std::isfinite(buf[k]) && buf[k] != miss && buf[k] > 0.0) ? buf[k] : 0.0;
      }
      bk.nvars = numVariables(jj);
      if (bk.nvars == 0 || bk.ncoef % bk.nvars != 0) {
        throw eckit::BadValue("enkf bc: obs space " + name + ": " + std::to_string(bk.ncoef) +
                              " coefficients for " + std::to_string(bk.nvars) + " variables",
                              Here());
      }
      bk.npred = bk.ncoef / bk.nvars;
      ASSERT(bk.npred == numPredictors(sp));
      omb[jj].serialize(bk.d);
      invVarR[jj].serialize(bk.iv);
      const size_t nobs = bk.d.size();
      ASSERT(bk.iv.size() == nobs && nobs % bk.nvars == 0);
      // predictors of the control member or of the background mean state (keepPredictors);
      // without (H(x) read from disk) those of the last H(x)
      const std::string pgroup = source_.empty() ? "EnKFBCPredictor" : "EnKFBCPredictorPrior";
      bk.pred.resize(bk.npred);
      for (size_t jp = 0; jp < bk.npred; ++jp) {
        std::unique_ptr<ObsVector_> pv;
        try {
          pv = std::make_unique<ObsVector_>(obspaces_[jj], pgroup + std::to_string(jp));
        } catch (const std::exception & e) {
          throw eckit::UserError("enkf bc: obs space " + name + ": no " + pgroup +
                                 std::to_string(jp) + " (with H(x) read from disk the obs files "
                                 "must come from a run with this EnKF bias correction): " +
                                 e.what(), Here());
        }
        pv->serialize(bk.pred[jp]);
        ASSERT(bk.pred[jp].size() == nobs);
      }
      bk.patch = ownedLocations(jj, nobs / bk.nvars);
      bk.joint = (sp.update == "ensemble");
      if (bk.joint) {
        bk.off = ncJoint;
        ncJoint += bk.ncoef;
      }
      bk.Q = Eigen::MatrixXd::Zero(bk.ncoef, bk.ncoef);
      bk.c = Eigen::VectorXd::Zero(bk.ncoef);
      bk.db = Eigen::VectorXd::Zero(bk.ncoef);
      bk.Pa = Eigen::MatrixXd::Zero(bk.ncoef, bk.ncoef);
      blocks.push_back(std::move(bk));
    }
    // predictors of observation i of a block (false: a predictor is missing)
    auto predictors = [&](const Block & bk, const size_t i, Eigen::VectorXd & pk) {
      bool ok = true;
      for (size_t jp = 0; jp < bk.npred; ++jp) {
        pk(jp) = bk.pred[jp][i];
        if (bk.pred[jp][i] == miss || !std::isfinite(bk.pred[jp][i])) ok = false;
      }
      return ok;
    };

    // ---- 2a. "update covariance: diagonal": each obs space alone, Rs = R + diag(HBH^T) ----
    Eigen::VectorXd y(nm);
    for (Block & bk : blocks) {
      if (bk.joint) continue;
      Eigen::VectorXd pk(bk.npred);
      for (size_t i = 0; i < bk.d.size(); ++i) {
        if (!bk.patch[i / bk.nvars] || bk.d[i] == miss || bk.iv[i] == miss ||
            !(bk.iv[i] > 0.0) || !predictors(bk, i, pk) || !backgroundColumn(bk.sp->jj, i, y)) {
          continue;
        }
        const size_t k0 = (i % bk.nvars) * bk.npred;   // coefficients of this channel
        const double w = 1.0 / (1.0 / bk.iv[i] + y.squaredNorm());
        bk.Q.block(k0, k0, bk.npred, bk.npred) += w * pk * pk.transpose();
        bk.c.segment(k0, bk.npred) += (w * bk.d[i]) * pk;
        ++bk.nused;
      }
      sumM(bk.Q);
      sumV(bk.c);
      comm.allReduceInPlace(bk.nused, eckit::mpi::sum());
      solveCoefficients(bk.Q, bk.c, bk.sig2, bk.nused, bk.db, bk.Pa);
    }

    // ---- 2b. "update covariance: ensemble": together, with the anchors, tiled ----
    if (ncJoint > 0) {
      util::Timer tj(classname(), "update.joint");
      // observation spaces in the system: the joint blocks and the anchors
      std::vector<int> blockOf(obspaces_.size(), -1);   // joint block index, -1 none
      for (size_t b = 0; b < blocks.size(); ++b) {
        if (blocks[b].joint) blockOf[blocks[b].sp->jj] = static_cast<int>(b);
      }
      std::vector<bool> isBC(obspaces_.size(), false);
      for (const Space & sp : spaces_) isBC[sp.jj] = true;
      std::vector<size_t> members;   // obs spaces in the system
      std::vector<std::string> anchorNames;
      for (size_t jj = 0; jj < obspaces_.size(); ++jj) {
        if (blockOf[jj] >= 0) {
          members.push_back(jj);
        } else if (!isBC[jj] && isAnchor(jj)) {
          members.push_back(jj);
          anchorNames.push_back(obspaces_[jj].obsname());
        }
      }
      // the observations of each member obs space on this task: innovations, inverse
      // variances, ownership, tile of each location
      struct Obs {
        size_t jj;
        size_t nvars;
        std::vector<double> d, iv;
        std::vector<bool> patch;
        std::vector<int64_t> tile;   // tile key of each location
      };
      std::vector<Obs> obs;
      std::vector<int64_t> keys;
      for (const size_t jj : members) {
        Obs o;
        o.jj = jj;
        if (blockOf[jj] >= 0) {
          const Block & bk = blocks[blockOf[jj]];
          o.d = bk.d;
          o.iv = bk.iv;
          o.nvars = bk.nvars;
          o.patch = bk.patch;
        } else {
          omb[jj].serialize(o.d);
          invVarR[jj].serialize(o.iv);
        }
        size_t nlocs = 0;
        for (auto it = obspaces_[jj].begin(); it != obspaces_[jj].end(); ++it) ++nlocs;
        if (nlocs == 0) continue;
        ASSERT(o.d.size() % nlocs == 0 && o.iv.size() == o.d.size());
        if (blockOf[jj] < 0) {
          o.nvars = o.d.size() / nlocs;
          o.patch = ownedLocations(jj, nlocs);
        }
        ASSERT(o.d.size() == nlocs * o.nvars && o.patch.size() == nlocs);
        o.tile.reserve(nlocs);
        for (auto it = obspaces_[jj].begin(); it != obspaces_[jj].end(); ++it) {
          const eckit::geometry::Point3 p = *it;   // (lon, lat, ...)
          o.tile.push_back(tileKey(p[0], p[1]));
        }
        for (size_t l = 0; l < nlocs; ++l) {
          if (o.patch[l]) keys.push_back(o.tile[l]);
        }
        obs.push_back(std::move(o));
      }
      // tiles with observations on any task, numbered alike on all tasks
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
      oops::mpi::allGatherv(comm, keys);
      std::sort(keys.begin(), keys.end());
      keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
      const size_t ntiles = keys.size();
      auto tileIndex = [&](const int64_t key) {
        return static_cast<size_t>(std::lower_bound(keys.begin(), keys.end(), key) -
                                   keys.begin());
      };

      // P^T R^-1 P and P^T R^-1 d over all observations (P = 0 for the anchors), and which
      // observations enter (valid innovation, error, predictors and perturbations)
      const Eigen::Index nc = static_cast<Eigen::Index>(ncJoint);
      Eigen::MatrixXd Q = Eigen::MatrixXd::Zero(nc, nc);
      Eigen::VectorXd c = Eigen::VectorXd::Zero(nc);
      size_t nanchor = 0;
      std::vector<std::vector<char>> used(obs.size());
      for (size_t io = 0; io < obs.size(); ++io) {
        const Obs & o = obs[io];
        Block * bk = blockOf[o.jj] >= 0 ? &blocks[blockOf[o.jj]] : nullptr;
        Eigen::VectorXd pk(bk ? bk->npred : 0);
        used[io].assign(o.d.size(), 0);
        for (size_t i = 0; i < o.d.size(); ++i) {
          if (!o.patch[i / o.nvars] || o.d[i] == miss || o.iv[i] == miss ||
              !(o.iv[i] > 0.0)) continue;
          if (bk && !predictors(*bk, i, pk)) continue;
          if (!backgroundColumn(o.jj, i, y)) continue;
          used[io][i] = 1;
          if (bk) {
            const Eigen::Index k0 = bk->off + (i % o.nvars) * bk->npred;
            Q.block(k0, k0, bk->npred, bk->npred) += o.iv[i] * pk * pk.transpose();
            c.segment(k0, bk->npred) += (o.iv[i] * o.d[i]) * pk;
            ++bk->nused;
          } else {
            ++nanchor;
          }
        }
      }
      sumM(Q);
      sumV(c);
      comm.allReduceInPlace(nanchor, eckit::mpi::sum());
      for (Block & bk : blocks) {
        if (bk.joint) comm.allReduceInPlace(bk.nused, eckit::mpi::sum());
      }

      // per tile Y^T R^-1 Y, Y^T R^-1 P, Y^T R^-1 d (Y: the scaled background perturbations),
      // then Rs^-1 = R^-1 - R^-1 Y (I + Y^T R^-1 Y)^-1 Y^T R^-1 tile by tile. Tiles in chunks,
      // so that the sums reduced at once stay below about 128 MB.
      const size_t perTile = static_cast<size_t>(nm * nm + nm * nc + nm);
      const size_t chunk = std::max<size_t>(1, (static_cast<size_t>(16) << 20) / perTile);
      const Eigen::Index nbatch = 256;   // Y^T R^-1 Y by matrix products of 256 columns
      for (size_t t0 = 0; t0 < ntiles; t0 += chunk) {
        const size_t nt = std::min(chunk, ntiles - t0);
        Eigen::MatrixXd G = Eigen::MatrixXd::Zero(nm * nm, nt);
        Eigen::MatrixXd F = Eigen::MatrixXd::Zero(nm * nc, nt);
        Eigen::MatrixXd E = Eigen::MatrixXd::Zero(nm, nt);
        std::vector<Eigen::MatrixXd> Yt(nt);
        std::vector<Eigen::Index> nb(nt, 0);
        auto flush = [&](const size_t t) {
          if (nb[t] == 0) return;
          Eigen::Map<Eigen::MatrixXd> Gt(G.col(t).data(), nm, nm);
          Gt.noalias() += Yt[t].leftCols(nb[t]) * Yt[t].leftCols(nb[t]).transpose();
          nb[t] = 0;
        };
        for (size_t io = 0; io < obs.size(); ++io) {
          const Obs & o = obs[io];
          Block * bk = blockOf[o.jj] >= 0 ? &blocks[blockOf[o.jj]] : nullptr;
          Eigen::VectorXd pk(bk ? bk->npred : 0);
          for (size_t i = 0; i < o.d.size(); ++i) {
            if (!used[io][i]) continue;
            const size_t tg = tileIndex(o.tile[i / o.nvars]);
            if (tg < t0 || tg >= t0 + nt) continue;
            const size_t t = tg - t0;
            backgroundColumn(o.jj, i, y);
            if (Yt[t].cols() == 0) Yt[t].resize(nm, nbatch);
            Yt[t].col(nb[t]++) = std::sqrt(o.iv[i]) * y;
            if (nb[t] == nbatch) flush(t);
            E.col(t) += (o.iv[i] * o.d[i]) * y;
            if (bk) {
              predictors(*bk, i, pk);
              const Eigen::Index k0 = bk->off + (i % o.nvars) * bk->npred;
              Eigen::Map<Eigen::MatrixXd> Ft(F.col(t).data(), nm, nc);
              Ft.middleCols(k0, bk->npred) += o.iv[i] * y * pk.transpose();
            }
          }
        }
        for (size_t t = 0; t < nt; ++t) flush(t);
        sumM(G);
        sumM(F);
        sumM(E);
        for (size_t t = 0; t < nt; ++t) {
          const Eigen::Map<const Eigen::MatrixXd> Gt(G.col(t).data(), nm, nm);
          const Eigen::Map<const Eigen::MatrixXd> Ft(F.col(t).data(), nm, nc);
          const Eigen::LDLT<Eigen::MatrixXd> IG((Eigen::MatrixXd::Identity(nm, nm) + Gt).eval());
          Q -= Ft.transpose() * IG.solve(Ft);
          c -= Ft.transpose() * IG.solve(E.col(t));
        }
      }
      Q = 0.5 * (Q + Q.transpose());
      Eigen::VectorXd sig2(nc);
      size_t nusedAll = 0;
      for (const Block & bk : blocks) {
        if (!bk.joint) continue;
        sig2.segment(bk.off, bk.ncoef) = bk.sig2;
        nusedAll += bk.nused;
      }
      Eigen::VectorXd db;
      Eigen::MatrixXd Pa;
      solveCoefficients(Q, c, sig2, nusedAll, db, Pa);
      for (Block & bk : blocks) {
        if (!bk.joint) continue;
        bk.db = db.segment(bk.off, bk.ncoef);
        bk.Pa = Pa.block(bk.off, bk.off, bk.ncoef, bk.ncoef);
      }
      Log::info() << "EnKF bias correction: " << ncJoint << " coefficients of "
                  << (blocks.size() - std::count_if(blocks.begin(), blocks.end(),
                                                    [](const Block & b) {return !b.joint;}))
                  << " obs spaces solved together with " << nanchor << " anchor observations ("
                  << (anchorNames.empty() ? std::string("none") : join(anchorNames)) << "), "
                  << ntiles << (tileSize_ > 0.0 ? " tiles of " + std::to_string(tileSize_ / 1000.0)
                                + " km" : std::string(" tile (no localization)")) << std::endl;
    }

    // ---- 3. per obs space: posterior coefficients, innovations and errors of the update ----
    for (Block & bk : blocks) {
      const Space & sp = *bk.sp;
      const size_t jj = sp.jj;
      const std::string name = obspaces_[jj].obsname();
      if (!bk.db.allFinite()) {
        throw eckit::BadValue("enkf bc: non-finite coefficient update for " + name, Here());
      }
      ObsAuxInc_ inc(obspaces_[jj], sp.biasConf);
      std::vector<double> dbv(bk.db.data(), bk.db.data() + bk.db.size());
      size_t ib = 0;
      inc.deserialize(dbv, ib);
      (*posterior_)[jj] += inc;
      if (write_) (*posterior_)[jj].write(sp.biasConf);
      // analysis variances for the next cycle: the diagonal of Pb^a (the coefficients not
      // updated keep ufo's values)
      {
        ObsAuxInc_ pav(obspaces_[jj], sp.biasConf);
        std::vector<double> pv(bk.ncoef);
        for (size_t k = 0; k < bk.ncoef; ++k) pv[k] = bk.sig2(k) > 0.0 ? bk.Pa(k, k) : 0.0;
        size_t ip = 0;
        pav.deserialize(pv, ip);
        const bool set = enkfbc_detail::setAnalysisVariances(
            bk.cov->obsauxcovariance(), pav.obsauxincrement(),
            enkfbc_detail::HasSetAnalysisVariances<typename OBS::ObsAuxCovariance,
                                                   typename OBS::ObsAuxIncrement>{});
        if (!set) {
          Log::warning() << "EnKF bias correction, " << name << ": the observation bias "
                         << "covariance cannot take the posterior variances; it writes its own"
                         << std::endl;
        }
      }
      if (write_) bk.cov->write(sp.biasConf);

      //   corrected innovations (none): d - P db and R; ..., inflated errors (posterior):
      //   d - P db and R + diag(P Pb^a P^T); inflated errors (prior): d and R + diag(P Bb P^T)
      const bool correct = (sp.inflation != "prior");
      const bool inflate = (sp.inflation != "none");
      double maxRatio = 1.0, sumCorr = 0.0;
      size_t ncorr = 0;
      ObsVector_ err(R[jj].obserrors());
      std::vector<double> ev;
      err.serialize(ev);
      std::vector<double> & d = bk.d;
      std::vector<double> & iv = bk.iv;
      const size_t nobs = d.size();
      ASSERT(ev.size() == nobs);
      Eigen::VectorXd pk(bk.npred);
      size_t nnopred = 0;   // assimilated observations rejected: a predictor is missing
      for (size_t i = 0; i < nobs; ++i) {
        const size_t k0 = (i % bk.nvars) * bk.npred;
        if (!predictors(bk, i, pk)) {
          // its bias can be neither corrected nor accounted for in its error: not assimilated
          // (it was left out of the coefficient update, and was assimilated uncorrected)
          if (iv[i] != miss && d[i] != miss) ++nnopred;
          iv[i] = miss;
          d[i] = miss;
          continue;
        }
        if (correct && d[i] != miss) {
          const double corr = pk.dot(bk.db.segment(k0, bk.npred));
          d[i] -= corr;
          if (bk.patch[i / bk.nvars] && iv[i] != miss) {
            sumCorr += std::abs(corr);
            ++ncorr;
          }
        }
        if (!inflate) continue;
        double add = 0.0;
        if (sp.inflation == "posterior") {
          add = pk.dot(bk.Pa.block(k0, k0, bk.npred, bk.npred) * pk);
        } else {
          for (size_t jp = 0; jp < bk.npred; ++jp) add += pk(jp) * pk(jp) * bk.sig2(k0 + jp);
        }
        if (!(add > 0.0)) continue;
        if (iv[i] != miss && iv[i] > 0.0) {
          const double r = 1.0 / iv[i];
          iv[i] = 1.0 / (r + add);
          maxRatio = std::max(maxRatio, std::sqrt((r + add) / r));
        }
        if (ev[i] != miss && ev[i] > 0.0) ev[i] = std::sqrt(ev[i] * ev[i] + add);
      }
      size_t kd = 0;
      omb[jj].deserialize(d, kd);   // (corrected, and the rejected observations missing)
      kd = 0;
      invVarR[jj].deserialize(iv, kd);
      if (inflate) {
        kd = 0;
        err.deserialize(ev, kd);
        R[jj].update(err);
      }
      comm.allReduceInPlace(nnopred, eckit::mpi::sum());
      comm.allReduceInPlace(maxRatio, eckit::mpi::max());
      comm.allReduceInPlace(sumCorr, eckit::mpi::sum());
      comm.allReduceInPlace(ncorr, eckit::mpi::sum());
      size_t nact = 0;
      for (size_t k = 0; k < bk.ncoef; ++k) {
        if (bk.sig2(k) > 0.0) ++nact;
      }

      Log::info() << "EnKF bias correction, " << name << ": predictors of the "
                  << (source_.empty() ? std::string("last H(x) (H(x) read from disk)") : source_)
                  << ", " << bk.nused << " observations, " << nact << " of " << bk.ncoef
                  << " coefficients updated (rms increment "
                  << (nact == 0 ? 0.0 : bk.db.norm() / std::sqrt(static_cast<double>(nact)))
                  << ", update covariance " << sp.update
                  << (bk.joint ? ", with the anchors" : "") << "); state update: "
                  << sp.stateUpdate;
      if (correct) {
        Log::info() << ", innovations corrected by " << (ncorr > 0 ? sumCorr / ncorr : 0.0)
                    << " on average (absolute)";
      }
      if (inflate) Log::info() << ", largest error ratio " << maxRatio;
      if (nnopred > 0) {
        Log::info() << "; " << nnopred << " observations not assimilated (missing predictor)";
      }
      Log::info() << std::endl;
      if (nnopred > 0) {
        Log::warning() << "EnKF bias correction, " << name << ": " << nnopred
                       << " observations with a missing predictor are not assimilated"
                       << std::endl;
      }
    }
  }

  /// Bias of all obs spaces with the posterior coefficients (after update), for the posterior
  /// H(x)
  std::shared_ptr<const ObsAux_> posterior() const {return posterior_;}

 private:
  struct Space;
  /// assimilated variables of obs space \p jj (coefficients are per variable); an obs space
  /// that lists none (toy models, e.g. Lorenz 95) has one value per location
  size_t numVariables(const size_t jj) const {
    return std::max<size_t>(1, obspaces_[jj].assimvariables().size());
  }
  /// number of predictors with adjustable coefficients of obs space \p sp
  size_t numPredictors(const Space & sp) const {
    const ObsAuxInc_ inc(obspaces_[sp.jj], sp.biasConf);
    const size_t nvars = numVariables(sp.jj);
    ASSERT(inc.serialSize() % nvars == 0);
    return inc.serialSize() / nvars;
  }
  /// db = [Bb^-1 + Q]^-1 c on the coefficients with a variance (the others are frozen or
  /// not bias corrected), Pa = [Bb^-1 + Q]^-1 on them (zero elsewhere)
  static void solveCoefficients(const Eigen::MatrixXd & Q, const Eigen::VectorXd & c,
                                const Eigen::VectorXd & sig2, const size_t nused,
                                Eigen::VectorXd & db, Eigen::MatrixXd & Pa) {
    const Eigen::Index n = c.size();
    db = Eigen::VectorXd::Zero(n);
    Pa = Eigen::MatrixXd::Zero(n, n);
    std::vector<Eigen::Index> act;
    for (Eigen::Index k = 0; k < n; ++k) {
      if (sig2(k) > 0.0) act.push_back(k);
    }
    if (act.empty() || nused == 0) return;
    const Eigen::Index na = static_cast<Eigen::Index>(act.size());
    Eigen::MatrixXd A(na, na);
    Eigen::VectorXd b(na);
    for (Eigen::Index a = 0; a < na; ++a) {
      b(a) = c(act[a]);
      for (Eigen::Index a2 = 0; a2 < na; ++a2) A(a, a2) = Q(act[a], act[a2]);
      A(a, a) += 1.0 / sig2(act[a]);
    }
    const Eigen::LDLT<Eigen::MatrixXd> Af(A);
    const Eigen::VectorXd x = Af.solve(b);
    const Eigen::MatrixXd Ai = Af.solve(Eigen::MatrixXd::Identity(na, na));
    for (Eigen::Index a = 0; a < na; ++a) {
      db(act[a]) = x(a);
      for (Eigen::Index a2 = 0; a2 < na; ++a2) Pa(act[a], act[a2]) = Ai(a, a2);
    }
  }
  /// locations of obs space \p jj owned by this task (all without a distribution interface)
  std::vector<bool> ownedLocations(const size_t jj, const size_t nlocs) const {
    std::vector<bool> patch(nlocs, true);
    if (enkfbc_detail::patchObs(obspaces_[jj].obsspace(), patch,
                                enkfbc_detail::HasPatchObs<typename OBS::ObsSpace>{})) {
      ASSERT(patch.size() == nlocs);
    }
    return patch;
  }
  /// tile of a location: latitude bands of tileSize_, each cut into about equal-area cells
  int64_t tileKey(double lon, double lat) const {
    if (!(tileSize_ > 0.0)) return 0;
    if (!std::isfinite(lon) || !std::isfinite(lat)) return -1;   // one tile for all of them
    const double pi = std::acos(-1.0);
    const double dlat = tileSize_ / 6371229.0 * 180.0 / pi;   // degrees
    lat = std::max(-90.0, std::min(90.0, lat));
    const int64_t nlat = static_cast<int64_t>(std::ceil(180.0 / dlat));
    const int64_t ilat = std::min(nlat - 1, static_cast<int64_t>(std::floor((lat + 90.0) / dlat)));
    const double latc = std::min(90.0, -90.0 + (ilat + 0.5) * dlat);
    const double ncell = std::floor(360.0 * std::cos(latc * pi / 180.0) / dlat);
    const int64_t nlon = std::max(static_cast<int64_t>(1), static_cast<int64_t>(ncell));
    lon = std::fmod(std::fmod(lon, 360.0) + 360.0, 360.0);
    const int64_t ilon = std::min(nlon - 1, static_cast<int64_t>(std::floor(lon / (360.0 / nlon))));
    return ilat * 1000000000 + ilon;   // nlon < 1e9 for tiles >= 1 cm
  }
  /// anchors: the obs spaces of "anchor obs spaces", by default those without "obs bias" (a
  /// radiance with fixed coefficients is not an anchor unless listed)
  bool isAnchor(const size_t jj) const {
    if (!anchoring_) return false;
    if (anchorNames_.empty()) return !hasObsBias_.at(jj);
    const std::string name = obspaces_[jj].obsname();
    return std::find(anchorNames_.begin(), anchorNames_.end(), name) != anchorNames_.end();
  }
  static std::string join(const std::vector<std::string> & v) {
    std::string s;
    for (size_t k = 0; k < v.size(); ++k) s += (k ? ", " : "") + v[k];
    return s;
  }
  struct Block {
    const Space * sp = nullptr;
    std::unique_ptr<ObsAuxCov_> cov;
    size_t ncoef = 0, nvars = 0, npred = 0, off = 0, nused = 0;
    bool joint = false;
    Eigen::VectorXd sig2, c, db;
    Eigen::MatrixXd Q, Pa;
    std::vector<double> d, iv;
    std::vector<std::vector<double>> pred;
    std::vector<bool> patch;
  };
  struct Space {
    size_t jj = 0;
    eckit::LocalConfiguration biasConf;
    std::string inflation;     ///< "none", "posterior" (Pb^a) or "prior" (Bb)
    std::string stateUpdate;   ///< as configured
    std::string update;
  };
  const ObsSpaces_ & obspaces_;
  const eckit::LocalConfiguration observersConf_;
  std::vector<Space> spaces_;
  std::shared_ptr<ObsAux_> posterior_;
  std::string source_;   ///< whose predictors are kept (empty: none kept)
  bool write_ = true;    ///< write the posterior coefficients and covariance
  bool anchoring_ = true;                  ///< anchor observations in the joint update
  std::vector<std::string> anchorNames_;   ///< anchor obs spaces (empty: all without obs bias)
  std::vector<bool> hasObsBias_;           ///< the observer has an "obs bias" section
  double tileSize_ = 0.0;                  ///< tile size (m) of the localization of HBH^T
};

}  // namespace oops

#endif  // OOPS_ASSIMILATION_ENKFBIASCORRECTION_H_
