/*
 * (C) Copyright 2026-2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_LOCALENSEMBLEDACONFIG_H_
#define OOPS_ASSIMILATION_LOCALENSEMBLEDACONFIG_H_

#include <algorithm>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "eckit/config/Configuration.h"
#include "eckit/config/LocalConfiguration.h"
#include "eckit/exception/Exceptions.h"
#include "oops/util/Logger.h"

namespace oops {
namespace localens {

/// The configuration of "local ensemble DA" in one place: the keys each section accepts, the
/// combinations of methods that work together, and a summary of the method in use. Called
/// once by the LocalEnsembleSolver constructor, before any H(x) is computed.
///
///   solver                 method                                  sections it reads
///   Deterministic LETKF    LETKF (Hunt et al. 2007)                 inflation, hybrid, scale
///                                                                   dependent localization, lpf
///   Deterministic GETKF    GETKF (Lei et al. 2018), model-space     the LETKF's + vertical
///                          vertical localization                    localization
///   LPF                    local particle filter (LNETF), alone or  lpf (+ the LETKF's)
///                          mixed with the LETKF transform
///   Stochastic LETKF/GETKF perturbed-observation variants           inflation (no extensions)
///   EAKF                   sequential EAKF (Anderson 2001)           sequential, inflation
///   QCEFF                  quantile-conserving filters (Anderson     sequential, qceff,
///                          2022, 2023)                              inflation

// -----------------------------------------------------------------------------

namespace detail {

inline size_t editDistance(const std::string & a, const std::string & b) {
  std::vector<size_t> d(b.size() + 1);
  for (size_t j = 0; j <= b.size(); ++j) d[j] = j;
  for (size_t i = 1; i <= a.size(); ++i) {
    size_t prev = d[0];
    d[0] = i;
    for (size_t j = 1; j <= b.size(); ++j) {
      const size_t cur = d[j];
      d[j] = std::min({d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] == b[j - 1] ? 0 : 1)});
      prev = cur;
    }
  }
  return d[b.size()];
}

/// Warns about the keys of \p conf that no solver reads (a misspelt key is otherwise ignored)
inline void warnUnknownKeys(const eckit::Configuration & conf, const std::string & where,
                            const std::vector<std::string> & known) {
  for (const std::string & key : conf.keys()) {
    if (std::find(known.begin(), known.end(), key) != known.end()) continue;
    std::string best;
    size_t dist = 1000;
    for (const std::string & k : known) {
      const size_t e = editDistance(key, k);
      if (e < dist) {
        dist = e;
        best = k;
      }
    }
    Log::warning() << "local ensemble DA: unknown key '" << where << key << "' is ignored"
                   << (dist <= 3 ? " (did you mean '" + where + best + "'?)" : std::string(""))
                   << std::endl;
  }
}

inline std::string yesNo(const bool b) {return b ? "yes" : "no";}

}  // namespace detail

// -----------------------------------------------------------------------------

/// Keys read by the solvers, by section of "local ensemble DA"
inline const std::map<std::string, std::vector<std::string>> & knownKeys() {
  static const std::map<std::string, std::vector<std::string>> keys = {
    {"", {"solver", "inflation", "vertical localization", "sparse localization",
          "check sparse localization", "local observation selection", "use linear observer",
          "use nerger regulation", "unperturbed obs ensemble member index",
          "inverse analysis error covariance decomposition method", "fortran ETKF",
          "cross validation", "hybrid", "scale dependent localization", "lpf", "sequential",
          "qceff", "enkf bias correction", "adaptive inflation"}},
    {"adaptive inflation", {"method", "initial mean", "initial sd", "damping", "lower bound",
                            "upper bound", "sd lower bound", "sd max change", "input mean",
                            "input sd", "output mean", "output sd"}},
    {"enkf bias correction", {"anchoring", "anchor obs spaces", "tile size",
                              "vertical localization"}},
    {"inflation", {"mult", "rtps", "rtpp"}},
    {"vertical localization", {"fraction of retained variance", "identity", "lengthscale",
                               "lengthscale units", "list of eigen vectors to read",
                               "normalize level variances", "read eigen vectors",
                               "write eigen vectors"}},
    {"local observation selection", {"criterion", "max nobs", "max nobs per obs space"}},
    {"cross validation", {"number of subensembles"}},
    {"hybrid", {"static members", "static perturbations", "static perturbation variables",
                "static covariance", "static sample size", "static sample seed",
                "static samples output", "remove perturbation mean", "update static part",
                "weight", "keep static part at weight 1",
                "adaptive weight", "weight sd", "weight file", "minimum weight", "scaling",
                "scaling obs spaces", "weight obs spaces", "estimation obs spaces",
                "estimation variances", "perturbation update", "modulate static members",
                "static vertical localization", "static localization method"}},
    {"scale dependent localization", {"bands", "localization method", "perturbation update",
                                      "residual inflation"}},
    {"lpf", {"hybrid alpha", "target effective size", "max tempering steps", "limit last step",
             "random seed", "vertical localization", "two-stage"}},
    {"lpf.two-stage", {"obs spaces", "selection", "min fraction at minimum", "skewness",
                       "horizontal cutoff"}},
    {"sequential", {"observation order", "horizontal cutoff", "probit regression",
                    "state transform", "state bounds", "sampling error correction"}},
    {"sequential.sampling error correction", {"table file"}},
    {"qceff", {"default", "obs spaces", "quadrature points"}},
  };
  return keys;
}

// -----------------------------------------------------------------------------

/// Checks the keys and the combination of methods of "local ensemble DA" in \p config (the
/// application's configuration): unknown keys give warnings, combinations that do not work
/// give an error saying what to change.
inline void checkConfiguration(const eckit::Configuration & config) {
  if (!config.has("local ensemble DA")) return;
  const eckit::LocalConfiguration led(config, "local ensemble DA");
  for (const auto & sec : knownKeys()) {
    if (sec.first.empty()) {
      detail::warnUnknownKeys(led, "", sec.second);
    } else if (led.has(sec.first)) {
      const eckit::LocalConfiguration sub(led, sec.first);
      detail::warnUnknownKeys(sub, sec.first + ".", sec.second);
    }
  }

  const std::string solver = led.getString("solver", "");
  const bool sequential = (solver == "EAKF" || solver == "QCEFF");
  const bool stochastic = (solver == "Stochastic LETKF" || solver == "Stochastic GETKF");
  const bool sparse = led.getBool("sparse localization", false);
  const bool nerger = led.getBool("use nerger regulation", false);
  auto fail = [&](const std::string & msg) {
    throw eckit::BadValue("local ensemble DA (solver: " + solver + "): " + msg, Here());
  };

  const std::vector<std::string> exts{"hybrid", "scale dependent localization", "lpf"};
  for (const std::string & ext : exts) {
    if (!led.has(ext)) continue;
    if (ext == std::string("hybrid") && solver == "EAKF") {
      // hybrid EAKF (DART, El Gharamti 2021): blended variance and regression
      const eckit::LocalConfiguration h(led, "hybrid");
      if (led.getBool("sequential.probit regression", false)) {
        fail("'hybrid' does not work with 'sequential.probit regression'");
      }
      for (const std::string k : {"static localization method", "modulate static members",
                                  "static vertical localization"}) {
        if (h.has(k)) fail("'hybrid." + k + "' is not used by the EAKF; remove it");
      }
      if (h.getString("perturbation update", "ensemble") != "ensemble") {
        fail("'hybrid.perturbation update' must be 'ensemble' with the EAKF");
      }
      continue;
    }
    if (sequential || stochastic) {
      fail("'" + ext + "' works with the Deterministic LETKF and GETKF (and LPF) only; "
           "remove it or change the solver" +
           std::string(ext == "hybrid" ? " (the EAKF also takes 'hybrid')" : ""));
    }
    if (nerger && ext != std::string("hybrid")) {
      fail("'" + ext + "' does not work with 'use nerger regulation'");
    }
  }
  if (led.has("cross validation") && solver == "Deterministic GETKF") {
    // the splitter is set up (for the Stochastic GETKF, which shares the constructor), but
    // the deterministic weights do not use it: the analysis would be without cross validation
    fail("'cross validation' is not implemented in the Deterministic GETKF; use the "
         "Stochastic GETKF or the Deterministic LETKF, or remove it");
  }
  if (led.has("local observation selection") && !sparse) {
    fail("'local observation selection' needs 'sparse localization: true'");
  }
  if (led.has("lpf") && led.has("lpf.two-stage")) {
    if (solver == "LPF") {
      fail("'lpf.two-stage' is for the Deterministic LETKF and GETKF; with solver LPF use "
           "'lpf.hybrid alpha'");
    }
    if (!sparse) fail("'lpf.two-stage' needs 'sparse localization: true'");
    if (led.has("lpf.hybrid alpha")) {
      fail("'lpf.hybrid alpha' (blend of the analyses) and 'lpf.two-stage' exclude each other");
    }
    if (led.getString("scale dependent localization.perturbation update", "full") == "bands") {
      fail("'lpf.two-stage' does not work with 'scale dependent localization.perturbation "
           "update: bands'");
    }
  }
  if (!sequential && (led.has("sequential") || led.has("qceff"))) {
    Log::warning() << "local ensemble DA: 'sequential' and 'qceff' are read by the EAKF and "
                   << "QCEFF solvers only; ignored with solver " << solver << std::endl;
  }
  if (solver == "EAKF" && led.has("qceff")) {
    Log::warning() << "local ensemble DA: 'qceff' is ignored by the EAKF (use solver: QCEFF)"
                   << std::endl;
  }
  if (led.has("vertical localization") && solver.find("GETKF") == std::string::npos) {
    Log::warning() << "local ensemble DA: 'vertical localization' is read by the GETKF only; "
                   << "with solver " << solver << " localize vertically in 'obs localizations'"
                   << std::endl;
  }
}

// -----------------------------------------------------------------------------

/// One block that says which method the configuration selects
inline std::string summary(const eckit::Configuration & config) {
  std::ostringstream os;
  if (!config.has("local ensemble DA")) return "";
  const eckit::LocalConfiguration led(config, "local ensemble DA");
  const std::string solver = led.getString("solver", "");
  const bool sequential = (solver == "EAKF" || solver == "QCEFF");
  os << "Local ensemble DA configuration" << std::endl;
  os << "  solver        : " << solver;
  if (solver.find("GETKF") != std::string::npos && led.has("vertical localization")) {
    const eckit::LocalConfiguration vl(led, "vertical localization");
    os << " (model-space vertical localization";
    if (vl.has("lengthscale")) {
      os << ", lengthscale " << vl.getDouble("lengthscale") << " "
         << vl.getString("lengthscale units", "");
    }
    if (vl.has("fraction of retained variance")) {
      os << ", retained variance " << vl.getDouble("fraction of retained variance");
    }
    os << ")";
  }
  os << std::endl;

  os << "  localization  : " << (led.getBool("sparse localization", false) ? "sparse" : "dense");
  if (led.has("local observation selection")) {
    const eckit::LocalConfiguration sel(led, "local observation selection");
    os << "; observation selection by " << sel.getString("criterion", "localization");
    if (sel.has("max nobs")) os << ", max " << sel.getInt("max nobs");
    if (sel.has("max nobs per obs space")) os << ", limits per obs space";
  }
  os << std::endl;

  const eckit::LocalConfiguration infl = led.has("inflation") ?
      eckit::LocalConfiguration(led, "inflation") : eckit::LocalConfiguration();
  os << "  inflation     : mult " << infl.getDouble("mult", 1.0) << ", rtps "
     << infl.getDouble("rtps", 0.0) << ", rtpp " << infl.getDouble("rtpp", 0.0) << std::endl;

  // EnKF bias correction: observers with "obs bias.enkf bc"
  if (config.has("observations.observers")) {
    std::vector<std::string> bc;
    for (const eckit::LocalConfiguration & ob :
         config.getSubConfigurations("observations.observers")) {
      if (ob.has("obs bias.enkf bc")) bc.push_back(ob.getString("obs space.name", "?"));
    }
    os << "  EnKF bias c.  : ";
    if (bc.empty()) os << "off";
    for (size_t k = 0; k < bc.size(); ++k) os << (k ? ", " : "") << bc[k];
    if (!bc.empty()) {
      const eckit::LocalConfiguration ebc = led.has("enkf bias correction") ?
          eckit::LocalConfiguration(led, "enkf bias correction") : eckit::LocalConfiguration();
      os << " (anchoring " << detail::yesNo(ebc.getBool("anchoring", true));
      if (ebc.has("anchor obs spaces")) {
        const std::vector<std::string> an = ebc.getStringVector("anchor obs spaces");
        os << ": ";
        for (size_t k = 0; k < an.size(); ++k) os << (k ? ", " : "") << an[k];
      }
      os << ", tile size " << ebc.getDouble("tile size", 0.0) << " m, vertical localization "
         << detail::yesNo(ebc.getBool("vertical localization", true)) << ")";
    }
    os << std::endl;
  }

  if (sequential) {
    const eckit::LocalConfiguration seq = led.has("sequential") ?
        eckit::LocalConfiguration(led, "sequential") : eckit::LocalConfiguration();
    os << "  sequential    : observation order " << seq.getString("observation order", "as read")
       << ", horizontal cutoff " << seq.getDouble("horizontal cutoff", 0.0) << " m"
       << ", probit regression " << detail::yesNo(seq.getBool("probit regression", false));
    if (seq.getBool("probit regression", false)) {
      os << " (state transform " << seq.getString("state transform", "rank histogram") << ")";
    }
    os << std::endl;
    if (led.has("hybrid")) {
      const eckit::LocalConfiguration h(led, "hybrid");
      os << "  hybrid B      : blended EAKF variance and regression (static part "
         << (h.getBool("update static part", true) ? "updated" : "not updated, DART") << "), "
         << "weight " << h.getDouble("weight", 0.5)
         << (h.getBool("adaptive weight", false) ? " (adaptive)" : " (fixed)") << std::endl;
    }
    if (solver == "QCEFF") {
      const eckit::LocalConfiguration q = led.has("qceff") ?
          eckit::LocalConfiguration(led, "qceff") : eckit::LocalConfiguration();
      const std::string def = q.has("default") ?
          eckit::LocalConfiguration(q, "default").getString("prior", "rank histogram") :
          std::string("rank histogram");
      os << "  QCEFF priors  : default " << def;
      if (q.has("obs spaces")) {
        for (const eckit::LocalConfiguration & s : q.getSubConfigurations("obs spaces")) {
          os << "; " << s.getString("name", "?") << ": " << s.getString("prior", "rank histogram");
          if (s.has("lower bound")) os << " (lower bound " << s.getDouble("lower bound") << ")";
        }
      }
      os << std::endl;
    }
    return os.str();
  }

  os << "  hybrid B      : ";
  if (led.has("hybrid")) {
    const eckit::LocalConfiguration h(led, "hybrid");
    os << (h.has("static members") ? std::string("static members") :
           h.has("static perturbations") ? std::string("static perturbations") :
           "static covariance (" + std::to_string(h.getInt("static sample size", 0)) +
           " samples drawn)")
       << ", weight " << h.getDouble("weight", 0.5)
       << (h.getBool("adaptive weight", false) ? " (adaptive)" : " (fixed)")
       << ", scaling " << (h.getDouble("scaling", 1.0) < 0.0 ? std::string("estimated") :
                           std::to_string(h.getDouble("scaling", 1.0)))
       << ", perturbation update " << h.getString("perturbation update", "ensemble");
    if (h.has("static localization method")) {
      os << ", static localization " << h.getString("static localization method");
    }
  } else {
    os << "off";
  }
  os << std::endl;

  os << "  SDL           : ";
  if (led.has("scale dependent localization")) {
    const eckit::LocalConfiguration s(led, "scale dependent localization");
    const std::vector<eckit::LocalConfiguration> bands = s.getSubConfigurations("bands");
    os << bands.size() << " band(s)";
    for (size_t b = 0; b < bands.size(); ++b) {
      os << (b == 0 ? " (" : ", ") << bands[b].getString("name", "?");
    }
    os << (bands.empty() ? "" : ")") << ", method " << s.getString("localization method", "Z")
       << ", perturbation update " << s.getString("perturbation update", "full");
  } else {
    os << "off";
  }
  os << std::endl;

  os << "  particle filt.: ";
  if (led.has("lpf") || solver == "LPF") {
    const eckit::LocalConfiguration p = led.has("lpf") ?
        eckit::LocalConfiguration(led, "lpf") : eckit::LocalConfiguration();
    if (p.has("two-stage")) {
      const eckit::LocalConfiguration t(p, "two-stage");
      os << "two-stage (PF first on ";
      if (t.has("obs spaces")) {
        const std::vector<std::string> sp = t.getStringVector("obs spaces");
        for (size_t k = 0; k < sp.size(); ++k) os << (k ? ", " : "") << sp[k];
      } else {
        os << "all obs spaces";
      }
      os << ", selection " << t.getString("selection", "all") << ")";
    } else if (solver == "LPF") {
      os << "LPF solver, hybrid alpha " << p.getDouble("hybrid alpha", 1.0);
    } else {
      os << "blend of the analyses, hybrid alpha " << p.getDouble("hybrid alpha", 1.0);
    }
    os << ", target Neff/N " << p.getDouble("target effective size", 0.5) << ", "
       << p.getInt("max tempering steps", 5) << " tempering steps, weights "
       << (p.has("vertical localization") ? "per model level" : "per grid point");
  } else {
    os << "off";
  }
  os << std::endl;
  return os.str();
}

// -----------------------------------------------------------------------------

}  // namespace localens
}  // namespace oops

#endif  // OOPS_ASSIMILATION_LOCALENSEMBLEDACONFIG_H_
