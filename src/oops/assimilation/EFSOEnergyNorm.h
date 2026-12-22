/*
 * (C) Copyright 2026 UCAR.
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#ifndef OOPS_ASSIMILATION_EFSOENERGYNORM_H_
#define OOPS_ASSIMILATION_EFSOENERGYNORM_H_

#include <algorithm>
#include <cmath>
#include <map>
#include <string>
#include <vector>

#include "atlas/array.h"
#include "atlas/field.h"
#include "eckit/exception/Exceptions.h"
#include "eckit/mpi/Comm.h"

namespace oops {
namespace efso {

/// \brief Total-energy norm of EFSO (Ehrendorfer et al. 1999), the weights computed from the
/// geometry and a pressure field instead of read from a file:
///
///   J = 1/2 sum_c sum_l w_c w_l [u^2 + v^2 + cp/Tr T^2 + eps L^2/(cp Tr) q^2]
///       + 1/2 sum_c w_c Rd Tr/pr^2 ps^2
///
/// w_c: the cell's share of the area (of the region, if given; owned points only), w_l: the
/// layer's share of the column mass (pressure thickness; layers above the top pressure left
/// out). J is a mass-weighted mean energy per unit mass (J/kg). The weights hold C, without
/// the 1/2 (the EFSO application applies it).
struct EnergyNorm {
  static constexpr double cp = 1005.7;     ///< J/kg/K
  static constexpr double rd = 287.05;     ///< J/kg/K
  static constexpr double lv = 2.5e6;      ///< J/kg

  double referenceTemperature = 280.0;     ///< K
  double referencePressure = 1.0e5;        ///< Pa
  double moistWeight = 1.0;                ///< eps (0: dry norm)
  std::vector<double> region;              ///< [south, north, west, east] degrees, or empty
  double topPressure = 0.0;                ///< Pa: layers with a lower pressure get no weight
  /// increment variable -> kind ("u", "v", "T", "q", "ps"); other variables get weight 0
  std::map<std::string, std::string> kinds;

  /// Energy per squared unit of a kind (J/kg), without the 1/2
  double coefficient(const std::string & kind) const {
    if (kind == "u" || kind == "v") return 1.0;
    if (kind == "T") return cp / referenceTemperature;
    if (kind == "q") return moistWeight * lv * lv / (cp * referenceTemperature);
    if (kind == "ps") return rd * referenceTemperature /
                             (referencePressure * referencePressure);
    throw eckit::BadValue("efso total energy: unknown kind " + kind, Here());
  }
};

namespace detail {

/// value (jp, jl) of a rank-1 or rank-2 field, float or double
inline double fieldValue(const atlas::Field & f, size_t jp, size_t jl = 0) {
  if (f.rank() == 1) {
    if (f.datatype() == atlas::array::DataType::kind<double>()) {
      return atlas::array::make_view<double, 1>(f)(jp);
    }
    return atlas::array::make_view<float, 1>(f)(jp);
  }
  if (f.datatype() == atlas::array::DataType::kind<double>()) {
    return atlas::array::make_view<double, 2>(f)(jp, jl);
  }
  return atlas::array::make_view<float, 2>(f)(jp, jl);
}

inline size_t fieldLevels(const atlas::Field & f) {
  return f.rank() == 1 ? 1 : static_cast<size_t>(f.shape(1));
}

inline bool inRegion(double lon, double lat, const std::vector<double> & region) {
  if (region.empty()) return true;
  auto wrap = [](double x) {return std::fmod(std::fmod(x, 360.0) + 360.0, 360.0);};
  const double south = region[0], north = region[1];
  const double west = wrap(region[2]), east = wrap(region[3]);
  const double lo = wrap(lon);
  const bool inLon = west <= east ? (lo >= west && lo <= east) : (lo >= west || lo <= east);
  return lat >= south && lat <= north && inLon;
}

}  // namespace detail

/// \brief Fills \p weights (the fields of an increment's toFieldSet: one per increment variable,
/// shape (points, levels)) with the total-energy weights.
/// \p area: cell area per point; \p owned (optional, 1 = owned): points counted in the area
/// sum, the others (halo) get weights too; \p lonlat (degrees, needed with a region);
/// \p pressure: layer pressure (Pa) per point and level, the levels of the 3-D variables.
inline void fillEnergyWeights(atlas::FieldSet & weights, const atlas::Field & area,
                              const atlas::Field * owned, const atlas::Field * lonlat,
                              const atlas::Field & pressure, const EnergyNorm & norm,
                              const eckit::mpi::Comm & comm) {
  if (!norm.region.empty() && norm.region.size() != 4) {
    throw eckit::UserError("efso total energy: region is [south, north, west, east]", Here());
  }
  if (!norm.region.empty() && lonlat == nullptr) {
    throw eckit::UserError("efso total energy: a region needs the longitudes and latitudes "
                           "of the geometry", Here());
  }
  const size_t npts = static_cast<size_t>(area.shape(0));
  const size_t nlev = detail::fieldLevels(pressure);
  if (static_cast<size_t>(pressure.shape(0)) != npts) {
    throw eckit::BadValue("efso total energy: the pressure field has " +
                          std::to_string(pressure.shape(0)) + " points, the area " +
                          std::to_string(npts), Here());
  }
  if (nlev < 2) {
    throw eckit::BadValue("efso total energy: the pressure field needs several levels", Here());
  }

  // ---- column weights: area share (owned points of the region, all tasks) ----
  std::vector<double> wc(npts, 0.0);
  double total = 0.0;
  for (size_t jp = 0; jp < npts; ++jp) {
    bool inside = true;
    if (!norm.region.empty()) {
      const auto ll = atlas::array::make_view<double, 2>(*lonlat);
      inside = detail::inRegion(ll(jp, 0), ll(jp, 1), norm.region);
    }
    if (!inside) continue;
    wc[jp] = detail::fieldValue(area, jp);
    const bool own = owned == nullptr ||
        atlas::array::make_view<int, 2>(*owned)(jp, 0) != 0;
    if (own) total += wc[jp];
  }
  comm.allReduceInPlace(total, eckit::mpi::sum());
  if (!(total > 0.0)) {
    throw eckit::UserError("efso total energy: no grid points (or zero area) in the region",
                           Here());
  }
  for (double & w : wc) w /= total;

  // ---- layer weights: share of the column mass from the pressure thickness ----
  std::vector<double> wl(npts * nlev, 0.0);
  std::vector<double> half(nlev + 1);
  for (size_t jp = 0; jp < npts; ++jp) {
    auto p = [&](size_t jl) {return detail::fieldValue(pressure, jp, jl);};
    for (size_t jl = 1; jl < nlev; ++jl) half[jl] = 0.5 * (p(jl) + p(jl - 1));
    // edges extrapolated, not below 0 (either level order: MPAS fieldsets are top first)
    half[0] = std::max(1.5 * p(0) - 0.5 * p(1), 0.0);
    half[nlev] = std::max(1.5 * p(nlev - 1) - 0.5 * p(nlev - 2), 0.0);
    double sum = 0.0;
    for (size_t jl = 0; jl < nlev; ++jl) {
      const double layer = p(jl) >= norm.topPressure ? std::abs(half[jl + 1] - half[jl]) : 0.0;
      wl[jp * nlev + jl] = layer;
      sum += layer;
    }
    for (size_t jl = 0; jl < nlev; ++jl) {
      wl[jp * nlev + jl] = sum > 0.0 ? wl[jp * nlev + jl] / sum : 0.0;
    }
  }

  // ---- the weights of each increment variable ----
  for (atlas::Field & field : weights) {
    const auto it = norm.kinds.find(field.name());
    const size_t levels = detail::fieldLevels(field);
    if (static_cast<size_t>(field.shape(0)) != npts) {
      throw eckit::BadValue("efso total energy: " + field.name() + " has " +
                            std::to_string(field.shape(0)) + " points, the geometry " +
                            std::to_string(npts), Here());
    }
    const std::string kind = it == norm.kinds.end() ? "" : it->second;
    if (!kind.empty() && kind != "ps" && levels != nlev) {
      throw eckit::BadValue("efso total energy: " + field.name() + " (" + kind + ") has " +
                            std::to_string(levels) + " levels, the pressure field " +
                            std::to_string(nlev), Here());
    }
    if (kind == "ps" && levels != 1) {
      throw eckit::BadValue("efso total energy: " + field.name() + " (surface pressure) has " +
                            std::to_string(levels) + " levels", Here());
    }
    const double coef = kind.empty() ? 0.0 : norm.coefficient(kind);
    auto value = [&](size_t jp, size_t jl) {
      if (kind.empty()) return 0.0;
      return kind == "ps" ? coef * wc[jp] : coef * wc[jp] * wl[jp * nlev + jl];
    };
    if (field.rank() == 1) {
      if (field.datatype() == atlas::array::DataType::kind<double>()) {
        auto v = atlas::array::make_view<double, 1>(field);
        for (size_t jp = 0; jp < npts; ++jp) v(jp) = value(jp, 0);
      } else {
        auto v = atlas::array::make_view<float, 1>(field);
        for (size_t jp = 0; jp < npts; ++jp) v(jp) = static_cast<float>(value(jp, 0));
      }
    } else if (field.datatype() == atlas::array::DataType::kind<double>()) {
      auto v = atlas::array::make_view<double, 2>(field);
      for (size_t jp = 0; jp < npts; ++jp) {
        for (size_t jl = 0; jl < levels; ++jl) v(jp, jl) = value(jp, jl);
      }
    } else {
      auto v = atlas::array::make_view<float, 2>(field);
      for (size_t jp = 0; jp < npts; ++jp) {
        for (size_t jl = 0; jl < levels; ++jl) v(jp, jl) = static_cast<float>(value(jp, jl));
      }
    }
  }
}

}  // namespace efso
}  // namespace oops

#endif  // OOPS_ASSIMILATION_EFSOENERGYNORM_H_
