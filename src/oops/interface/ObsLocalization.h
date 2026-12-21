/*
 * (C) Copyright 2020-2025 UCAR
 *
 * This software is licensed under the terms of the Apache Licence Version 2.0
 * which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
 */

#pragma once

#include <memory>
#include <ostream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#include <boost/noncopyable.hpp>

#include "eckit/config/Configuration.h"
#include "oops/base/ObsVector.h"
#include "oops/interface/GeometryIterator.h"
#include "oops/interface/ObsSpace.h"
#include "oops/util/Printable.h"

namespace oops {

namespace detail {
/// MODEL::ObsLocalization has computeLocalizationSparse (e.g. UFO); other models use the dense
/// form only
template <typename T, typename IT, typename = void>
struct HasSparseObsLocalization : std::false_type {};
template <typename T, typename IT>
struct HasSparseObsLocalization<T, IT, std::void_t<decltype(
    std::declval<const T &>().computeLocalizationSparse(
        std::declval<const IT &>(), std::declval<std::vector<size_t> &>(),
        std::declval<std::vector<double> &>(), true, std::declval<size_t &>()))>>
  : std::true_type {};

/// MODEL::ObsLocalization has computeLocalizationSparseAt (sparse form at any location)
template <typename T, typename = void>
struct HasSparseObsLocalizationAt : std::false_type {};
template <typename T>
struct HasSparseObsLocalizationAt<T, std::void_t<decltype(
    std::declval<const T &>().computeLocalizationSparseAt(
        std::declval<const eckit::geometry::Point3 &>(), std::declval<std::vector<size_t> &>(),
        std::declval<std::vector<double> &>(), true, std::declval<size_t &>()))>>
  : std::true_type {};

/// MODEL::ObsLocalization has verticalCoordinate (e.g. UFO)
template <typename T, typename = void>
struct HasObsVerticalCoordinate : std::false_type {};
template <typename T>
struct HasObsVerticalCoordinate<T, std::void_t<decltype(
    std::declval<const T &>().verticalCoordinate(size_t(0), std::declval<double &>()))>>
  : std::true_type {};
}  // namespace detail

template<typename MODEL, typename OBS>
class ObsLocalization : public util::Printable,
                        private boost::noncopyable {
  typedef typename MODEL::ObsLocalization     ObsLocalization_;
  typedef GeometryIterator<MODEL>    Iterator_;
  typedef ObsVector<OBS>             ObsVector_;
  typedef ObsSpace<OBS>              ObsSpace_;

 public:
  ObsLocalization(const eckit::Configuration &, const ObsSpace_ &);
  ~ObsLocalization();

  void computeLocalization(const Iterator_ &, ObsVector_ &) const;
  double computeLocalization(const eckit::geometry::Point3 &,
                             const eckit::geometry::Point3 &) const;

  /// Sparse form: the local observations of \p giter as ObsVector element indices (increasing)
  /// and their factors; \p select: first localization of the obs space (fill the list), else
  /// filter it and multiply the factors; \p size: length of the dense vector. Returns false if
  /// the model's localization has no sparse form (the caller uses the dense form).
  bool computeLocalizationSparse(const Iterator_ & giter, std::vector<size_t> & index,
                                 std::vector<double> & value, bool select, size_t & size) const {
    util::Timer timer(name_, "computeLocalizationSparse");
    return sparse(giter, index, value, select, size,
                  detail::HasSparseObsLocalization<ObsLocalization_,
                                                   typename MODEL::GeometryIterator>{});
  }

  /// Vertical coordinate of ObsVector element \p jelement for the sequential solvers (third
  /// coordinate of the observation's location); false if the localization has none
  /// Sparse form at a model-space location (lon, lat, vertical coordinate) instead of a grid
  /// point, e.g. the upstream point of EFSO's moving localization. False if not available.
  bool computeLocalizationSparseAt(const eckit::geometry::Point3 & point,
                                   std::vector<size_t> & index, std::vector<double> & value,
                                   bool select, size_t & size) const {
    util::Timer timer(name_, "computeLocalizationSparseAt");
    return sparseAt(point, index, value, select, size,
                    detail::HasSparseObsLocalizationAt<ObsLocalization_>{});
  }

  bool verticalCoordinate(const size_t jelement, double & vcoord) const {
    return vertical(jelement, vcoord, detail::HasObsVerticalCoordinate<ObsLocalization_>{});
  }

 private:
  bool sparseAt(const eckit::geometry::Point3 & point, std::vector<size_t> & index,
                std::vector<double> & value, bool select, size_t & size, std::true_type) const {
    return obsloc_->computeLocalizationSparseAt(point, index, value, select, size);
  }
  bool sparseAt(const eckit::geometry::Point3 &, std::vector<size_t> &, std::vector<double> &,
                bool, size_t &, std::false_type) const {
    return false;
  }

  bool vertical(const size_t jelement, double & vcoord, std::true_type) const {
    return obsloc_->verticalCoordinate(jelement, vcoord);
  }
  bool vertical(const size_t, double &, std::false_type) const {return false;}

  bool sparse(const Iterator_ & giter, std::vector<size_t> & index, std::vector<double> & value,
              bool select, size_t & size, std::true_type) const {
    return obsloc_->computeLocalizationSparse(giter.geometryiter(), index, value, select, size);
  }
  bool sparse(const Iterator_ &, std::vector<size_t> &, std::vector<double> &, bool, size_t &,
              std::false_type) const {
    return false;
  }

  void print(std::ostream &) const override;

  std::string name_;
  std::unique_ptr<ObsLocalization_> obsloc_;
};

// -----------------------------------------------------------------------------

template<typename MODEL, typename OBS>
ObsLocalization<MODEL, OBS>::ObsLocalization(const eckit::Configuration & config,
                                             const ObsSpace_ & os)
  : name_("oops::ObsLocalization::"+os.obsname()), obsloc_()
{
  Log::trace() << "ObsLocalization<OBS>::ObsLocalization start" << std::endl;
  util::Timer timer(name_, "ObsLocalization");
  obsloc_.reset(new ObsLocalization_(config, os.obsspace()));
  Log::trace() << "ObsLocalization<OBS>::ObsLocalization done" << std::endl;
}

// -----------------------------------------------------------------------------

template<typename MODEL, typename OBS>
ObsLocalization<MODEL, OBS>::~ObsLocalization() {
  Log::trace() << "ObsLocalization<OBS>::~ObsLocalization start" << std::endl;
  util::Timer timer(name_, "~ObsLocalization");
  obsloc_.reset();
  Log::trace() << "ObsLocalization<OBS>::~ObsLocalization done" << std::endl;
}

// -----------------------------------------------------------------------------

template<typename MODEL, typename OBS>
void ObsLocalization<MODEL, OBS>::computeLocalization(const Iterator_ & giter,
                                                      ObsVector_ & loc) const {
  Log::trace() << "ObsLocalization<OBS>::computeLocalization start" << std::endl;
  util::Timer timer(name_, "computeLocalization");
  obsloc_->computeLocalization(giter.geometryiter(), loc.obsvector());
  Log::trace() << "ObsLocalization<OBS>::computeLocalization done" << std::endl;
}

// -----------------------------------------------------------------------------

template<typename MODEL, typename OBS>
double ObsLocalization<MODEL, OBS>::computeLocalization(
      const eckit::geometry::Point3 & point1,
      const eckit::geometry::Point3 & point2) const {
  // called per pair of points (sequential solvers, LPF per level): no timer or trace here
  return obsloc_->computeLocalization(point1, point2);
}

// -----------------------------------------------------------------------------

template<typename MODEL, typename OBS>
void ObsLocalization<MODEL, OBS>::print(std::ostream & os) const {
  Log::trace() << "ObsLocalization<OBS>::print starting" << std::endl;
  util::Timer timer(name_, "print");
  os << *obsloc_;
  Log::trace() << "ObsLocalization<OBS>::print done" << std::endl;
}

// -----------------------------------------------------------------------------

}  // namespace oops
