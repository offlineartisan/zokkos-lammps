// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#include "fix_nve.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "respa.h"
#include "update.h"

#include <cstddef>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixNVE::FixNVE(LAMMPS *lmp, int narg, char **arg) : Fix(lmp, narg, arg), step_respa(nullptr)
{
  if (!utils::strmatch(style,"^nve/sphere") && narg < 3)
    utils::missing_cmd_args(FLERR, fmt::format("fix {}", style), error);

  auto plain_style = utils::strip_style_suffix(style, lmp);
  if (utils::strmatch(plain_style, "^nve$") && narg > 3)
    error->all(FLERR, 3, "Unsupported additional arguments for fix {}", style);

  dynamic_group_allow = 1;
  time_integrate = 1;
}

/* ---------------------------------------------------------------------- */

int FixNVE::setmask()
{
  int mask = 0;
  mask |= INITIAL_INTEGRATE;
  mask |= FINAL_INTEGRATE;
  mask |= INITIAL_INTEGRATE_RESPA;
  mask |= FINAL_INTEGRATE_RESPA;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixNVE::init()
{
  dtv = update->dt;
  dtf = 0.5 * update->dt * force->ftm2v;

  if (utils::strmatch(update->integrate_style,"^respa"))
    step_respa = (dynamic_cast<Respa *>(update->integrate))->step;
}

/* ----------------------------------------------------------------------
   allow for both per-type and per-atom mass
------------------------------------------------------------------------- */

void FixNVE::initial_integrate(int /*vflag*/)
{
  // update v and x of atoms in group

  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;
  if (nlocal <= 0) return;

  double * _noalias x0 = atom->x[0];
  double * _noalias v0 = atom->v[0];
  const double * _noalias f0 = atom->f[0];
  const int * _noalias mask = atom->mask;
  const int gbit = groupbit;
  const double dtf_loc = dtf;
  const double dtv_loc = dtv;
  const double * _noalias rmass = atom->rmass;

  if (rmass) {
    for (int i = 0; i < nlocal; i++) {
      if (mask[i] & gbit) {
        const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
        const double dtfm = dtf_loc / rmass[i];
        const double vx = v0[i3] + dtfm * f0[i3];
        const double vy = v0[i3 + 1] + dtfm * f0[i3 + 1];
        const double vz = v0[i3 + 2] + dtfm * f0[i3 + 2];
        v0[i3] = vx;
        v0[i3 + 1] = vy;
        v0[i3 + 2] = vz;
        x0[i3] += dtv_loc * vx;
        x0[i3 + 1] += dtv_loc * vy;
        x0[i3 + 2] += dtv_loc * vz;
      }
    }

  } else {
    const double * _noalias mass = atom->mass;
    const int * _noalias type = atom->type;
    const int ntypes = atom->ntypes;
    const int *mass_setflag = atom->mass_setflag;
    constexpr int kMaxCachedTypes = 64;

    if (ntypes == 1 && (!mass_setflag || mass_setflag[1])) {
      const double dtfm = dtf_loc / mass[1];
      for (int i = 0; i < nlocal; i++) {
        if (mask[i] & gbit) {
          const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
          const double vx = v0[i3] + dtfm * f0[i3];
          const double vy = v0[i3 + 1] + dtfm * f0[i3 + 1];
          const double vz = v0[i3 + 2] + dtfm * f0[i3 + 2];
          v0[i3] = vx;
          v0[i3 + 1] = vy;
          v0[i3 + 2] = vz;
          x0[i3] += dtv_loc * vx;
          x0[i3 + 1] += dtv_loc * vy;
          x0[i3 + 2] += dtv_loc * vz;
        }
      }
    } else if (ntypes > 1 && ntypes <= kMaxCachedTypes) {
      double dtfm_tab[kMaxCachedTypes + 1];
      dtfm_tab[0] = 0.0;
      for (int t = 1; t <= ntypes; t++) {
        dtfm_tab[t] = (!mass_setflag || mass_setflag[t]) ? (dtf_loc / mass[t]) : 0.0;
      }
      for (int i = 0; i < nlocal; i++) {
        if (mask[i] & gbit) {
          const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
          const double dtfm = dtfm_tab[type[i]];
          const double vx = v0[i3] + dtfm * f0[i3];
          const double vy = v0[i3 + 1] + dtfm * f0[i3 + 1];
          const double vz = v0[i3 + 2] + dtfm * f0[i3 + 2];
          v0[i3] = vx;
          v0[i3 + 1] = vy;
          v0[i3 + 2] = vz;
          x0[i3] += dtv_loc * vx;
          x0[i3 + 1] += dtv_loc * vy;
          x0[i3 + 2] += dtv_loc * vz;
        }
      }
    } else {
      for (int i = 0; i < nlocal; i++) {
        if (mask[i] & gbit) {
          const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
          const double dtfm = dtf_loc / mass[type[i]];
          const double vx = v0[i3] + dtfm * f0[i3];
          const double vy = v0[i3 + 1] + dtfm * f0[i3 + 1];
          const double vz = v0[i3 + 2] + dtfm * f0[i3 + 2];
          v0[i3] = vx;
          v0[i3 + 1] = vy;
          v0[i3 + 2] = vz;
          x0[i3] += dtv_loc * vx;
          x0[i3 + 1] += dtv_loc * vy;
          x0[i3 + 2] += dtv_loc * vz;
        }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixNVE::final_integrate()
{
  // update v of atoms in group

  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;
  if (nlocal <= 0) return;

  double * _noalias v0 = atom->v[0];
  const double * _noalias f0 = atom->f[0];
  const int * _noalias mask = atom->mask;
  const int gbit = groupbit;
  const double dtf_loc = dtf;
  const double * _noalias rmass = atom->rmass;

  if (rmass) {
    for (int i = 0; i < nlocal; i++) {
      if (mask[i] & gbit) {
        const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
        const double dtfm = dtf_loc / rmass[i];
        v0[i3] += dtfm * f0[i3];
        v0[i3 + 1] += dtfm * f0[i3 + 1];
        v0[i3 + 2] += dtfm * f0[i3 + 2];
      }
    }

  } else {
    const double * _noalias mass = atom->mass;
    const int * _noalias type = atom->type;
    const int ntypes = atom->ntypes;
    const int *mass_setflag = atom->mass_setflag;
    constexpr int kMaxCachedTypes = 64;

    if (ntypes == 1 && (!mass_setflag || mass_setflag[1])) {
      const double dtfm = dtf_loc / mass[1];
      for (int i = 0; i < nlocal; i++) {
        if (mask[i] & gbit) {
          const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
          v0[i3] += dtfm * f0[i3];
          v0[i3 + 1] += dtfm * f0[i3 + 1];
          v0[i3 + 2] += dtfm * f0[i3 + 2];
        }
      }
    } else if (ntypes > 1 && ntypes <= kMaxCachedTypes) {
      double dtfm_tab[kMaxCachedTypes + 1];
      dtfm_tab[0] = 0.0;
      for (int t = 1; t <= ntypes; t++) {
        dtfm_tab[t] = (!mass_setflag || mass_setflag[t]) ? (dtf_loc / mass[t]) : 0.0;
      }
      for (int i = 0; i < nlocal; i++) {
        if (mask[i] & gbit) {
          const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
          const double dtfm = dtfm_tab[type[i]];
          v0[i3] += dtfm * f0[i3];
          v0[i3 + 1] += dtfm * f0[i3 + 1];
          v0[i3 + 2] += dtfm * f0[i3 + 2];
        }
      }
    } else {
      for (int i = 0; i < nlocal; i++) {
        if (mask[i] & gbit) {
          const ptrdiff_t i3 = static_cast<ptrdiff_t>(i) * 3;
          const double dtfm = dtf_loc / mass[type[i]];
          v0[i3] += dtfm * f0[i3];
          v0[i3 + 1] += dtfm * f0[i3 + 1];
          v0[i3 + 2] += dtfm * f0[i3 + 2];
        }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixNVE::initial_integrate_respa(int vflag, int ilevel, int /*iloop*/)
{
  dtv = step_respa[ilevel];
  dtf = 0.5 * step_respa[ilevel] * force->ftm2v;

  // innermost level - NVE update of v and x
  // all other levels - NVE update of v

  if (ilevel == 0) initial_integrate(vflag);
  else final_integrate();
}

/* ---------------------------------------------------------------------- */

void FixNVE::final_integrate_respa(int ilevel, int /*iloop*/)
{
  dtf = 0.5 * step_respa[ilevel] * force->ftm2v;
  final_integrate();
}

/* ---------------------------------------------------------------------- */

void FixNVE::reset_dt()
{
  dtv = update->dt;
  dtf = 0.5 * update->dt * force->ftm2v;
}
