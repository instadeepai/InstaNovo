from __future__ import annotations

import bisect
import os
import pickle
from dataclasses import dataclass

import numpy as np
import torch

from instanovo.__init__ import console
from instanovo.constants import CARBON_MASS_DELTA
from instanovo.types import KnapsackChart, MassArray
from instanovo.types.sequences import Token
from instanovo.utils.colorlogging import ColorLog
from instanovo.utils.device_handler import cuda_usable

logger = ColorLog(console, __name__).logger


@dataclass
class Knapsack:
    """A class that precomputes and stores a knapsack chart.

    Args:
        max_mass:
            The maximum mass up to which the chart is
            calculated.

        mass_scale:
            The scale in Daltons at which masses are
            calculated and rounded off. For example,
            a scale of 10000 would represent masses
            at a scale of 1e4 Da.

        residues:
            The list of residues that are considered
            in knapsack decoding. The order of this
            list is the inverse of `residue_indices`.

        residue_indices:
            A mapping from residues as strings
            to indices in the knapsack chart.
            This is the inverse of `residues`.

        masses:
            The set of realisable masses in ascending order.

        chart:
            The chart of realisable masses and residues that
            can lead to these masses.
            `chart[mass, residue]` is `True` if and only if
            a sequence of `mass` can be generated starting with
            the residue with index `residue`.
    """

    max_mass: float
    mass_scale: int
    max_isotope: int
    residues: list[Token]
    residue_indices: dict[str, int]
    masses: MassArray
    chart: KnapsackChart

    def save(self, path: str) -> None:
        """Save the knapsack file to a directory.

        Args:
            path:
                The path to the directory.

        Raises:
            FileExistsError: If the directory `path` already exists,
                this message raise an exception.
        """
        if os.path.exists(path):
            raise FileExistsError

        os.mkdir(path=path)
        parameters = (
            self.max_mass,
            self.mass_scale,
            self.max_isotope,
            self.residues,
            self.residue_indices,
        )
        pickle.dump(parameters, open(os.path.join(path, "parameters.pkl"), "wb"))
        np.save(os.path.join(path, "masses.npy"), self.masses)
        np.save(os.path.join(path, "chart.npy"), self.chart)

    @classmethod
    def construct_knapsack(
        cls,
        residue_masses: dict[str, float],
        residue_indices: dict[str, int],
        max_mass: float,
        mass_scale: int,
        max_isotope: int = 2,
        device: str | torch.device | None = None,
    ) -> Knapsack:
        """Construct a knapsack chart as a closure over a boolean mass array.

        The realisable masses are the seeds -- each positive residue mass, shifted by
        every negative residue mass (and 0) and by 0 to `max_isotope` 13C spacings --
        closed under adding any positive residue mass up to `max_mass`. The closure is
        computed a step at a time: each step adds every residue mass to the masses
        the previous step reached, as one shifted OR per residue over the whole mass
        axis, until a step reaches nothing new. The number of steps is the number of
        residues in the longest peptide that fits, so the work is a few hundred
        vectorised passes rather than one Python iteration per realisable mass and
        residue.

        `chart[m, r]` is set when `m - mass(r)` is realisable, and for the seeds of `r`.
        Columns of negative-mass residues are set everywhere.

        Seeds outside `[0, max_mass]` are skipped. A seed below zero is a residue
        lighter than the negative mass it is shifted by, such as a light N-terminal
        modification followed by a negative one. The decoder never reads a negative
        remaining mass from the chart, so no sequence it can complete passes through
        such a seed, and the chart covers non-negative masses only.

        Args:
            residue_masses:
                A mapping from considered residues
                to their masses.

            residue_indices:
                A mapping from residues to their columns in the chart.

            max_mass:
                The maximum mass up to which the chart is
                calculated.

            mass_scale:
                The scale in Daltons at which masses are
                calculated and rounded off. For example,
                a scale of 10000 would represent masses
                at a scale of 1e4 Da.

            max_isotope:
                The number of 13C spacings a seed may be shifted by.

            device:
                Where to compute the closure, the GPU when there is one by default.
                The chart is returned on the CPU either way.

        Returns:
            The knapsack.
        """
        if device is None:
            device = "cuda" if cuda_usable() else "cpu"

        # Convert the maximum mass to units of the mass scale
        scaled_max_mass = round(max_mass * mass_scale)

        logger.info("Scaling masses.")
        # Load residue information into appropriate data structures
        residues, scaled_residue_masses = [""], {}
        negative_residue_masses = [0.0]

        for residue, mass in residue_masses.items():
            residues.append(residue)
            if mass < 0:
                negative_residue_masses.append(mass)
            if abs(mass) > 0:
                scaled_residue_masses[residue] = round(mass * mass_scale)

        mass_dim = scaled_max_mass + 1
        residue_dim = max(residue_indices.values()) + 1
        chart = torch.zeros((mass_dim, residue_dim), dtype=torch.bool, device=device)

        logger.info("Initializing chart.")
        seeds = []
        for residue, mass in scaled_residue_masses.items():
            if mass < 0:
                chart[:, residue_indices[residue]] = True
                continue
            for negative_mass in negative_residue_masses:
                for isotope in range(0, max_isotope + 1, 1):
                    seed = mass + round((CARBON_MASS_DELTA * isotope + negative_mass) * mass_scale)
                    if not 0 <= seed <= scaled_max_mass:
                        continue
                    chart[seed, residue_indices[residue]] = True
                    seeds.append(seed)

        logger.info("Performing search.")
        # Realisable masses: index i is mass i.
        reached = torch.zeros(mass_dim, dtype=torch.bool, device=device)
        if seeds:
            reached[torch.tensor(seeds, device=device)] = True
        positive_masses = sorted({mass for mass in scaled_residue_masses.values() if mass > 0})
        frontier = reached.clone()
        while frontier.any():
            grown = torch.zeros_like(reached)
            for mass in positive_masses:
                grown[mass:] |= frontier[:-mass]
            frontier = grown & ~reached
            reached |= frontier

        for residue, mass in scaled_residue_masses.items():
            if not 0 < mass <= scaled_max_mass:
                continue
            # chart[c + mass] for every realisable c with c + mass <= max_mass.
            chart[mass:, residue_indices[residue]] |= reached[: mass_dim - mass]

        masses = torch.nonzero(reached).flatten().cpu().numpy()
        return cls(
            max_mass=max_mass,
            mass_scale=mass_scale,
            max_isotope=max_isotope,
            residues=residues,
            residue_indices=residue_indices,
            masses=masses,
            chart=chart.cpu().numpy(),
        )

    @classmethod
    def from_file(cls, path: str) -> Knapsack:
        """Load a knapsack saved to a directory.

        Args:
            path:
                The path to the directory.

        Returns:
            The knapsack saved there.
        """
        max_mass, mass_scale, max_isotope, residues, residue_indices = pickle.load(open(os.path.join(path, "parameters.pkl"), "rb"))
        masses = np.load(os.path.join(path, "masses.npy"))
        chart = np.load(os.path.join(path, "chart.npy"))
        return cls(
            max_mass=max_mass,
            mass_scale=mass_scale,
            max_isotope=max_isotope,
            residues=residues,
            residue_indices=residue_indices,
            masses=masses,
            chart=chart,
        )

    def get_feasible_masses(self, target_mass: float, tolerance_da: float) -> list[int]:
        """Find a set of feasible masses for a given target mass and tolerance using binary search.

        Args:
            target_mass:
                The masses to be decoded in Daltons.

            tolerance_da:
                The mass tolerance in Daltons.

        Returns:
            A list of feasible masses.
        """
        scaled_min_mass = round(self.mass_scale * (target_mass - tolerance_da))
        scaled_max_mass = round(self.mass_scale * (target_mass + tolerance_da))

        left_endpoint = bisect.bisect_right(self.masses, scaled_min_mass)
        right_endpoint = bisect.bisect_left(self.masses, scaled_max_mass)

        feasible_masses: list[int] = self.masses[left_endpoint:right_endpoint].tolist()
        return feasible_masses
