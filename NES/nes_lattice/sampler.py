from __future__ import annotations

from typing import Literal

from . import generic_sampler, toric_sampler, rank1_sampler

SamplerKind = Literal["generic", "toric"]
GenericMoveType = Literal["single_flip", "pair_flip"]


def _resolve_selection(
    *,
    sampler_kind: SamplerKind | None,
    move_type: str | None,
) -> tuple[SamplerKind, GenericMoveType]:
    """Resolve the new explicit sampler choice and the old move_type API.

    Backward compatibility:
      move_type='toric'       -> sampler_kind='toric'
      move_type='single_flip' -> sampler_kind='generic'
      move_type='pair_flip'   -> sampler_kind='generic'
    """
    if sampler_kind is None:
        if move_type == "toric":
            return "toric", "single_flip"
        if move_type in ("single_flip", "pair_flip"):
            return "generic", move_type
        raise ValueError(
            "Specify sampler_kind='generic' or 'toric', or provide the old "
            "move_type value 'single_flip', 'pair_flip', or 'toric'."
        )

    if sampler_kind not in ("generic", "toric"):
        raise ValueError("sampler_kind must be 'generic' or 'toric'.")

    if sampler_kind == "toric":
        if move_type not in (None, "toric", "single_flip"):
            raise ValueError(
                "The toric sampler does not accept generic move_type="
                f"{move_type!r}."
            )
        return "toric", "single_flip"

    generic_move_type = "single_flip" if move_type is None else move_type
    if generic_move_type not in ("single_flip", "pair_flip"):
        raise ValueError(
            "The generic sampler move_type must be 'single_flip' or "
            f"'pair_flip', got {generic_move_type!r}."
        )
    return "generic", generic_move_type


def init_bundles(
    key,
    n_chains: int,
    k: int,
    shape: tuple[int, ...],
    move_type: str = "single_flip",
    n_sites: int | None = None,
    toric_cover_sectors: bool = True,
    *,
    sampler_kind: SamplerKind | None = None,
):
    kind, generic_move = _resolve_selection(
        sampler_kind=sampler_kind,
        move_type=move_type,
    )

    if kind == "toric":
        return toric_sampler.init_bundles(
            key,
            n_chains,
            k,
            shape,
            cover_sectors=toric_cover_sectors,
        )

    return generic_sampler.init_bundles(
        key,
        n_chains,
        k,
        shape,
        move_type=generic_move,
        n_sites=n_sites,
    )


def initialize_valid_bundles(
    apply_fun,
    params,
    key,
    n_chains: int,
    k: int,
    shape: tuple[int, ...],
    move_type: str = "single_flip",
    n_sites: int | None = None,
    max_retries: int = 50,
    toric_cover_sectors: bool = True,
    *,
    sampler_kind: SamplerKind | None = None,
):
    kind, generic_move = _resolve_selection(
        sampler_kind=sampler_kind,
        move_type=move_type,
    )

    if kind == "toric":
        return toric_sampler.initialize_valid_bundles(
            apply_fun,
            params,
            key,
            n_chains,
            k,
            shape,
            cover_sectors=toric_cover_sectors,
            max_retries=max_retries,
        )

    return generic_sampler.initialize_valid_bundles(
        apply_fun,
        params,
        key,
        n_chains,
        k,
        shape,
        move_type=generic_move,
        n_sites=n_sites,
        max_retries=max_retries,
    )


def init_configs(
    key,
    n_chains: int,
    shape: tuple[int, ...],
    move_type: str = "single_flip",
    n_sites: int | None = None,
    *,
    sampler_kind: SamplerKind | None = None,
):
    kind, generic_move = _resolve_selection(
        sampler_kind=sampler_kind,
        move_type=move_type,
    )

    if kind == "toric":
        return toric_sampler.init_configs(key, n_chains, shape)

    return generic_sampler.init_configs(
        key,
        n_chains,
        shape,
        move_type=generic_move,
        n_sites=n_sites,
    )


def make_bundle_sampler(
    apply_fun,
    shape: tuple[int, ...],
    k: int,
    move_type: str,
    n_chains: int,
    n_samples: int,
    sweep_steps: int,
    burn_in: int,
    n_sites: int | None = None,
    toric_loop_prob: float = 0.10,
    toric_single_flip_prob: float = 0.0,
    *,
    sampler_kind: SamplerKind | None = None,
    rank1_sampling: bool = False,
    rank1_recompute_every: int = 128,
    rank1_fallback: bool = True,
    rank1_condition_threshold: float = 1.0e8,
    rank1_ratio_floor: float = 1.0e-12,
    rank1_report_fallback: bool = True,
):
    kind, generic_move = _resolve_selection(
        sampler_kind=sampler_kind,
        move_type=move_type,
    )
    if rank1_sampling:
        return rank1_sampler.make_bundle_sampler(
            apply_fun, shape, k, generic_move, n_chains, n_samples,
            sweep_steps, burn_in, n_sites=n_sites, sampler_kind=kind,
            toric_loop_prob=toric_loop_prob,
            toric_single_flip_prob=toric_single_flip_prob,
            recompute_every=rank1_recompute_every,
            fallback=rank1_fallback,
            condition_threshold=rank1_condition_threshold,
            ratio_floor=rank1_ratio_floor,
            report_fallback=rank1_report_fallback,
        )

    if kind == "toric":
        return toric_sampler.make_bundle_sampler(
            apply_fun,
            shape,
            k,
            n_chains,
            n_samples,
            sweep_steps,
            burn_in,
            n_sites=n_sites,
            loop_prob=toric_loop_prob,
            single_flip_prob=toric_single_flip_prob,
        )

    return generic_sampler.make_bundle_sampler(
        apply_fun,
        shape,
        k,
        generic_move,
        n_chains,
        n_samples,
        sweep_steps,
        burn_in,
        n_sites=n_sites,
    )


def make_config_sampler(
    apply_fun,
    shape: tuple[int, ...],
    move_type: str,
    n_chains: int,
    n_samples: int,
    sweep_steps: int,
    burn_in: int,
    eps: float = 1e-12,
    n_sites: int | None = None,
    toric_loop_prob: float = 0.10,
    toric_single_flip_prob: float = 0.0,
    *,
    sampler_kind: SamplerKind | None = None,
):
    kind, generic_move = _resolve_selection(
        sampler_kind=sampler_kind,
        move_type=move_type,
    )

    if kind == "toric":
        return toric_sampler.make_config_sampler(
            apply_fun,
            shape,
            n_chains,
            n_samples,
            sweep_steps,
            burn_in,
            eps=eps,
            n_sites=n_sites,
            loop_prob=toric_loop_prob,
            single_flip_prob=toric_single_flip_prob,
        )

    return generic_sampler.make_config_sampler(
        apply_fun,
        shape,
        generic_move,
        n_chains,
        n_samples,
        sweep_steps,
        burn_in,
        eps=eps,
        n_sites=n_sites,
    )
