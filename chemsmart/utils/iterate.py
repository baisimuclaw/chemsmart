"""Utility functions for iterate module."""

import logging
import os
import re

import click

from chemsmart.utils.repattern import safe_label_pattern
from chemsmart.utils.utils import get_list_from_string_range

logger = logging.getLogger(__name__)

ITERATE_YAML_TEMPLATE = """\
# ChemSMART Iterate: original input atom indices are 1-based.
# XYZ carries coordinates, not bond orders. Use overrides for inferred bonds.
algorithm:
  name: etkdg
  options:
    num_conformers: 10
    random_seed: 42
    force_field: none
skeletons:
  - file_path: /path/to/skeleton.xyz
    label: core
    skeleton_indices: [1]
    bond_order_overrides: []  # e.g. [{atoms: [1, 2], order: 1}]
    link_indices:
      - index: 1
        groups: [1, 2]
        target_bond_order_sum: 3  # omitted: RDKit default; pentavalent P needs 5
        max_attachments: 2       # number of attachments, including repeats
        remove_branch_starts: [] # mandatory; automatic selection fills deficit
        # preferred_remove_branch_starts: [2]  # alternative, not mandatory
        skip_cleanup: false
substituents:
  - file_path: /path/to/methyl.xyz
    label: Me
    link_index: 1
    groups: [1, 2]
    attachment_bond_order: 1  # 1, 2, or 3
    bond_order_overrides: []
    preferred_remove_branch_starts: []
    skip_cleanup: false
# Cleanup enforces initial - removed + added = target exactly.
# skip_cleanup conflicts with removal lists; skeleton skip also conflicts
# with explicit max_attachments. Substituents have no target setting.
"""


def generate_yaml_template(
    output_path: str = "iterate_template.yaml", overwrite: bool = False
) -> str:
    """
    Generate a YAML template configuration file for iterate jobs.

    Parameters
    ----------
    output_path : str
        Path to write the template file. Default is 'iterate_template.yaml'.
    overwrite : bool
        If True, overwrite existing file. Default is False.

    Returns
    -------
    str
        Path to the generated template file.

    Raises
    ------
    FileExistsError
        If file exists and overwrite is False.
    """
    if not output_path.endswith((".yaml", ".yml")):
        output_path = f"{output_path}.yaml"

    if os.path.exists(output_path) and not overwrite:
        raise FileExistsError(
            f"File '{output_path}' already exists. "
            f"Use --overwrite or specify a different filename."
        )

    with open(output_path, "w") as f:
        f.write(ITERATE_YAML_TEMPLATE)

    logger.debug(f"Generated YAML template: {output_path}")
    return output_path


def _parse_index_string(
    value, context: str, field_name: str, param_hint: str
) -> list[int] | None:
    """
    Parse index string into a list of integers using utility function.
    Wrapper to handle empty values and single integers.

    Parameters
    ----------
    value : int, str, or None
        The value to parse
    context : str
        Human-readable caller context for error messages,
        e.g. "Skeleton entry 1" or "Skeleton entry 2"
    field_name : str
        Field name

    Returns
    -------
    list[int] | None
        List of 1-based indices, or None if value is empty/null
    """
    # Handle empty/null values
    if value is None or value == "" or value == "null":
        return None

    try:
        if type(value) is int:
            parsed_indices = [value]
        elif isinstance(value, str):
            parsed_indices = get_list_from_string_range(value)
        elif isinstance(value, list):
            parsed_indices = value
        else:
            raise click.BadParameter(
                f"{context}: "
                f"'{field_name}' must contain only positive integers "
                f"(1-based).",
                param_hint=param_hint,
            )

        if len(parsed_indices) == 0:
            raise click.BadParameter(
                f"{context}: "
                f"Found empty list in '{field_name}'. "
                f"At least one index must be provided.",
                param_hint=param_hint,
            )

        if any(type(index) is not int for index in parsed_indices):
            raise click.BadParameter(
                f"{context}: "
                f"'{field_name}' must contain only positive integers "
                f"(1-based).",
                param_hint=param_hint,
            )

        if any(index <= 0 for index in parsed_indices):
            raise click.BadParameter(
                f"{context}: "
                f"Found invalid index <= 0 in '{field_name}'. "
                f"All indices must be positive (1-based). Found: {parsed_indices}",
                param_hint=param_hint,
            )
        return parsed_indices

    except click.BadParameter:
        raise
    except Exception:
        raise click.BadParameter(
            f"{context}: "
            f"Invalid format '{value}' in '{field_name}'. "
            f"Expected integer, comma-separated list, or range (e.g. '1-5').",
            param_hint=param_hint,
        )


def _resolve_file_path(file_path, base_dir: str):
    """Resolve a molecule file path against an input base directory.

    Relative ``file_path`` values are resolved relative to the base directory
    supplied by the input adapter. Absolute paths and empty values are returned
    unchanged. The adapter decides whether that base is a configuration-file
    directory, the current working directory, or another input source.
    """
    if not file_path:
        return file_path
    if os.path.isabs(file_path):
        return file_path
    return os.path.normpath(os.path.join(base_dir, file_path))


def validate_yaml_config(config: dict, filename: str) -> dict:
    """Validate a YAML Iterate configuration and normalize values."""
    config_dir = os.path.dirname(os.path.abspath(filename))
    return validate_iterate_config(
        config,
        param_hint="'-f' / '--filename'",
        path_base_dir=config_dir,
    )


ALLOWED_TOP_LEVEL_KEYS = {"skeletons", "substituents", "algorithm"}
ALLOWED_ALGORITHM_KEYS = {"name", "options"}
CLEANUP_KEYS = {
    "remove_branch_starts",
    "preferred_remove_branch_starts",
    "skip_cleanup",
}
LINK_KEYS = CLEANUP_KEYS | {
    "index",
    "groups",
    "target_bond_order_sum",
    "max_attachments",
}
COMMON_KEYS = {"file_path", "label", "bond_order_overrides"}
ALLOWED_SKELETON_KEYS = COMMON_KEYS | {
    "link_indices",
    "skeleton_indices",
}
ALLOWED_SUBSTITUENT_KEYS = (
    COMMON_KEYS
    | CLEANUP_KEYS
    | {"link_index", "groups", "attachment_bond_order"}
)


def _error(message, hint):
    raise click.BadParameter(message, param_hint=hint)


def _mapping(value, allowed, context, hint):
    if not isinstance(value, dict):
        _error(f"{context} must be a dictionary.", hint)
    unknown = set(value) - allowed
    if unknown:
        prefix = (
            "Unknown top-level key(s)"
            if context == "Configuration"
            else f"Unknown key(s) in {context.lower()}"
        )
        _error(f"{prefix}: {sorted(unknown)}.", hint)


def _indices(value, context, field, hint, required=False):
    if value == []:
        result = []
    else:
        result = _parse_index_string(value, context, field, hint) or []
    if required and not result:
        _error(f"{context}: '{field}' is required and cannot be empty.", hint)
    if len(set(result)) != len(result):
        _error(
            f"{context}: '{field}' contains duplicate value(s) {sorted({i for i in result if result.count(i) > 1})}. Duplicate indices are not allowed.",
            hint,
        )
    return result


def _groups(value, context, hint):
    if not isinstance(value, list):
        _error(f"{context}: 'groups' must be a list and is required.", hint)
    if any(type(g) is not int or g < 1 for g in value):
        _error(f"{context}: groups must contain positive integers.", hint)
    return _indices(value, context, "groups", hint, required=True)


def bond_order_units(value, *, target=False):
    """Integer half-bond units: bonds 1/1.5/2/3; targets nonnegative halves."""
    if type(value) not in (int, float):
        raise ValueError(f"Invalid bond order {value!r}.")
    import math

    if not math.isfinite(value):
        raise ValueError(f"Invalid bond order {value!r}.")
    if target:
        if not 0 <= value <= 12 or value * 2 != int(value * 2):
            raise ValueError("Target must be a half-integer between 0 and 12.")
    elif value not in (1, 1.5, 2, 3):
        raise ValueError("Bond order must be one of 1, 1.5, 2, 3.")
    return int(value * 2)


def _order(value, hint, target=False, attachment=False):
    try:
        bond_order_units(value, target=target)
        if attachment and value not in (1, 2, 3):
            raise ValueError("attachment_bond_order must be 1, 2, or 3.")
    except ValueError as exc:
        _error(str(exc), hint)
    return value


def _cleanup(entry, context, hint):
    result = {
        key: _indices(entry.get(key), context, key, hint)
        for key in ("remove_branch_starts", "preferred_remove_branch_starts")
    }
    skip = entry.get("skip_cleanup", False)
    if type(skip) is not bool:
        _error(f"{context}: skip_cleanup must be a boolean.", hint)
    if all(result.values()):
        _error(f"{context}: removal lists are mutually exclusive.", hint)
    if skip and any(result.values()):
        _error(f"{context}: skip_cleanup conflicts with removal lists.", hint)
    result["skip_cleanup"] = skip
    return result


def _overrides(value, context, hint):
    if value is None:
        return []
    if not isinstance(value, list):
        _error(f"{context}: bond_order_overrides must be a list.", hint)
    result, seen = [], set()
    for override in value:
        _mapping(override, {"atoms", "order"}, context, hint)
        atoms = _indices(override.get("atoms"), context, "atoms", hint, True)
        if len(atoms) != 2:
            _error(f"{context}: override needs two different atoms.", hint)
        key = tuple(sorted(atoms))
        if key in seen:
            _error(f"{context}: duplicate override for bond {key}.", hint)
        seen.add(key)
        result.append(
            {"atoms": list(key), "order": _order(override.get("order"), hint)}
        )
    return result


def _link(entry, context, hint):
    _mapping(entry, LINK_KEYS, context, hint)
    index = entry.get("index")
    if type(index) is not int or index < 1:
        _error(f"{context}: index must be a positive integer (1-based).", hint)
    result = dict(
        index=index,
        groups=_groups(entry.get("groups"), context, hint),
        **_cleanup(entry, context, hint),
    )
    maximum = entry.get("max_attachments", 1)
    if type(maximum) is not int or maximum < 1:
        _error(f"{context}: max_attachments must be a positive integer.", hint)
    if result["skip_cleanup"] and "max_attachments" in entry:
        _error(
            f"{context}: skip_cleanup conflicts with explicit max_attachments.",
            hint,
        )
    result["max_attachments"] = maximum
    target = entry.get("target_bond_order_sum")
    result["target_bond_order_sum"] = (
        None if target is None else _order(target, hint, target=True)
    )
    return result


def validate_iterate_config(config, *, param_hint, path_base_dir):
    """Validate YAML/direct input and normalize the per-atom configuration."""
    hint = param_hint
    _mapping(config, ALLOWED_TOP_LEVEL_KEYS, "Configuration", hint)
    result = {
        "skeletons": [],
        "substituents": [],
        "algorithm": _validate_algorithm_entry(config.get("algorithm"), hint),
    }
    all_groups = set()
    for kind in ("skeletons", "substituents"):
        entries = config.get(kind)
        if entries is None:
            entries = []
        if not isinstance(entries, list):
            _error(f"'{kind}' must be a list.", hint)
        labels = set()
        for n, raw in enumerate(entries, 1):
            context = f"{kind[:-1].capitalize()} entry {n}"
            allowed = (
                ALLOWED_SKELETON_KEYS
                if kind == "skeletons"
                else ALLOWED_SUBSTITUENT_KEYS
            )
            _mapping(raw, allowed, context, hint)
            path = raw.get("file_path")
            if not isinstance(path, str) or not path:
                _error(f"{context}: Missing required field 'file_path'.", hint)
            label = raw.get("label") or f"{kind[:-1]}{n}"
            if not isinstance(label, str) or not re.fullmatch(
                safe_label_pattern, label
            ):
                _error(
                    f"{context}: label {label!r} Contains invalid characters.",
                    hint,
                )
            if label in labels:
                _error(f"{context}: duplicate label '{label}'.", hint)
            labels.add(label)
            entry = dict(
                file_path=_resolve_file_path(path, path_base_dir),
                file_path_raw=path,
                label=label,
                bond_order_overrides=_overrides(
                    raw.get("bond_order_overrides"), context, hint
                ),
            )
            if kind == "skeletons":
                links = raw.get("link_indices")
                if not isinstance(links, list) or not links:
                    _error(
                        f"{context}: link_indices must be a nonempty list.",
                        hint,
                    )
                entry["link_indices"] = [
                    _link(link, context, hint) for link in links
                ]
                indices = [link["index"] for link in entry["link_indices"]]
                if len(indices) != len(set(indices)):
                    _error(
                        f"{context}: duplicate link index; combine groups on one entry.",
                        hint,
                    )
                core = (
                    _indices(
                        raw.get("skeleton_indices"),
                        context,
                        "skeleton_indices",
                        hint,
                    )
                    or None
                )
                if core is not None and not set(indices) <= set(core):
                    _error(
                        f"{context}: The link_index {sorted(set(indices) - set(core))} is not included in 'skeleton_indices'.",
                        hint,
                    )
                entry["skeleton_indices"] = core
                all_groups.update(
                    g for link in entry["link_indices"] for g in link["groups"]
                )
            else:
                indices = _indices(
                    raw.get("link_index"), context, "link_index", hint, True
                )
                if len(indices) != 1:
                    _error(
                        f"{context}: Multiple values found in 'link_index'; substituents must have exactly one link atom.",
                        hint,
                    )
                entry["link_index"] = indices
                entry["groups"] = _groups(raw.get("groups"), context, hint)
                entry.update(_cleanup(raw, context, hint))
                entry["attachment_bond_order"] = _order(
                    raw.get("attachment_bond_order", 1), hint, attachment=True
                )
            result[kind].append(entry)
    if all_groups != set(range(1, max(all_groups, default=0) + 1)):
        _error(
            f"Group numbers must be contiguous 1-based integers; got {sorted(all_groups)}.",
            hint,
        )
    for sub in result["substituents"]:
        if not set(sub["groups"]) <= all_groups:
            _error(
                f"Substituent '{sub['label']}': group does not reference any skeleton group; available groups: {sorted(all_groups)}.",
                hint,
            )
    return result


def _validate_algorithm_entry(entry, param_hint: str):
    """
    Validate and normalize the optional top-level ``algorithm`` block.

    Parameters
    ----------
    entry : dict or None
        Raw ``algorithm`` block from the parsed input config.
    param_hint : str
        Click parameter hint for this input source.

    Returns
    -------
    dict or None
        Normalized ``{"name": <canonical>, "options": {...}}`` mapping, or
        ``None`` when no algorithm block is present.

    Raises
    ------
    click.BadParameter
        If the block is malformed, references an unknown algorithm, or
        contains options not supported by that algorithm.
    """
    # Imported lazily to keep importing this module lightweight (the
    # algorithm registry lives alongside the job settings).
    from chemsmart.jobs.iterate.settings import (
        available_algorithm_names,
        normalize_algorithm_name,
        validate_algorithm_options,
    )

    if entry is None:
        return None

    if not isinstance(entry, dict):
        raise click.BadParameter(
            f"'algorithm' must be a mapping, got {type(entry).__name__}.",
            param_hint=param_hint,
        )

    unknown_keys = set(entry.keys()) - ALLOWED_ALGORITHM_KEYS
    if unknown_keys:
        raise click.BadParameter(
            f"Unknown key(s) in 'algorithm' block: {unknown_keys}. "
            f"Allowed keys: {ALLOWED_ALGORITHM_KEYS}",
            param_hint=param_hint,
        )

    name = entry.get("name")
    if name is None:
        raise click.BadParameter(
            "'algorithm' block is missing required field 'name'. "
            f"Available algorithms: {available_algorithm_names()}.",
            param_hint=param_hint,
        )

    try:
        canonical_name = normalize_algorithm_name(name)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint=param_hint)

    options = entry.get("options")
    if options is None:
        options = {}
    elif not isinstance(options, dict):
        raise click.BadParameter(
            f"'algorithm.options' must be a mapping, "
            f"got {type(options).__name__}.",
            param_hint=param_hint,
        )

    try:
        validated_options = validate_algorithm_options(canonical_name, options)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint=param_hint)

    return {"name": canonical_name, "options": validated_options}
