"""Versioned model-input views produced from market datasets."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

InputKind = Literal["handcrafted_features", "raw_market", "learned_representation"]
FeatureAssetClass = Literal["non_futures", "futures"]


@dataclass(frozen=True, slots=True)
class InputSchema:
    """Versioned schema describing a model input tensor or array.

    Attributes:
        schema_id: Stable identity of the schema.
        version: Identifier for the schema revision.
        kind: Input representation category.
        columns: Ordered, unique column names that define the input width.
        asset_class: Whether the source is a legacy non-futures input or futures.

    Raises:
        ValueError: From construction when the schema id, version, or columns are empty, or the
            columns are not unique.
    """

    schema_id: str
    version: str
    kind: InputKind
    columns: tuple[str, ...]
    asset_class: FeatureAssetClass = "non_futures"

    def __post_init__(self) -> None:
        """Validate and initialize InputSchema after construction.

        Raises:
            ValueError: If the schema id, version, or columns are empty, or the columns are not
                unique, or ``asset_class`` is unsupported.
        """
        if not self.schema_id or not self.version or not self.columns:
            raise ValueError("input schema identity, version, and columns are required")
        if len(set(self.columns)) != len(self.columns):
            raise ValueError("input schema columns must be unique")
        if self.asset_class not in ("non_futures", "futures"):
            raise ValueError("asset_class must be 'non_futures' or 'futures'")


@dataclass(frozen=True, slots=True)
class InputView:
    """Named view of values supplied to a model input.

    Attributes:
        schema: Schema that declares the columns of ``values``.
        dataset_id: Stable identity of the source dataset.
        values: Rows of numeric input values; each row has one value per schema column.
        futures_identity_sha256: Composite identity digest required for futures inputs.
    """

    schema: InputSchema
    dataset_id: str
    values: Sequence[Sequence[float]]
    futures_identity_sha256: str | None = None

    def __post_init__(self) -> None:
        """Validate and initialize InputView after construction.

        Raises:
            ValueError: If the dataset identity is empty, the schema width differs, or futures
                identity metadata is missing or malformed.
        """
        if not self.dataset_id:
            raise ValueError("input view must identify its source dataset")
        if self.schema.asset_class == "futures" and self.futures_identity_sha256 is None:
            raise ValueError("futures input views require a futures feature identity")
        if self.futures_identity_sha256 is not None and (
            self.schema.asset_class != "futures"
            or not isinstance(self.futures_identity_sha256, str)
            or len(self.futures_identity_sha256) != 64
            or any(
                character not in "0123456789abcdef" for character in self.futures_identity_sha256
            )
        ):
            raise ValueError(
                "futures identity metadata must be a lowercase SHA-256 on futures inputs"
            )
        width = len(self.schema.columns)
        if any(len(row) != width for row in self.values):
            raise ValueError("input values do not match the declared schema width")


__all__ = ["FeatureAssetClass", "InputKind", "InputSchema", "InputView"]
