"""The output contract. Pydantic checks every record the LLM returns.

Why Pydantic? An LLM returns TEXT. Even in JSON mode it can return a missing field,
a number where a string is expected, or an invented spec_type. model_validate_json()
turns "probably right" into "guaranteed shape or a clear error" - and the error
message is precise enough to send back to the LLM for one retry.

Design decision - "90 Nm (66 lb-ft)": ONE record, not two.
    The assignment's format is {component, spec_type, value, unit}. Two records
    would double-count the same spec. So: value/unit = the first unit printed
    (metric in this manual), alt_value/alt_unit = the second, if any.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SpecType = Literal[
    "Torque", "Fluid Capacity", "Fluid Type", "Part Number",
    "Clearance", "Dimension", "Pressure", "Other",
]


class SpecRecord(BaseModel):
    # LLMs often write "value": 90 (a number). Accept it as "90" instead of failing.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    # ---- filled by the LLM ----
    component: str = Field(min_length=2, description="Part or system, as named in the manual")
    spec_type: SpecType
    value: str = Field(min_length=1, description="Exactly as printed: '90', '0.204-0.305', 'XG-3-A'")
    unit: str = Field(default="", description="As printed: Nm, lb-ft, mm, L, ml ... or '' for codes")
    alt_value: str | None = None
    alt_unit: str | None = None
    chunk_id: str = Field(description="Which excerpt the value was copied from")

    # ---- filled by CODE afterwards, never trusted from the LLM ----
    source_page: int | None = None
    section: str = ""
    section_title: str = ""

    @model_validator(mode="after")
    def _unit_not_inside_value(self):
        """Some models write value="0.762 mm" AND unit="mm". Keep the value a pure number.

        Found in the Session 6 evaluation: gpt-oss-20b did this on 2 of 44 questions -
        right facts, broken format. Fixed here in code, so no model has to be perfect.
        """
        for v_field, u_field in (("value", "unit"), ("alt_value", "alt_unit")):
            value, unit = getattr(self, v_field), getattr(self, u_field)
            if value and unit and value.lower().endswith(unit.lower()) and value.lower() != unit.lower():
                setattr(self, v_field, value[: -len(unit)].strip())
        return self


class ExtractionResult(BaseModel):
    """The exact JSON object the LLM must return."""
    specs: list[SpecRecord]


# Fields we print / export, in order. The first four are the assignment's format.
EXPORT_FIELDS = ["component", "spec_type", "value", "unit", "alt_value", "alt_unit",
                 "source_page", "section", "section_title", "chunk_id"]
