"""Versioned registered-model input. Arbitrary callbacks use ODEProblem."""
from typing import Annotated, Literal, Union
from pydantic import BaseModel, ConfigDict, Field, FiniteFloat, TypeAdapter, ValidationError, model_validator


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


Nonnegative = Annotated[FiniteFloat, Field(ge=0)]
Positive = Annotated[FiniteFloat, Field(gt=0)]
Vector2 = Annotated[list[FiniteFloat], Field(min_length=2, max_length=2)]
PositiveVector2 = Annotated[list[Nonnegative], Field(min_length=2, max_length=2)]


class RootSettings(StrictModel):
    newton_iters: Annotated[int, Field(ge=0, le=100)] = 12
    root_atol: Positive = 1e-10
    root_rtol: Nonnegative = 1e-8


class CommonSpec(StrictModel):
    schema_version: Literal["1"] = "1"
    units: Literal["dimensionless"] = "dimensionless"
    precision: Literal["float32", "float64"] = "float64"
    grid: Annotated[list[FiniteFloat], Field(min_length=1, max_length=10001)]
    initial: Vector2
    solver: RootSettings = Field(default_factory=RootSettings)

    @model_validator(mode="after")
    def ordered_grid(self):
        if any(b <= a for a, b in zip(self.grid, self.grid[1:])):
            raise ValueError("grid must be strictly increasing")
        return self


class OscillatorParameters(StrictModel):
    omega: Positive
    gamma: Nonnegative


class OscillatorSpec(CommonSpec):
    model: Literal["damped_oscillator"]
    parameters: OscillatorParameters


class BatchParameters(StrictModel):
    k: PositiveVector2


class CSTRParameters(BatchParameters):
    dilution: Nonnegative
    inlet: PositiveVector2


class BatchSpec(CommonSpec):
    model: Literal["gas_batch"]
    parameters: BatchParameters
    initial: PositiveVector2


class CSTRSpec(CommonSpec):
    model: Literal["gas_cstr"]
    parameters: CSTRParameters
    initial: PositiveVector2


InputSpec = Annotated[Union[OscillatorSpec, BatchSpec, CSTRSpec], Field(discriminator="model")]
_ADAPTER = TypeAdapter(InputSpec)


def input_schema():
    schema = _ADAPTER.json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    schema["title"] = "CIRCX registered models, input version 1"
    return schema


def parse_spec(value):
    return _ADAPTER.validate_python(value)


def validate_spec(value):
    try:
        parsed = parse_spec(value)
    except ValidationError as error:
        return {"valid": False, "errors": [
            {"path": list(e["loc"]), "code": e["type"], "message": e["msg"]}
            for e in error.errors(include_input=False, include_url=False)]}
    return {"valid": True, "errors": [], "normalized": parsed.model_dump(mode="json")}
