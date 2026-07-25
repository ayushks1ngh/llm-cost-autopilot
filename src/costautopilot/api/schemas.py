from pydantic import BaseModel


class ChatMessage(BaseModel):
    role: str = "user"
    content: str


class CompletionRequest(BaseModel):
    messages: list[ChatMessage] | None = None
    prompt: str | None = None
    stream: bool = False
    prefer_local: bool = False

    def get_prompt(self) -> str:
        if self.prompt:
            return self.prompt
        if self.messages:
            return "\n".join(m.content for m in self.messages)
        return ""


class RoutingInfo(BaseModel):
    complexity_tier: int
    routed_model: str
    routed_provider: str
    model_quality_tier: str
    model_cost_per_1k_input: float
    model_cost_per_1k_output: float


class CompletionResponse(BaseModel):
    output_text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    latency_ms: float
    cost: float
    routing: RoutingInfo
    quality_score: float | None = None
    escalated: bool = False


class ModelInfo(BaseModel):
    provider: str
    model_id: str
    input_price_per_1k: float
    output_price_per_1k: float
    quality_tier: str


class ModelsResponse(BaseModel):
    models: list[ModelInfo]


class StatsResponse(BaseModel):
    total_cost: float
    total_requests: int
    avg_latency_ms: float
    avg_quality: float
    total_escalations: int
    total_tokens: int
    saved_vs_gpt4o: float
    cost_reduction_pct: float


class UpdateRoutingRequest(BaseModel):
    tier: int
    provider: str
    model_id: str


class ErrorResponse(BaseModel):
    error: str
    detail: str | None = None
