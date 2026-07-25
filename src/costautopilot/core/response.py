from pydantic import BaseModel


class LLMResponse(BaseModel):
    output_text: str
    input_tokens: int
    output_tokens: int
    total_tokens: int = 0
    latency_ms: float
    cost: float
    model_id: str
    provider: str

    def model_post_init(self, _context) -> None:
        if self.total_tokens == 0 and (self.input_tokens or self.output_tokens):
            object.__setattr__(self, "total_tokens", self.input_tokens + self.output_tokens)
