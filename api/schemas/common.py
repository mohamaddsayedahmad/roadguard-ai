from pydantic import BaseModel


class Health(BaseModel):
    status: str
    version: str
    disclaimer: str


class SourceOut(BaseModel):
    key: str
    title: str
    priority: str
    role: str
    status: str
    license: str | None
    url: str | None
