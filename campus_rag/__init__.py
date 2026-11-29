"""Education-document multimodal adaptive RAG package."""

from campus_rag.config import DEFAULT_CONFIG, RAGConfig
from campus_rag.pipeline import EducationRAGPipeline, CampusRAGPipeline
from campus_rag.schemas import RAGResponse

__all__ = ["DEFAULT_CONFIG", "EducationRAGPipeline", "CampusRAGPipeline", "RAGConfig", "RAGResponse"]
