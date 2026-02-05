"""
Comprehensive Agno + Local Langfuse Demo with Ollama
Demonstrates: MCP Tools, RAG/Knowledge Base, and Full Observability
"""

import asyncio
import base64
import os
from dotenv import load_dotenv

from agno.agent import Agent
from agno.knowledge.knowledge import Knowledge
from agno.knowledge.embedder.ollama import OllamaEmbedder
from agno.models.ollama import Ollama
from agno.tools.mcp import MCPTools
from agno.tools.yfinance import YFinanceTools
from agno.vectordb.pgvector import PgVector, SearchType

from openinference.instrumentation.agno import AgnoInstrumentor
from opentelemetry import trace as trace_api
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

# ==========================================================
# ENV & CONFIG
# ==========================================================

load_dotenv()


class Config:
    # Langfuse / OTel
    LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY")
    LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY")
    OTEL_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")

    # Postgres
    PG_USER = os.getenv("PG_USER")
    PG_PASSWORD = os.getenv("PG_PASSWORD")
    PG_HOST = os.getenv("PG_HOST")
    PG_PORT = os.getenv("PG_PORT")
    PG_DB = os.getenv("PG_DB")

    # Ollama
    OLLAMA_HOST = os.getenv("OLLAMA_HOST")
    LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL")
    EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL")
    EMBED_DIM = int(os.getenv("OLLAMA_EMBED_DIM", 768))

    # Knowledge
    VECTOR_TABLE = os.getenv("VECTOR_TABLE_NAME")
    KNOWLEDGE_PDF_URL = os.getenv("KNOWLEDGE_PDF_URL")

    # MCP
    MCP_COMMAND = os.getenv("MCP_COMMAND")


# ==========================================================
# SHARED HELPERS
# ==========================================================

def build_pg_url() -> str:
    return (
        f"postgresql+psycopg://"
        f"{Config.PG_USER}:{Config.PG_PASSWORD}"
        f"@{Config.PG_HOST}:{Config.PG_PORT}"
        f"/{Config.PG_DB}"
    )


def build_ollama_model() -> Ollama:
    return Ollama(id=Config.LLM_MODEL, host=Config.OLLAMA_HOST)


# ==========================================================
# LANGFUSE + OTEL SETUP
# ==========================================================

def setup_observability():
    auth_header = base64.b64encode(
        f"{Config.LANGFUSE_PUBLIC_KEY}:{Config.LANGFUSE_SECRET_KEY}".encode()
    ).decode()

    os.environ["OTEL_EXPORTER_OTLP_ENDPOINT"] = Config.OTEL_ENDPOINT
    os.environ["OTEL_EXPORTER_OTLP_HEADERS"] = f"Authorization=Basic {auth_header}"

    tracer_provider = TracerProvider()
    tracer_provider.add_span_processor(
        SimpleSpanProcessor(OTLPSpanExporter())
    )
    trace_api.set_tracer_provider(tracer_provider)

    AgnoInstrumentor().instrument()


# ==========================================================
# KNOWLEDGE BASE
# ==========================================================

def build_knowledge() -> Knowledge:
    return Knowledge(
        name="Recipe Knowledge Base",
        vector_db=PgVector(
            table_name=Config.VECTOR_TABLE,
            db_url=build_pg_url(),
            search_type=SearchType.hybrid,
            embedder=OllamaEmbedder(
                id=Config.EMBED_MODEL,
                dimensions=Config.EMBED_DIM,
                host=Config.OLLAMA_HOST,
            ),
        ),
    )


# ==========================================================
# DEMO WORKFLOW
# ==========================================================

async def run_demo():
    knowledge = build_knowledge()

    # ---------- RAG AGENT ----------
    print("📚 Loading knowledge base...")
    await knowledge.ainsert(
        name="Thai Recipes",
        url=Config.KNOWLEDGE_PDF_URL,
    )

    rag_agent = Agent(
        name="Recipe Agent",
        model=build_ollama_model(),
        knowledge=knowledge,
        search_knowledge=True,
        instructions="Search knowledge base before answering. Cite sources.",
        markdown=True,
    )

    print("\n🔍 RAG Query:")
    await rag_agent.aprint_response(
        "How do I make Pad Thai?",
        stream=True,
    )

    # ---------- TOOLS AGENT ----------
    tools_agent = Agent(
        name="Finance Agent",
        model=build_ollama_model(),
        tools=[YFinanceTools()],
        instructions="Share stock price details",
        markdown=True,
    )

    print("\n📈 Tool Call Query:")
    await tools_agent.aprint_response(
        "Share Tesla stock price details",
        stream=True,
    )

    # ---------- MCP TOOLS AGENT ----------
    print("\n🔌 MCP Tools Query:")
    async with MCPTools(command=Config.MCP_COMMAND) as mcp_tools:
        mcp_agent = Agent(
            name="Filesystem Agent",
            model=build_ollama_model(),
            tools=[mcp_tools],
            instructions="List files and read contents.",
            markdown=True,
        )
        await mcp_agent.aprint_response(
            "read langfuse_info.md file contents and display",
            stream=True,
        )


# ==========================================================
# ENTRYPOINT
# ==========================================================

if __name__ == "__main__":
    setup_observability()
    asyncio.run(run_demo())
